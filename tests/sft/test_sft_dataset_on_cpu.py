import json
from pathlib import Path

import jinja2
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from PIL import Image

from repository import REPO
from turborua.sft.dataset import EpisodeSFTDataset, resolve_sources
from turborua.sft.episodes import EpisodeCollator, MixedEpisodeSampler, PaddedEpisodes

CHAT_TEMPLATE = REPO / "turborua" / "models" / "qwen3_5" / "chat_template.jinja"


def _write_png(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), color=(12, 34, 56)).save(path)


def _sample_row(image_rel: str) -> dict:
    return {
        "sample_id": "sample-1",
        "suite": "libero_goal",
        "task_id": 0,
        "messages": [
            {"role": "system", "content": "You are controlling a robot."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "obs 1"},
                    {"type": "image", "path": image_rel},
                ],
            },
            {"role": "assistant", "reasoning_content": "first thought", "content": '\n\n```json\n{"a": 1}\n```'},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "obs 2"},
                    {"type": "image", "path": image_rel},
                ],
            },
            {"role": "assistant", "reasoning_content": "second thought", "content": '\n\n```json\n{"a": 2}\n```'},
        ],
        "loss_message_indices": [2, 4],
    }


def _make_release(root: Path, extract_media: bool = True) -> None:
    configs = {
        "teacher_sampling": {"split": "train"},
        "student_sampling": {"split": "train"},
        "teacher_sampling_cleancot": {"split": "train"},
        "expert_libero_official": {
            "split": "train",
            "path": "data/expert_annotation/expert_libero_official/train.jsonl",
        },
        "expert_extra": {
            "split": "train",
            "path": "data/expert_annotation/expert_extra/train.jsonl",
        },
    }
    (root / "dataset.json").write_text(json.dumps({"schema_version": 1, "configs": configs}))
    (root / "restore_dataset.py").write_text("# restore stub\n")
    (root / "media").mkdir(parents=True, exist_ok=True)
    image_rel = "media/abc123.png"
    if extract_media:
        _write_png(root / image_rel)
    for name, spec in configs.items():
        path = root / spec.get("path", f"data/{name}/train.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_sample_row(image_rel)) + "\n")


class _FakeTokenizer:
    SPECIAL = {
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "<think>": 3,
        "</think>": 4,
        "<|image_pad|>": 5,
    }

    def __init__(self, template_text: str) -> None:
        self._template = jinja2.Template(template_text)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        assert tokenize is False
        return self._template.render(messages=messages, add_generation_prompt=add_generation_prompt, **kwargs)

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.SPECIAL[token]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = []
        i = 0
        while i < len(text):
            matched = False
            for token, token_id in self.SPECIAL.items():
                if text.startswith(token, i):
                    ids.append(token_id)
                    i += len(token)
                    matched = True
                    break
            if not matched:
                ids.append(100 + ord(text[i]))
                i += 1
        return ids


class _FakeProcessor:
    def __init__(self, template_text: str) -> None:
        self.tokenizer = _FakeTokenizer(template_text)
        self.image_token_id = self.tokenizer.SPECIAL["<|image_pad|>"]

    def apply_chat_template(self, messages, tokenize=False, **kwargs):
        return self.tokenizer.apply_chat_template(messages, tokenize=tokenize, **kwargs)

    def __call__(self, text, images=None, return_tensors="pt"):
        ids = torch.tensor([self.tokenizer.encode(text[0])], dtype=torch.long)
        out = {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
        }
        if images:
            out["pixel_values"] = torch.zeros((len(images), 3, 16, 16), dtype=torch.float32)
            out["image_grid_thw"] = torch.ones((len(images), 3), dtype=torch.long)
        return out

    def get_rope_index(self, input_ids, attention_mask, image_grid_thw, video_grid_thw, mm_token_type_ids):
        length = input_ids.shape[1]
        return torch.arange(length).view(1, 1, length).repeat(3, 1, 1), None


def test_resolve_sources_indexes_release_configs_and_shared_media_root(tmp_path):
    _make_release(tmp_path)
    sources = [
        "teacher_sampling",
        "student_sampling",
        "teacher_sampling_cleancot",
        "expert_libero_official",
        "expert_extra",
    ]

    files, image_root = resolve_sources(tmp_path, sources)

    assert image_root == tmp_path
    assert files == [
        tmp_path / "data/teacher_sampling/train.jsonl",
        tmp_path / "data/student_sampling/train.jsonl",
        tmp_path / "data/teacher_sampling_cleancot/train.jsonl",
        tmp_path / "data/expert_annotation/expert_libero_official/train.jsonl",
        tmp_path / "data/expert_annotation/expert_extra/train.jsonl",
    ]


def test_resolve_sources_requires_extracted_media_and_known_configs(tmp_path):
    _make_release(tmp_path, extract_media=False)
    with pytest.raises(FileNotFoundError, match="restore_dataset.py"):
        resolve_sources(tmp_path, ["teacher_sampling"])

    _write_png(tmp_path / "media/abc123.png")
    with pytest.raises(FileNotFoundError, match="unknown SFT source 'missing'"):
        resolve_sources(tmp_path, ["missing"])


def test_resolve_sources_keeps_legacy_per_source_layout(tmp_path):
    legacy = tmp_path / "teacher" / "train.jsonl"
    legacy.parent.mkdir(parents=True)
    legacy.write_text(json.dumps(_sample_row("media/img.png")) + "\n")

    files, image_root = resolve_sources(tmp_path, ["teacher"])

    assert files == [legacy]
    assert image_root is None


def test_qwen3_5_sft_chat_template_preserves_reasoning_in_every_assistant_turn():
    template = jinja2.Template(CHAT_TEMPLATE.read_text())
    rendered = template.render(messages=_sample_row("media/abc123.png")["messages"], enable_thinking=True)

    assert rendered.count("<|im_start|>assistant\n<think>\n") == 2
    assert "first thought\n</think>" in rendered
    assert "second thought\n</think>" in rendered


def test_episode_sft_dataset_loads_release_layout_and_supervises_cot_and_answer(tmp_path):
    _make_release(tmp_path)
    files, image_root = resolve_sources(tmp_path, ["expert_libero_official"])
    processor = _FakeProcessor(CHAT_TEMPLATE.read_text())

    dataset = EpisodeSFTDataset(files, processor, {"enable_thinking": True}, pixel_dtype="bf16", image_root=image_root)
    sample = dataset[0]

    assert len(dataset) == 1
    assert sample["multi_modal_inputs"]["pixel_values"].dtype == torch.bfloat16
    assert sample["multi_modal_inputs"]["pixel_values"].shape[0] == 2
    assert sample["position_ids"].shape == (4, sample["input_ids"].shape[0])
    assert int((sample["loss_parts"] == EpisodeSFTDataset.COT).sum()) > 0
    assert int((sample["loss_parts"] == EpisodeSFTDataset.ANSWER).sum()) > 0
    assert torch.equal(sample["loss_mask"], (sample["loss_parts"] > 0).to(sample["input_ids"].dtype))


def test_sft_qwen3_5_config_composes_with_shipped_chat_template():
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(REPO / "turborua" / "sft"), version_base=None):
        config = compose(
            config_name="config",
            overrides=[
                "+qwen3_5=sft",
                "model.path=/model",
                "data.data_dir=/data",
                "data.sources=[teacher_sampling,expert_libero_official]",
                "trainer.experiment_name=smoke",
                "trainer.default_local_dir=/run/ckpt",
            ],
        )

    assert config.data.chat_template == "turborua/models/qwen3_5/chat_template.jinja"
    assert config.loss.cot_weight == 1.0
    assert (REPO / config.data.chat_template).is_file()


def test_padded_episode_targets_include_the_complete_assistant_suffix(tmp_path):
    _make_release(tmp_path)
    files, root = resolve_sources(tmp_path, ["expert_extra"])
    processor = _FakeProcessor(CHAT_TEMPLATE.read_text())
    dataset = PaddedEpisodes(files, processor, root)
    sample = dataset[0]
    labels = sample["labels"][0]
    messages = _sample_row("media/abc123.png")["messages"]
    expected = torch.full_like(labels, -100)
    for i in (2, 4):
        prefix = processor.apply_chat_template(messages[:i], add_generation_prompt=True, enable_thinking=True)
        full = processor.apply_chat_template(messages[: i + 1], enable_thinking=True)
        start, end = len(processor.tokenizer.encode(prefix)), len(processor.tokenizer.encode(full))
        expected[start:end] = sample["input_ids"][0, start:end]
    assert torch.equal(labels, expected)
    short = {k: sample[k][:, :5] for k in ("input_ids", "attention_mask", "labels")}
    batch = EpisodeCollator(0)([short, sample])
    assert (batch["labels"][0, 5:] == -100).all()
    assert (batch["attention_mask"][0, 5:] == 0).all()
    assert torch.equal(batch["labels"][1], labels)


def test_episode_batches_mix_tasks_and_cover_the_tail_once():
    metadata = [(str(i % 3), "suite", i % 5, i * 10) for i in range(21)]
    sampler = MixedEpisodeSampler(metadata, 4, 20261204)
    first = list(sampler)
    assert first == list(sampler)
    assert [len(batch) for batch in first] == [4, 4, 4, 4, 4, 1]
    assert sorted(i for batch in first for i in batch) == list(range(21))
    assert len({metadata[i][2] for i in first[0]}) == 4
    assert len({metadata[i][0] for i in first[0]}) == 3
    sampler.set_epoch(1)
    assert first != list(sampler)
