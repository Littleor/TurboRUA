import json
import re
from pathlib import Path

import torch
from PIL import Image

from verl.utils.tokenizer import get_processor_token_id
from verl.utils.torch_dtypes import PrecisionType


def resolve_sources(data_dir: Path, sources: list[str]) -> tuple[list[Path], Path | None]:
    """Resolve SFT source names to their train.jsonl files and image root.

    A dataset release with dataset.json indexes each configuration under data/ and shares extracted images under
    <data_dir>/media/; a per-source export keeps <data_dir>/<source>/train.jsonl with images beside each JSONL.
    """
    manifest = data_dir / "dataset.json"
    if manifest.is_file():
        configs = json.loads(manifest.read_text()).get("configs", {})
        if (data_dir / "restore_dataset.py").is_file() and not any((data_dir / "media").glob("*.png")):
            raise FileNotFoundError(
                f"extracted images not found under {data_dir / 'media'}; "
                f"run `python {data_dir / 'restore_dataset.py'} {data_dir}` or scripts/download_dataset.sh"
            )
        files = []
        for source in sources:
            if source in configs:
                rel = configs[source].get("path", f"data/{source}/train.jsonl")
                files.append(data_dir / rel)
            elif (candidate := data_dir / source / "train.jsonl").is_file():
                files.append(candidate)
            else:
                available = ", ".join(sorted(configs))
                raise FileNotFoundError(f"unknown SFT source {source!r} in {data_dir} (available: {available})")
        return files, data_dir
    return [data_dir / source / "train.jsonl" for source in sources], None


class EpisodeSFTDataset:
    """The episodes of an SFT dataset (train.jsonl files and their images) as the agent loop renders them: the whole
    conversation through the chat template, images by the processor, and the M-RoPE positions the RL actor trains on.
    Each assistant turn of loss_message_indices is supervised from after the generation prompt through its <|im_end|>,
    what the RL actor's response mask covers; loss_parts marks the reasoning through </think> 1 and the answer after
    it 2."""

    IMAGE_PATTERN = re.compile(rb'"type":\s*"image"')  # an image block of a raw line
    IMAGE_TOKENS = 256  # an image's tokens, for the length estimates only
    COT, ANSWER = 1, 2  # loss_parts

    def __init__(
        self,
        files: list[Path],
        processor,
        apply_chat_template_kwargs: dict,
        pixel_dtype: str | None,
        image_root: Path | None = None,
    ):
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.apply_chat_template_kwargs = dict(apply_chat_template_kwargs)
        self.pixel_dtype = PrecisionType.to_dtype(pixel_dtype) if pixel_dtype else None
        self.image_root = image_root

        # (file, byte offset) of every episode, and its estimated tokens: what balances the data-parallel ranks
        self.files = files
        self.rows = []
        self.lengths = []
        for file_index, file in enumerate(files):
            offset = 0
            with open(file, "rb") as lines:
                for line in lines:
                    if line.strip():
                        self.rows.append((file_index, offset))
                        self.lengths.append(len(line) // 4 + self.IMAGE_TOKENS * len(self.IMAGE_PATTERN.findall(line)))
                    offset += len(line)

        self.generation_prompt_ids = self.render_generation_prompt()
        self.im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.think_end_id = self.tokenizer.convert_tokens_to_ids("</think>")
        self.image_token_id = get_processor_token_id(processor, "image")

    def render_generation_prompt(self) -> list[int]:
        """The tokens the chat template opens an assistant turn with, which the agent loop prompts and RL does not
        train: <|im_start|>assistant\\n<think>\\n with thinking on."""
        probe = [{"role": "user", "content": "x"}]
        prompt = self.tokenizer.apply_chat_template(probe, tokenize=False, **self.apply_chat_template_kwargs)
        generation = self.tokenizer.apply_chat_template(
            probe, tokenize=False, add_generation_prompt=True, **self.apply_chat_template_kwargs
        )
        return self.tokenizer.encode(generation.removeprefix(prompt), add_special_tokens=False)

    def __len__(self) -> int:
        return len(self.rows)

    def read(self, index: int) -> tuple[dict, Path]:
        file_index, offset = self.rows[index]
        with open(self.files[file_index], "rb") as lines:
            lines.seek(offset)
            return json.loads(lines.readline()), self.image_root or self.files[file_index].parent

    def encode(self, index: int):
        row, root = self.read(index)

        # the images in the order the conversation shows them, each block the template's bare image
        messages, images = [], []
        for message in row["messages"]:
            if isinstance(message["content"], list):
                content = []
                for block in message["content"]:
                    if block["type"] == "image":
                        with Image.open(root / block["path"]) as image:
                            images.append(image.convert("RGB"))
                        block = {"type": "image"}
                    content.append(block)
                message = {**message, "content": content}
            messages.append(message)

        text = self.processor.apply_chat_template(messages, tokenize=False, **self.apply_chat_template_kwargs)
        inputs = self.processor(text=[text], images=images or None, return_tensors="pt")
        return row, inputs

    def __getitem__(self, index: int) -> dict:
        row, inputs = self.encode(index)
        input_ids = inputs.pop("input_ids")[0]
        inputs.pop("attention_mask")
        inputs.pop("mm_token_type_ids", None)

        loss_mask, loss_parts = self.supervise(input_ids, row)
        multi_modal_inputs = dict(inputs)
        if self.pixel_dtype is not None and "pixel_values" in multi_modal_inputs:
            multi_modal_inputs["pixel_values"] = multi_modal_inputs["pixel_values"].to(self.pixel_dtype)

        sample = {
            "input_ids": input_ids,
            "loss_mask": loss_mask,
            "loss_parts": loss_parts,
            "position_ids": self.position_ids(input_ids, multi_modal_inputs.get("image_grid_thw")),
        }
        if multi_modal_inputs:
            sample["multi_modal_inputs"] = multi_modal_inputs
        return sample

    def supervise(self, input_ids: torch.Tensor, row: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """The loss mask and the parts of the supervised assistant turns: after each turn's generation prompt through
        its <|im_end|>."""
        ids = input_ids.tolist()
        prompt = self.generation_prompt_ids
        starts = [i + len(prompt) for i in range(len(ids) - len(prompt) + 1) if ids[i : i + len(prompt)] == prompt]

        assistant_indices = [i for i, message in enumerate(row["messages"]) if message["role"] == "assistant"]
        if len(starts) != len(assistant_indices):
            raise ValueError(f"{len(starts)} generation prompts rendered for {len(assistant_indices)} assistant turns")

        supervised = set(row["loss_message_indices"])
        loss_parts = torch.zeros_like(input_ids)
        for start, message_index in zip(starts, assistant_indices, strict=True):
            if message_index not in supervised:
                continue
            end = ids.index(self.im_end_id, start)
            think_end = ids.index(self.think_end_id, start, end)
            loss_parts[start : think_end + 1] = self.COT
            loss_parts[think_end + 1 : end + 1] = self.ANSWER

        return (loss_parts > 0).to(input_ids.dtype), loss_parts

    def position_ids(self, input_ids: torch.Tensor, image_grid_thw: torch.Tensor | None) -> torch.Tensor:
        """The text positions over the processor's M-RoPE positions, (4, length), as the agent loop computes them."""
        input_ids = input_ids.unsqueeze(0)
        mm_token_type_ids = (input_ids == self.image_token_id).long()
        vision_position_ids, _ = self.processor.get_rope_index(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            image_grid_thw=image_grid_thw,
            video_grid_thw=None,
            mm_token_type_ids=mm_token_type_ids,
        )
        text_position_ids = torch.arange(input_ids.shape[1]).unsqueeze(0)
        return torch.cat((text_position_ids, vision_position_ids[:, 0]), dim=0)


class EpisodeBatchSampler:
    """An epoch's updates: the episodes shuffled by the seed and the epoch, batch_size of them per update (the last
    update takes the remainder, which joins the one before when fewer than the data-parallel ranks), each update's
    episodes dealt to the ranks longest first, to the rank with the fewest estimated tokens so far. The position
    follows from the epoch and the updates skipped: a checkpoint keeps none of it."""

    def __init__(self, lengths: list[int], batch_size: int, dp_rank: int, dp_size: int, seed: int):
        self.lengths = lengths
        self.batch_size = batch_size
        self.dp_rank = dp_rank
        self.dp_size = dp_size
        self.seed = seed
        self.epoch = 0
        self.skip = 0
        self.batch_n = len(self.batches(0))

    def set_epoch(self, epoch: int, skip: int = 0) -> None:
        self.epoch = epoch
        self.skip = skip

    def batches(self, epoch: int) -> list[list[int]]:
        generator = torch.Generator().manual_seed(self.seed + epoch)
        order = torch.randperm(len(self.lengths), generator=generator).tolist()
        batches = [order[i : i + self.batch_size] for i in range(0, len(order), self.batch_size)]
        if len(batches) > 1 and len(batches[-1]) < self.dp_size:
            batches[-2] += batches.pop()
        return batches

    def __len__(self) -> int:
        return self.batch_n

    def __iter__(self):
        for batch in self.batches(self.epoch)[self.skip :]:
            loads = [0] * self.dp_size
            shares = [[] for _ in range(self.dp_size)]
            for index in sorted(batch, key=lambda i: -self.lengths[i]):
                rank = loads.index(min(loads))
                loads[rank] += self.lengths[index]
                shares[rank].append(index)
            yield shares[self.dp_rank]

    # verl's checkpoint handler saves and loads the train loader's state
    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state: dict) -> None:
        pass
