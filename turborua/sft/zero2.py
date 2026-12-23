"""Qwen3.5 episode SFT with one sequence-parallel group and ZeRO-2."""

import argparse
import json
import shutil
from pathlib import Path

import torch
import torch.distributed as dist
from liger_kernel.transformers import apply_liger_kernel_to_qwen3_5
from omegaconf import OmegaConf
from transformers import (
    AutoProcessor,
    Qwen3_5ForConditionalGeneration,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)
from transformers.models.qwen3_5 import modeling_qwen3_5
from transformers.trainer_utils import get_last_checkpoint

from turborua.sft import sequence_parallel
from turborua.sft.dataset import resolve_sources
from turborua.sft.episodes import EpisodeCollator, EpisodeLoader, MixedEpisodeSampler, PaddedEpisodes


class EpisodeTrainer(Trainer):
    def get_train_dataloader(self):
        # All SP ranks must visit the same episodes. Share the cost of tokenizing the length index.
        dataset = self.train_dataset
        size = dist.get_world_size()
        local = [(i, dataset.metadata(i)) for i in range(dist.get_rank(), len(dataset), size)]
        shards = [None] * size
        dist.all_gather_object(shards, local)
        metadata = [row for _, row in sorted(item for shard in shards for item in shard)]
        sampler = MixedEpisodeSampler(metadata, self.args.per_device_train_batch_size, self.args.seed)
        if any(isinstance(callback, Preflight) for callback in self.callback_handler.callbacks):
            batches = list(sampler)
            longest = sorted(range(len(metadata)), key=lambda i: -metadata[i][-1])
            batches[2] = longest[: self.args.per_device_train_batch_size]
            sampler = batches
        return EpisodeLoader(
            dataset,
            batch_sampler=sampler,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            persistent_workers=self.args.dataloader_num_workers > 0,
            pin_memory=True,
        )

    def create_optimizer(self, model=None):
        if self.optimizer is None:
            groups = {}
            for name, parameter in (model or self.model).named_parameters():
                if not parameter.requires_grad:
                    continue
                lr = self.args.learning_rate * (0.5 if name.startswith("model.visual.merger.") else 1.0)
                decay = self.args.weight_decay if parameter.ndim > 1 and not name.endswith("bias") else 0.0
                groups.setdefault((lr, decay), []).append(parameter)
            self.optimizer = torch.optim.AdamW(
                [{"params": params, "lr": lr, "weight_decay": decay} for (lr, decay), params in groups.items()]
            )
        return self.optimizer

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        targets = sequence_parallel.shift_targets(labels, inputs["attention_mask"] if self.pack_episodes else None)
        count = targets.ne(-100).sum()
        if self.pack_episodes:
            self.padded_tokens = labels.numel()
            self.packed_tokens = targets.numel()
        outputs = model(
            **inputs, shift_labels=sequence_parallel.local_tokens(targets, -1, -100), num_items_in_batch=count
        )
        # ZeRO averages parameter gradients across ranks, but each rank scores only its own tokens.
        loss = outputs.loss * dist.get_world_size()
        self.supervised_tokens = count.item()
        return (loss, outputs) if return_outputs else loss

    def log(self, logs, start_time=None):
        if "loss" in logs:
            if self.pack_episodes:
                logs.update(padded_tokens=self.padded_tokens, packed_tokens=self.packed_tokens)
            logs.update(
                supervised_tokens=self.supervised_tokens,
                step=self.state.global_step,
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            )
        return super().log(logs, start_time)


RESUME_STATE_GLOBS = (
    "global_step*",
    "latest",
    "zero_to_fp32.py",
    "optimizer.pt",
    "scheduler.pt",
    "scaler.pt",
    "rng_state.pth",
    "rng_state_*.pth",
)


def _checkpoint_step(path: Path) -> int | None:
    prefix = "checkpoint-"
    if not path.name.startswith(prefix):
        return None
    suffix = path.name[len(prefix) :]
    return int(suffix) if suffix.isdigit() else None


def prune_resume_states(output_dir: Path, keep: Path) -> list[Path]:
    """Keep HF model weights on every saved epoch checkpoint, retaining resume state only on `keep`."""
    keep_resolved = keep.resolve()
    keep_step = _checkpoint_step(keep)
    removed = []
    for checkpoint in sorted(output_dir.glob("checkpoint-*")):
        if not checkpoint.is_dir() or checkpoint.resolve() == keep_resolved:
            continue
        step = _checkpoint_step(checkpoint)
        if keep_step is not None and (step is None or step >= keep_step):
            continue
        for pattern in RESUME_STATE_GLOBS:
            for artifact in sorted(checkpoint.glob(pattern)):
                if artifact.is_dir():
                    shutil.rmtree(artifact)
                else:
                    artifact.unlink()
                removed.append(artifact)
    return removed


class EpochExport(TrainerCallback):
    def on_save(self, args, state, control, **kwargs):
        if dist.is_initialized():
            dist.barrier()
        if state.is_world_process_zero:
            output_dir = Path(args.output_dir)
            checkpoint = output_dir / f"checkpoint-{state.global_step}"
            if state.epoch is not None and round(state.epoch) >= 1 and abs(state.epoch - round(state.epoch)) < 1e-6:
                export = checkpoint.parent.parent / "models" / f"epoch_{int(round(state.epoch))}"
                export.parent.mkdir(exist_ok=True)
                if not export.exists():
                    export.symlink_to(Path("../ckpt") / checkpoint.name, target_is_directory=True)
            if checkpoint.is_dir():
                prune_resume_states(output_dir, keep=checkpoint)
        if dist.is_initialized():
            dist.barrier()


class Preflight(TrainerCallback):
    """Exercise real updates without shortening the warmup or saving a partial run."""

    def on_train_begin(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            print(f"Schedule: {state.max_steps} steps, {args.get_warmup_steps(state.max_steps)} warmup")

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == 3:
            control.should_training_stop = True
            control.should_save = False

    def on_epoch_end(self, args, state, control, **kwargs):
        control.should_save = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--sources", nargs="+", required=True)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument(
        "--pack-episodes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pack independent episodes for the language model (default: enabled).",
    )
    parser.add_argument(
        "--stop-after-epoch", type=int, help="Stop after this epoch without shortening the LR schedule."
    )
    options = parser.parse_args()
    config = OmegaConf.load(Path(__file__).with_name("config.yaml"))
    stop = options.stop_after_epoch
    if stop is not None and not 1 <= stop <= config.trainer.total_epochs:
        parser.error(f"--stop-after-epoch must be between 1 and {config.trainer.total_epochs}")
    seed = config.trainer.seed
    set_seed(seed)
    output = options.run / "ckpt"
    resume = get_last_checkpoint(str(output)) if output.exists() else None
    if options.preflight and resume:
        raise ValueError("Use a fresh preflight directory")
    if stop is not None and resume and json.loads((Path(resume) / "trainer_state.json").read_text())["epoch"] >= stop:
        print(f"Already reached epoch {stop} at {resume}")
        return
    args = TrainingArguments(
        output_dir=str(output),
        bf16=True,
        per_device_train_batch_size=config.data.train_batch_size,
        gradient_accumulation_steps=1,
        num_train_epochs=config.trainer.total_epochs,
        learning_rate=config.optim.lr,
        weight_decay=config.optim.weight_decay,
        max_grad_norm=config.optim.clip_grad,
        warmup_steps=config.optim.lr_warmup_steps_ratio,
        lr_scheduler_type="cosine",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        deepspeed=str(Path(__file__).with_name("zero2.json")),
        seed=seed,
        data_seed=seed,
        logging_steps=1,
        save_strategy="epoch",
        remove_unused_columns=False,
        average_tokens_across_devices=False,
        dataloader_num_workers=2,
        report_to="none",
        disable_tqdm=True,
    )
    if not modeling_qwen3_5.is_fast_path_available:
        raise RuntimeError("Install flash-linear-attention and causal-conv1d for Qwen3.5 training")
    processor = AutoProcessor.from_pretrained(options.model, local_files_only=True)
    template = Path(__file__).parents[1] / "models/qwen3_5/chat_template.jinja"
    processor.chat_template = processor.tokenizer.chat_template = template.read_text()
    files, root = resolve_sources(options.data_dir, options.sources)
    dataset = PaddedEpisodes(files, processor, root)
    apply_liger_kernel_to_qwen3_5(
        rope=False, cross_entropy=False, fused_linear_cross_entropy=True, rms_norm=False, swiglu=False
    )
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        options.model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    )
    model.config.use_cache = False
    for name, parameter in model.named_parameters():
        if name.startswith("model.visual.") and not name.startswith("model.visual.merger."):
            parameter.requires_grad_(False)
    sequence_parallel.install(model, args.world_size, pack_episodes=options.pack_episodes)
    trainer = EpisodeTrainer(
        model=model,
        args=args,
        processing_class=processor,
        train_dataset=dataset,
        data_collator=EpisodeCollator(processor.tokenizer.pad_token_id),
        callbacks=[Preflight() if options.preflight else EpochExport()],
    )
    trainer.pack_episodes = options.pack_episodes
    if stop is not None:

        class StopAtEpoch(TrainerCallback):
            def on_epoch_end(self, args, state, control, **kwargs):
                if state.epoch >= stop:
                    control.should_training_stop = True

        trainer.add_callback(StopAtEpoch())
    trainer.train(resume_from_checkpoint=resume)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
