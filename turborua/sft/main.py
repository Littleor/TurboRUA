import os
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from tensordict.tensorclass import NonTensorData
from torch.utils.data import DataLoader

from turborua.sft.dataset import EpisodeBatchSampler, EpisodeSFTDataset, resolve_sources
from turborua.sft.engine import TurboRUASFTEngine
from verl.trainer.sft_trainer import SFTTrainer
from verl.utils import tensordict_utils as tu
from verl.utils.checkpoint import CheckpointHandler
from verl.utils.dataset.dataset_utils import SFTTensorCollator
from verl.utils.distributed import destroy_global_process_group, initialize_global_process_group
from verl.utils.torch_functional import masked_sum
from verl.utils.tracking import Tracking

PARTS = {"cot": EpisodeSFTDataset.COT, "action": EpisodeSFTDataset.ANSWER}  # loss_parts, by metric name


def sft_loss_by_part(model_output, data, dp_group=None, cot_weight: float = 1.0):
    """verl's SFT loss with each reasoning token's NLL weighted by cot_weight and each answer token's by 1, their sum
    divided by the update's supervised tokens (cot_weight 1: the token mean), and each part's summed NLL and tokens."""
    nll = -model_output["log_probs"].values()
    # log_probs[t] scores token t + 1, as sft_loss rolls the loss mask
    parts = torch.roll(data["loss_parts"].values(), shifts=-1, dims=0)
    weights = (parts == EpisodeSFTDataset.ANSWER) + cot_weight * (parts == EpisodeSFTDataset.COT)
    # the denominator and the data-parallel factor of sft_loss: the update's supervised tokens over every rank
    loss = masked_sum(nll * weights, weights > 0) / data["batch_num_tokens"] * data["dp_size"]

    metrics = {}
    with torch.no_grad():
        for name, part in PARTS.items():
            mask = parts == part
            metrics[f"nll_sum/{name}"] = nll[mask].double().sum().item()
            metrics[f"tokens/{name}"] = mask.sum().item()

    return loss, metrics


def total(values) -> float:
    """The sum of a metric's values over the micro-batches and the data-parallel ranks."""
    return sum(total(value) for value in values) if isinstance(values, list) else values


class TurboRUASFTTrainer(SFTTrainer):
    """verl's SFT trainer on TurboRUA's episodes and TurboRUA's FSDP engine (the RL actor's kernels and precision): an update
    per train_batch_size episodes, the loss and its CoT/action parts to the loggers, a checkpoint at every epoch's end
    (and every save_freq updates), each epoch's exported as a Hugging Face model in the background."""

    def _resolve_chat_template(self) -> Path:
        chat_template = self.config.data.chat_template
        if chat_template:
            path = Path(chat_template)
            if not path.is_file() and not path.is_absolute():
                candidate = Path(__file__).resolve().parents[2] / path
                if candidate.is_file():
                    path = candidate
        else:
            path = Path(self.config.data.data_dir) / "metadata" / "chat_template.jinja"
        if not path.is_file():
            raise FileNotFoundError(f"SFT chat template not found: {path}")
        return path.resolve()

    def _build_config(self):
        super()._build_config()

        # the chat template keeping every assistant turn's reasoning in context, matching the agent loop
        self.chat_template_path = self._resolve_chat_template()
        template = self.chat_template_path.read_text()
        self.model_config.processor.chat_template = template
        self.model_config.tokenizer.chat_template = template

    def _build_dataset(self):
        data = self.config.data
        files, image_root = resolve_sources(Path(data.data_dir), list(data.sources))
        self.train_dataset = EpisodeSFTDataset(
            files,
            self.model_config.processor,
            data.apply_chat_template_kwargs,
            data.pixel_dtype,
            image_root=image_root,
        )
        self.val_dataset = None

    def _build_engine(self):
        super()._build_engine()
        self.training_client.set_loss_fn(loss_fn=partial(sft_loss_by_part, cot_weight=self.config.loss.cot_weight))

    def _build_dataloader(self):
        data = self.config.data
        self.global_batch_size = data.train_batch_size
        self.batch_sampler = EpisodeBatchSampler(
            self.train_dataset.lengths,
            data.train_batch_size,
            self.engine.get_data_parallel_rank(),
            self.engine.get_data_parallel_size(),
            self.config.trainer.seed,
        )
        self.train_dataloader = DataLoader(
            self.train_dataset,
            batch_sampler=self.batch_sampler,
            collate_fn=SFTTensorCollator(data.pad_mode),
            num_workers=data.num_workers,
        )
        self.val_dataloader = None

    def _build_ckpt_handler(self):
        trainer = self.config.trainer
        self.ckpt_handler = CheckpointHandler(
            engine=self.engine,
            train_dataloader=self.batch_sampler,
            default_local_dir=trainer.default_local_dir,
            max_ckpt_to_keep=trainer.max_ckpt_to_keep,
            resume_mode=trainer.resume_mode,
            resume_from_path=trainer.resume_from_path,
        )

    def fit(self):
        is_logging = self.engine.is_mp_src_rank_with_outputs() and self.engine.get_data_parallel_rank() == 0
        if is_logging:
            tracking = Tracking(
                project_name=self.config.trainer.project_name,
                experiment_name=self.config.trainer.experiment_name,
                default_backend=self.config.trainer.logger,
                config=OmegaConf.to_container(self.config, resolve=True),
            )

        meta_info = {
            "use_remove_padding": self.config.model.use_remove_padding,
            "use_dynamic_bsz": self.config.data.use_dynamic_bsz,
            "max_token_len_per_gpu": self.config.data.max_token_len_per_gpu,
            "micro_batch_size_per_gpu": self.config.data.micro_batch_size_per_gpu,
            "temperature": 1.0,
            "global_batch_size": self.global_batch_size,
            "pad_mode": self.config.data.pad_mode,
            "pad_token_id": self.model_config.tokenizer.pad_token_id,
        }

        global_step = self.resume_global_step
        start_epoch, skip = divmod(global_step, self.steps_per_epoch)
        exports = []
        total_tokens = 0
        for epoch in range(start_epoch, self.config.trainer.total_epochs):
            self.batch_sampler.set_epoch(epoch, skip if epoch == start_epoch else 0)
            step_start = time.perf_counter()
            for batch in self.train_dataloader:
                global_step += 1
                data_seconds = time.perf_counter() - step_start  # waiting for the loader's workers

                data = tu.get_tensordict(tensor_dict=batch, non_tensor_dict=meta_info)
                tu.maybe_fix_3d_position_ids(data)
                # every rank's sequence lengths, for the MFU
                seqlens = [None] * self.engine.get_data_parallel_size()
                torch.distributed.all_gather_object(
                    seqlens, data["input_ids"].offsets().diff().tolist(), self.engine.get_data_parallel_group()
                )
                seqlens = [n for rank_seqlens in seqlens for n in rank_seqlens]
                tu.assign_non_tensor(data, update_lr_scheduler=True, global_token_num=NonTensorData(seqlens))

                output = self.training_client.train_batch(data=data)

                if is_logging:
                    metrics = tu.get(output, "metrics")
                    for key in ("loss", "grad_norm", "lr", "mfu"):
                        if key in metrics:
                            metrics[f"train/{key}"] = metrics.pop(key)
                    metrics["train/clipped"] = float(metrics["train/grad_norm"] > self.config.optim.clip_grad)
                    nll_total = supervised = 0
                    for name in PARTS:
                        nll, tokens = total(metrics.pop(f"nll_sum/{name}")), total(metrics.pop(f"tokens/{name}"))
                        metrics[f"train/{name}_loss"] = nll / max(tokens, 1)
                        metrics[f"train/{name}_tokens"] = tokens
                        nll_total, supervised = nll_total + nll, supervised + tokens
                    # the unweighted token mean, train/loss with cot_weight 1
                    metrics["train/nll"] = nll_total / max(supervised, 1)
                    total_tokens += sum(seqlens)
                    metrics["train/tokens"] = sum(seqlens)
                    metrics["train/episodes"] = len(seqlens)
                    metrics["train/total_tokens(B)"] = total_tokens / 1e9
                    metrics["train/epoch"] = global_step / self.steps_per_epoch
                    metrics["perf/step_seconds"] = time.perf_counter() - step_start
                    metrics["perf/data_seconds"] = data_seconds
                    metrics["perf/tokens_per_second"] = sum(seqlens) / metrics["perf/step_seconds"]
                    tracking.log(data=metrics, step=global_step)

                is_last_step = global_step >= self.total_training_steps
                is_epoch_end = global_step % self.steps_per_epoch == 0
                if is_last_step or is_epoch_end or (self.save_freq > 0 and global_step % self.save_freq == 0):
                    self.ckpt_handler.save_checkpoint(step=global_step)
                    if is_epoch_end and self.rank == 0 and self.config.trainer.export_dir:
                        exports.append(self.export(global_step, global_step // self.steps_per_epoch))
                if is_last_step:
                    break
                step_start = time.perf_counter()
            if global_step >= self.total_training_steps:
                break

        for export in exports:
            if export.wait() != 0:
                raise RuntimeError(f"the export {export.args} failed")

    def export(self, step: int, epoch: int) -> subprocess.Popen:
        """Exports the checkpoint of an epoch's end in the background, on the host."""
        command = [sys.executable, "-m", "turborua.sft.export"]
        command += ["--checkpoint", str(Path(self.config.trainer.default_local_dir) / f"global_step_{step}")]
        command += ["--model", self.config.model.path, "--chat-template", str(self.chat_template_path)]
        command += ["--fp32-modules", *self.config.trainer.export_fp32_modules]
        command += ["--target", str(Path(self.config.trainer.export_dir) / f"epoch_{epoch}")]
        return subprocess.Popen(command, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})


@hydra.main(config_path=".", config_name="config", version_base=None)
def main(config: DictConfig) -> None:
    # verl's engine lookup builds the SFT engine, under its own vendor key
    os.environ["VERL_ENGINE_VENDOR"] = TurboRUASFTEngine.VENDOR
    initialize_global_process_group()
    TurboRUASFTTrainer(config).fit()
    destroy_global_process_group()


if __name__ == "__main__":
    main()
