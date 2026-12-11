"""Independent, right-padded episodes for sequence-parallel training."""

import math
import random
from collections import defaultdict
from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from turborua.sft.dataset import EpisodeSFTDataset


class PaddedEpisodes(EpisodeSFTDataset):
    def __init__(self, files, processor, image_root=None):
        super().__init__(files, processor, {"enable_thinking": True}, None, image_root)
        self.ending = self.tokenizer.encode("<|im_end|>\n", add_special_tokens=False)

    def metadata(self, index):
        row, _ = self.read(index)
        source = self.files[self.rows[index][0]].parent.name
        if source in ("expert_libero_official", "expert_extra"):
            source = "expert"
        text = self.processor.apply_chat_template(row["messages"], tokenize=False, **self.apply_chat_template_kwargs)
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        length = len(ids) + (self.IMAGE_TOKENS - 1) * ids.count(self.image_token_id)
        return source, row["suite"], row["task_id"], length

    def __getitem__(self, index):
        row, inputs = self.encode(index)
        ids = inputs["input_ids"][0]
        mask, _ = self.supervise(ids, row)
        # The generation prefix is context. The complete assistant suffix, including the newline, is a target.
        ends = ((ids == self.im_end_id) & mask.bool()).nonzero().flatten().tolist()
        if len(ends) != len(row["loss_message_indices"]):
            raise ValueError("Missing assistant target")
        for end in ends:
            if ids[end : end + len(self.ending)].tolist() != self.ending:
                raise ValueError("Unexpected assistant message ending")
            mask[end : end + len(self.ending)] = 1
        inputs["labels"] = inputs["input_ids"].masked_fill(~mask.bool(), -100)
        return inputs


@dataclass
class EpisodeCollator:
    pad_token_id: int

    def __call__(self, features):
        padding = {"input_ids": self.pad_token_id, "attention_mask": 0, "labels": -100, "mm_token_type_ids": 0}
        batch = {}
        for key, value in padding.items():
            if any(key in f for f in features):
                rows = [f[key][0] if key in f else torch.zeros_like(f["input_ids"][0]) for f in features]
                batch[key] = pad_sequence(rows, batch_first=True, padding_value=value)
        for key in ("pixel_values", "image_grid_thw"):
            images = [f[key] for f in features if key in f]
            if images:
                batch[key] = torch.cat(images)
        return batch


class MixedEpisodeSampler:
    """Prefer distinct tasks, then distinct sources, then nearby length quartiles."""

    def __init__(self, metadata, batch_size, seed):
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0
        order = sorted(range(len(metadata)), key=lambda i: metadata[i][-1])
        bands = {i: 4 * j // len(order) for j, i in enumerate(order)}
        self.keys = [(*row[:3], bands[i]) for i, row in enumerate(metadata)]

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return math.ceil(len(self.keys) / self.batch_size)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        groups = defaultdict(list)
        for i, key in enumerate(self.keys):
            groups[key].append(i)
        for group in groups.values():
            rng.shuffle(group)
        while groups:
            batch, tasks, sources = [], set(), set()
            while groups and len(batch) < self.batch_size:
                keys = list(groups)
                rng.shuffle(keys)
                band = self.keys[batch[0]][3] if batch else None
                key = min(
                    keys,
                    key=lambda k: (
                        k[1:3] in tasks,
                        k[0] in sources,
                        abs(k[3] - band) if band is not None else 0,
                        -len(groups[k]),
                    ),
                )
                batch.append(groups[key].pop())
                tasks.add(key[1:3])
                sources.add(key[0])
                if not groups[key]:
                    del groups[key]
            yield batch


class EpisodeLoader(DataLoader):
    def set_epoch(self, epoch):
        if hasattr(self.batch_sampler, "set_epoch"):
            self.batch_sampler.set_epoch(epoch)
