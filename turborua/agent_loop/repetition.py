"""A turn whose text runs into a loop: a block of reasoning repeated word for word, over and over, until the episode's
token budget runs out. Such a turn is generated CHUNK_TOKENS at a time and ended once its text ends in a block of
MIN_BLOCK..MAX_BLOCK characters repeated TURBORUA_REPEAT_STOP times in a row."""

from __future__ import annotations

import asyncio
from typing import Any

MIN_BLOCK = 300  # characters of the shortest repeated block that counts (degenerate.py judges shorter ones)
MAX_BLOCK = 30000  # characters of the longest
KEY = 200  # characters at the text's end whose earlier copies are the candidate blocks' starts
CHUNK_TOKENS = 4096  # tokens of a long turn generated between two checks


def tail_repeats(text: str) -> int:
    """Returns how many times in a row a block of MIN_BLOCK..MAX_BLOCK characters ends ``text``, 1 when none
    repeats."""
    end, key, best = len(text), text[-KEY:], 1
    if end < KEY + MIN_BLOCK:
        return best
    hi = end - KEY - 1
    while True:
        start = text.rfind(key, max(0, end - KEY - MAX_BLOCK), hi + 1)
        if start < 0:
            return best
        hi = start - 1
        block = end - KEY - start
        if block < MIN_BLOCK:
            continue
        repeats, last = 1, text[-block:]
        while end - (repeats + 1) * block >= 0 and text[end - (repeats + 1) * block : end - repeats * block] == last:
            repeats += 1
        best = max(best, repeats)


class RepeatStopServer:
    """The replicas' client for one trajectory, generating a turn CHUNK_TOKENS at a time, each request continuing the
    turn's tokens so far, and ending the turn once its text ends in a block repeated ``repeats`` times in a row.
    ``looped`` tells whether the last turn ended that way."""

    def __init__(self, server_manager: Any, tokenizer: Any, repeats: int) -> None:
        self.server_manager, self.tokenizer, self.repeats = server_manager, tokenizer, repeats
        # a turn ends at the end of its text (eos, im_end) or of a tool call
        self.stop_ids = {tokenizer.eos_token_id, tokenizer.pad_token_id}
        self.looped = False

    def __getattr__(self, name: str) -> Any:  # what the client does not change is the manager's
        if name == "server_manager":
            raise AttributeError(name)
        return getattr(self.server_manager, name)

    async def generate(self, *, prompt_ids: list[int], sampling_params: dict[str, Any], **kwargs) -> Any:
        self.looped = False
        limit = sampling_params["max_tokens"]
        stop_ids = self.stop_ids | set(sampling_params.get("stop_token_ids") or [])
        token_ids, log_probs, preempted = [], [], 0
        while True:
            n = min(CHUNK_TOKENS, limit - len(token_ids))
            output = await self.server_manager.generate(
                prompt_ids=prompt_ids + token_ids, sampling_params={**sampling_params, "max_tokens": n}, **kwargs
            )
            token_ids += output.token_ids
            log_probs += output.log_probs or []
            preempted += output.num_preempted or 0
            if (
                len(output.token_ids) < n  # the turn ended by itself
                or (output.token_ids and output.token_ids[-1] in stop_ids)
                or len(token_ids) >= limit
                or output.stop_reason == "aborted"
            ):
                break
            text = await asyncio.get_running_loop().run_in_executor(None, self.tokenizer.decode, token_ids)
            if tail_repeats(text) >= self.repeats:
                self.looped = True
                break

        return output.model_copy(
            update={"token_ids": token_ids, "log_probs": log_probs or None, "num_preempted": preempted}
        )
