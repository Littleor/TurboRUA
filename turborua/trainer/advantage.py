from __future__ import annotations

import os
from collections import defaultdict
from itertools import combinations
from typing import Any

import numpy as np
import torch

from turborua.agent_loop.episode import EndReason
from turborua.utils.logging_utils import get_logger
from verl.trainer.ppo.core_algos import register_adv_est

logger = get_logger(__name__, default_level="INFO")

# a failed turn (its answer has no usable action or has degenerated, TurboRUAAgentLoopOutput's failed_turn) is marked in the
# reward tensor by +MARK on its first token, or where a degenerate one's garbage starts, and -MARK on the next, which
# leaves the trajectory's reward as it is
FAILED_TURN_MARK = 2.0**-20
# the advantage of a failed turn's tokens at most: one standard deviation of its group below the mean
FAILED_TURN_ADVANTAGE = -1.0
# with TURBORUA_TURN_LENGTH_PENALTY=<p> in the trainer's environment, a turn's tokens past its length get an advantage of at
# most -p * (tokens past it) / (the cap - its length), down to -p at the cap: the first turn plans the task, the later
# ones each take one action (successful episodes' later turns: 97% within 8,000 tokens)
FIRST_TURN_LENGTH = 20000
TURN_LENGTH = 8000
TURN_LENGTH_CAP = 32000  # the cap without TURBORUA_TURN_TOKENS, where a turn is cut off and fails


def efficiency_pair(a: dict, b: dict) -> float:
    """Signed relative savings for a over b. Conflicting cost rankings are a tie."""
    dn, dt = b["actions"] - a["actions"], b["steps"] - a["steps"]
    if dn * dt < 0:
        return 0.0
    return (dn / max(a["actions"], b["actions"], 1) + dt / max(a["steps"], b["steps"], 1)) / 2


def efficiency_offsets(rows_by_uid, scores, earned, metadata, beta, gap_fraction=None, dtype_eps=0.0):
    """Compare peers within the same outcome and reached subgoals. Bound changes across outcome tiers."""
    offsets = np.zeros(len(scores))
    for rows in rows_by_uid.values():
        levels = sorted({earned[i] for i in rows})
        gap = min((high - low for low, high in zip(levels, levels[1:])), default=float("inf"))
        # Historical runs applied the gap bound before the pairwise savings.
        scale = min(beta, gap / 4) if gap_fraction is None else beta
        tiers = defaultdict(list)
        for i in rows:
            if metadata[i] and scores[i] > 0:
                tiers[scores[i], metadata[i]["tier"]].append(i)
        for peers in tiers.values():
            for i, j in combinations(peers, 2):
                change = scale * efficiency_pair(metadata[i], metadata[j]) / (len(peers) - 1)
                offsets[i] += change
                offsets[j] -= change
            if gap_fraction is not None:
                # Rescale the whole tier together to preserve its zero sum and its internal ranking.
                peak = np.abs(offsets[peers]).max()
                roundoff = dtype_eps * (max(abs(levels[0]), abs(levels[-1])) + 0.5)
                cap = min(0.5, max(0.0, gap_fraction * gap - roundoff))
                if peak > cap:
                    offsets[peers] *= cap / peak
    return offsets


@register_adv_est("grpo_progress")
def compute_grpo_progress_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    epsilon: float = 1e-6,
    config: Any = None,
    adv_extra=None,
    adv_metrics=None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GRPO's outcome advantage (algorithm.adv_estimator=grpo_progress) for a reward that sits on the token that earned
    it (TurboRUAAgentLoopOutput's reward_token): the tokens up to it get the trajectory's advantage within its group, the
    ones after it, which a failed trajectory spends past its best milestone, that advantage at most 0: no credit for
    what earned nothing, and no blame beyond the trajectory's own. A reward on the last token is GRPO's. The tokens of a
    failed turn, the trajectory's last, from its mark (FAILED_TURN_MARK) get FAILED_TURN_ADVANTAGE at most, whatever the
    trajectory earned; with TURBORUA_TURN_LENGTH_PENALTY, a turn's tokens past its length get a penalty on a ramp
    (TURN_LENGTH). With algorithm.failure_prefix_floor, a failure the environment ended (out of steps) gets at least 0
    on its tokens up to its best milestone: the turns that earned it are not blamed for the ones after; a language
    failure (a failed turn, a budget run out) is not held; the efficiency offsets keep the floor and the floored
    trajectories' order, and a failure on the floor (raised to it, or at its group's mean) takes none. adv_extra, per
    trajectory, is the agent loop's
    extra_fields["advantage"] (algorithm.adv_extra_key=advantage): how its episode ended and its efficiency."""
    marks = token_level_rewards == FAILED_TURN_MARK
    marks[:, :-1] &= token_level_rewards[:, 1:] == -FAILED_TURN_MARK
    marks[:, -1] = False
    failed_turn = torch.where(marks.any(dim=-1), marks.int().argmax(dim=-1), token_level_rewards.shape[1])
    token_level_rewards = token_level_rewards.masked_fill(marks | marks.roll(1, dims=-1), 0.0)

    scores = token_level_rewards.sum(dim=-1)
    norm_by_std = config.get("norm_adv_by_std_in_grpo", True) if config is not None else True

    rows_by_uid = defaultdict(list)
    for row, uid in enumerate(index):
        rows_by_uid[uid].append(row)
    mean, std = torch.zeros_like(scores), torch.ones_like(scores)
    for rows in rows_by_uid.values():
        if len(rows) > 1:  # a group of one: GRPO's mean 0, std 1
            mean[rows] = scores[rows].mean()
            std[rows] = scores[rows].std() if norm_by_std else 1.0
    std = std + epsilon if norm_by_std else std

    positions = torch.arange(token_level_rewards.shape[1], device=scores.device)
    # the reward's token, the last one when there is none (no reward: the whole trajectory gets its advantage)
    reward_token = torch.where(token_level_rewards != 0, positions, torch.full_like(positions, -1)).max(dim=-1).values
    reward_token = torch.where(reward_token < 0, token_level_rewards.shape[1] - 1, reward_token)
    earned = ((scores - mean) / std).unsqueeze(-1)
    # a score at its group's mean earns 0, not the sign float32 rounding gives it with the order of the rows
    earned = earned.masked_fill(earned.abs() < 1e-6, 0.0)
    prefix = positions <= reward_token.unsqueeze(-1)
    efficiency = bool(config and config.get("efficiency_beta", 0))
    floor = bool(config and config.get("failure_prefix_floor"))
    if (efficiency or floor) and (adv_extra is None or len(adv_extra) != len(scores)):
        raise ValueError("Advantage metadata missing from the training batch")
    base = earned
    if floor:
        held = earned.new_tensor([row["end_reason"] == EndReason.ENV for row in adv_extra], dtype=torch.bool)
        held &= (scores > 0) & (scores < 1)  # a failure past a milestone (a success's score is 1)
        base = torch.where(held.unsqueeze(-1), earned.clamp(min=0.0), earned)
    prefix_adv = base
    if efficiency:
        metadata = [row["efficiency"] for row in adv_extra]
        # a failure on the floor, raised to 0 or at its group's mean, takes no offset: one could lift it over a higher
        # milestone there, and the floor would cut the negative half of its tier's
        if floor:
            raised = (held & (earned.squeeze(-1) <= 0)).tolist()
            metadata = [None if up else row for row, up in zip(metadata, raised, strict=True)]
        fraction = config.get("efficiency_gap_fraction")
        if fraction is not None and not 0 < fraction < 0.5:
            raise ValueError("efficiency_gap_fraction must be strictly between 0 and 0.5")
        # bounded by the gaps between the floored levels, so the offsets keep their order (and the floor after them)
        offsets = efficiency_offsets(
            rows_by_uid,
            scores.tolist(),
            base.flatten().tolist(),
            metadata,
            config["efficiency_beta"],
            fraction,
            torch.finfo(earned.dtype).eps,
        )
        prefix_adv = base + earned.new_tensor(offsets).unsqueeze(-1)
        if floor:
            prefix_adv = torch.where(held.unsqueeze(-1), prefix_adv.clamp(min=0.0), prefix_adv)
    advantages = torch.where(prefix, prefix_adv, earned.clamp(max=0.0))
    advantages = (
        torch.where(positions >= failed_turn.unsqueeze(-1), earned.clamp(max=FAILED_TURN_ADVANTAGE), advantages)
        * response_mask
    )
    penalty = float(os.environ.get("TURBORUA_TURN_LENGTH_PENALTY") or 0)
    if penalty:
        over = turn_overlength(response_mask)
        advantages = torch.where(over > 0, torch.minimum(advantages, -penalty * over), advantages)

    if efficiency:
        # Count actual changed tokens after masks and both penalties, relative to the same batch without efficiency.
        active = prefix & response_mask.bool() & (positions < failed_turn.unsqueeze(-1)) & (base != prefix_adv)
        if penalty:
            active &= (over == 0) | (torch.minimum(base, prefix_adv) < -penalty * over)
        magnitudes = np.abs(offsets)
        changed = int(active.any(dim=1).sum())
        diagnostics = {
            "efficiency/adjusted_rows": int(np.count_nonzero(offsets)),
            "efficiency/effective_rows": changed,
            "efficiency/effective_row_fraction": changed / len(scores),
            "efficiency/effective_token_fraction": active.sum().item() / max(1, response_mask.sum().item()),
            "efficiency/eligible_rows": sum(bool(row) for row in metadata),
            "efficiency/offset_abs_max": float(magnitudes.max()),
        }
        base_values = base.flatten().tolist()
        prefix_values = prefix_adv.flatten().tolist()
        kinds = defaultdict(list)
        min_ratio = None
        for rows in rows_by_uid.values():
            all_success = all(metadata[i] and metadata[i]["tier"] == "success" for i in rows)
            bounds = defaultdict(list)
            for i in rows:
                bounds[base_values[i]].append(prefix_values[i])
                if metadata[i]:
                    kind = (
                        "peak_failure"
                        if metadata[i]["tier"] != "success"
                        else ("all_success" if all_success else "mixed_success")
                    )
                    kinds[kind].append(magnitudes[i])
            levels = sorted(bounds)
            for low, high in zip(levels, levels[1:]):
                ratio = (min(bounds[high]) - max(bounds[low])) / (high - low)
                min_ratio = ratio if min_ratio is None else min(min_ratio, ratio)
        if min_ratio is not None:
            diagnostics["efficiency/min_gap_retained"] = min_ratio
        for kind, values in {"all": magnitudes, **kinds}.items():
            median, p90 = np.quantile(values, [0.5, 0.9])
            diagnostics[f"efficiency/{kind}_offset_p50"] = float(median)
            diagnostics[f"efficiency/{kind}_offset_p90"] = float(p90)
        if adv_metrics is not None:
            adv_metrics.update(diagnostics)
        logger.info("EFFICIENCY_BATCH %s", diagnostics)

    return advantages, advantages


def penalized(token_level_rewards: torch.Tensor, response_mask: torch.Tensor) -> torch.Tensor:
    """Whether each trajectory has tokens grpo_progress penalizes whatever its group earned: a failed turn's, or with
    TURBORUA_TURN_LENGTH_PENALTY those past a turn's length (a group whose rewards are all the same still has them)."""
    marks = (token_level_rewards[:, :-1] == FAILED_TURN_MARK) & (token_level_rewards[:, 1:] == -FAILED_TURN_MARK)
    result = marks.any(dim=-1)
    if float(os.environ.get("TURBORUA_TURN_LENGTH_PENALTY") or 0):
        result |= (turn_overlength(response_mask) > 0).any(dim=-1)

    return result


def turn_overlength(response_mask: torch.Tensor) -> torch.Tensor:
    """Each token's share of the way from its turn's length to the cap, the run's TURBORUA_TURN_TOKENS or TURN_LENGTH_CAP
    (0 within the length, 1 at most); a turn is a run of the model's tokens (mask 1) between the messages injected into
    the response (mask 0)."""
    cap = int(os.environ.get("TURBORUA_TURN_TOKENS") or TURN_LENGTH_CAP)
    generated = response_mask.bool()
    positions = torch.arange(generated.shape[1], device=generated.device).expand_as(generated)
    starts = generated & ~torch.nn.functional.pad(generated[:, :-1], (1, 0))
    turn = starts.cumsum(dim=-1)  # 1 for the first turn
    in_turn = positions - torch.where(starts, positions, 0).cummax(dim=-1).values  # the token's place in its turn
    length = torch.where(turn == 1, FIRST_TURN_LENGTH, TURN_LENGTH)
    # a cap within a turn's length cuts the turn off before it runs past it
    room = cap - length

    return torch.where(room > 0, (in_turn - length + 1) / room.clamp(min=1), 0.0).clamp(0.0, 1.0) * generated
