"""Sliding context window over completed turns of a multi-turn trajectory.

When enabled by ``TURBORUA_CONTEXT_KEEP_FIRST`` / ``TURBORUA_CONTEXT_KEEP_RECENT``, the agent loop keeps the system prompt, the
first ``keep_first`` completed turns, the most recent ``keep_recent`` completed turns, and the current user observation.
Each full turn retains its exact original user tokens (with aligned images), model-generated tokens (reasoning and final
answer), and turn-boundary tokens without re-rendering historical assistant messages through the chat template.

Optional extensions:
- ``TURBORUA_CONTEXT_COMPACT_EVICTED=1``: instead of dropping evicted middle turns, retain their compacted form in
  multi-turn format (text-only state + final JSON action by default).
- ``TURBORUA_CONTEXT_COMPACT_KEEP_IMAGES=1``: with ``TURBORUA_CONTEXT_COMPACT_EVICTED=1``, keep each evicted turn's original
  user observation and images intact and strip only the assistant's ``<think>`` reasoning trace.
- ``TURBORUA_CONTEXT_TRIGGER_TOKENS=T`` / ``TURBORUA_CONTEXT_TRIGGER_TURNS=K``: lazy compression gate; keep all completed turns
  in full until the uncompacted prompt reaches ``T`` tokens or ``K`` completed turns.
- ``TURBORUA_CONTEXT_MAX_MILESTONES=N`` (e.g. ``3`` or ``5``): pin up to ``N`` post-milestone confirmation turns in full
  outside the first/recent window whenever a proprioceptive state transition signals a milestone.
- ``TURBORUA_CONTEXT_TYPED_MILESTONES=1``: upgrade milestones to typed, lifecycle-managed slots (active grasp, latest
  failure/retry from empty close or mid-air slip, and persistent stage completion from release or large yaw rotation).
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

KEEP_FIRST_ENV = "TURBORUA_CONTEXT_KEEP_FIRST"
KEEP_RECENT_ENV = "TURBORUA_CONTEXT_KEEP_RECENT"
COMPACT_EVICTED_ENV = "TURBORUA_CONTEXT_COMPACT_EVICTED"
COMPACT_KEEP_IMAGES_ENV = "TURBORUA_CONTEXT_COMPACT_KEEP_IMAGES"
TRIGGER_TOKENS_ENV = "TURBORUA_CONTEXT_TRIGGER_TOKENS"
TRIGGER_TURNS_ENV = "TURBORUA_CONTEXT_TRIGGER_TURNS"
MAX_MILESTONES_ENV = "TURBORUA_CONTEXT_MAX_MILESTONES"
TYPED_MILESTONES_ENV = "TURBORUA_CONTEXT_TYPED_MILESTONES"
MILESTONE_RELEASE_PREV_MIN_ENV = "TURBORUA_CONTEXT_MILESTONE_RELEASE_PREV_MIN"
MILESTONE_RELEASE_PREV_MAX_ENV = "TURBORUA_CONTEXT_MILESTONE_RELEASE_PREV_MAX"
MILESTONE_RELEASE_CUR_MIN_ENV = "TURBORUA_CONTEXT_MILESTONE_RELEASE_CUR_MIN"
MILESTONE_YAW_DELTA_ENV = "TURBORUA_CONTEXT_MILESTONE_YAW_DELTA"
MILESTONE_GRASP_PREV_MIN_ENV = "TURBORUA_CONTEXT_MILESTONE_GRASP_PREV_MIN"
MILESTONE_GRASP_CUR_MIN_ENV = "TURBORUA_CONTEXT_MILESTONE_GRASP_CUR_MIN"
MILESTONE_GRASP_CUR_MAX_ENV = "TURBORUA_CONTEXT_MILESTONE_GRASP_CUR_MAX"
MILESTONE_EMPTY_CLOSE_MAX_ENV = "TURBORUA_CONTEXT_MILESTONE_EMPTY_CLOSE_MAX"
MILESTONE_SLIP_CUR_MAX_ENV = "TURBORUA_CONTEXT_MILESTONE_SLIP_CUR_MAX"

DEFAULT_MAX_MILESTONES = 3
MILESTONE_STAGE_KINDS = frozenset({"release", "yaw"})
MILESTONE_FAILURE_KINDS = frozenset({"empty_close", "slip"})
_THINK_CLOSE_RE = re.compile(r"^.*?</think>\s*", re.DOTALL)


def _parse_non_negative_int(name: str, raw: str | None) -> int:
    if raw is None or raw == "":
        return 0
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a non-negative integer, got {raw!r}") from exc
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value}")
    return value


def _parse_bool(name: str, raw: str | None) -> bool:
    if raw is None or raw == "":
        return False
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean flag (0/1/true/false), got {raw!r}")


def _parse_float(name: str, raw: str | None, default: float) -> float:
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a finite number, got {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {raw!r}")
    return value


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _angle_diff_rad(prev_angle: float, next_angle: float) -> float:
    """Shortest angular distance in radians wrapped to ``[0, pi]``."""
    return abs((next_angle - prev_angle + math.pi) % (2.0 * math.pi) - math.pi)


def compact_user_message(user_message: Mapping[str, Any], state: Mapping[str, Any] | None) -> dict[str, Any]:
    """Builds a text-only user message carrying the turn's proprioceptive state without camera images."""
    if state is not None:
        text = json.dumps(state)
    else:
        content = user_message.get("content")
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            parts: list[str] = []
            for idx, block in enumerate(content):
                if not isinstance(block, Mapping) or block.get("type") != "text":
                    continue
                next_block = content[idx + 1] if idx + 1 < len(content) else None
                block_text = str(block.get("text", ""))
                # Skip camera-label headers like "[cam0]" that only label an immediately following image block.
                if (
                    isinstance(next_block, Mapping)
                    and next_block.get("type") == "image"
                    and block_text.startswith("[")
                    and block_text.endswith("]")
                ):
                    continue
                parts.append(block_text)
            text = "\n".join(parts)
        else:
            text = ""
    return {"role": "user", "content": [{"type": "text", "text": text}]}


def compact_assistant_message(assistant_message: Mapping[str, Any], action: Mapping[str, Any] | None) -> dict[str, Any]:
    """Builds a reasoning-free assistant message carrying only the turn's final JSON action."""
    if action is not None:
        text = f"```json\n{json.dumps(action)}\n```"
    else:
        raw = assistant_message.get("content")
        text = _THINK_CLOSE_RE.sub("", raw).strip() if isinstance(raw, str) else ""
    return {"role": "assistant", "content": text}


@dataclass(frozen=True)
class MilestoneThresholds:
    """Proprioceptive state-transition thresholds that identify milestone transitions without environment privilege.

    Defaults are calibrated offline on robot manipulation trajectories (zero runtime access to environment progress):
    - ``release``: valid object release (including thin-rim grasps above 0.55 cm while filtering empty closes <= 0.55 cm)
    - ``yaw``: large wrist yaw rotation (> 0.5 rad)
    - ``grasp``: open gripper (>= 6.5 cm) closing onto an object (0.65 < width < 6.8 cm)
    - ``empty_close``: open gripper (>= 6.5 cm) pinching shut (<= 0.55 cm) without holding an object
    - ``slip``: holding gripper (0.65 < width < 6.8 cm) collapsing shut (<= 0.45 cm) without an open command
    """

    release_prev_min: float = 0.55
    release_prev_max: float = 7.0
    release_cur_min: float = 7.0
    yaw_delta_min: float = 0.5
    grasp_prev_min: float = 6.5
    grasp_cur_min: float = 0.65
    grasp_cur_max: float = 6.8
    empty_close_max: float = 0.55
    slip_cur_max: float = 0.45

    def __post_init__(self) -> None:
        for name, value in (
            ("release_prev_min", self.release_prev_min),
            ("release_prev_max", self.release_prev_max),
            ("release_cur_min", self.release_cur_min),
            ("yaw_delta_min", self.yaw_delta_min),
            ("grasp_prev_min", self.grasp_prev_min),
            ("grasp_cur_min", self.grasp_cur_min),
            ("grasp_cur_max", self.grasp_cur_max),
            ("empty_close_max", self.empty_close_max),
            ("slip_cur_max", self.slip_cur_max),
        ):
            if not _is_finite_number(value):
                raise ValueError(f"{name} must be a finite number, got {value!r}")
        if self.release_prev_min < 0 or self.release_prev_max <= self.release_prev_min:
            raise ValueError(
                f"invalid release previous-width range: ({self.release_prev_min}, {self.release_prev_max})"
            )
        if self.release_cur_min <= 0 or self.yaw_delta_min <= 0:
            raise ValueError(
                f"release_cur_min ({self.release_cur_min}) and yaw_delta_min ({self.yaw_delta_min}) must be positive"
            )
        if self.grasp_prev_min <= 0:
            raise ValueError(f"grasp_prev_min ({self.grasp_prev_min}) must be positive")
        if self.grasp_cur_min < 0 or self.grasp_cur_max <= self.grasp_cur_min:
            raise ValueError(f"invalid grasp width range: ({self.grasp_cur_min}, {self.grasp_cur_max})")
        if self.empty_close_max < 0 or self.slip_cur_max < 0:
            raise ValueError(
                f"empty_close_max ({self.empty_close_max}) and slip_cur_max ({self.slip_cur_max}) must be non-negative"
            )

    def matches(self, prev_state: Mapping[str, Any] | None, next_state: Mapping[str, Any] | None) -> bool:
        """Returns True when ``prev_state -> next_state`` shows a valid release or large yaw rotation."""
        if not isinstance(prev_state, Mapping) or not isinstance(next_state, Mapping):
            return False
        for part, prev_part in prev_state.items():
            next_part = next_state.get(part)
            if not isinstance(prev_part, Mapping) or not isinstance(next_part, Mapping):
                continue

            prev_width = prev_part.get("width")
            next_width = next_part.get("width")
            if _is_finite_number(prev_width) and _is_finite_number(next_width):
                if (
                    self.release_prev_min < float(prev_width) < self.release_prev_max
                    and float(next_width) >= self.release_cur_min
                ):
                    return True

            prev_yaw = prev_part.get("yaw")
            next_yaw = next_part.get("yaw")
            if _is_finite_number(prev_yaw) and _is_finite_number(next_yaw):
                if _angle_diff_rad(float(prev_yaw), float(next_yaw)) > self.yaw_delta_min:
                    return True

        return False

    def classify(
        self,
        prev_state: Mapping[str, Any] | None,
        next_state: Mapping[str, Any] | None,
        action: Mapping[str, Any] | None = None,
    ) -> str | None:
        """Classifies ``prev_state -> next_state`` into a typed proprioceptive milestone kind or None.

        Returns one of ``"release"``, ``"grasp"``, ``"slip"``, ``"empty_close"``, ``"yaw"``, or ``None``.
        Priority when multiple signals fire on one step: ``release > grasp > slip > empty_close > yaw``.
        """
        if not isinstance(prev_state, Mapping) or not isinstance(next_state, Mapping):
            return None

        detected: set[str] = set()
        for part, prev_part in prev_state.items():
            next_part = next_state.get(part)
            if not isinstance(prev_part, Mapping) or not isinstance(next_part, Mapping):
                continue

            action_part = action.get(part) if isinstance(action, Mapping) else None
            raw_act_width = action_part.get("width") if isinstance(action_part, Mapping) else None
            act_width = float(raw_act_width) if _is_finite_number(raw_act_width) else None

            prev_width = prev_part.get("width")
            next_width = next_part.get("width")
            if _is_finite_number(prev_width) and _is_finite_number(next_width):
                pw = float(prev_width)
                nw = float(next_width)
                if self.release_prev_min < pw < self.release_prev_max and nw >= self.release_cur_min:
                    detected.add("release")
                elif pw >= self.grasp_prev_min:
                    if self.grasp_cur_min < nw < self.grasp_cur_max:
                        detected.add("grasp")
                    elif nw <= self.empty_close_max and (act_width is None or act_width < 0):
                        detected.add("empty_close")
                elif (
                    self.grasp_cur_min < pw < self.grasp_cur_max
                    and nw <= self.slip_cur_max
                    and (act_width is None or act_width <= 0)
                ):
                    detected.add("slip")

            prev_yaw = prev_part.get("yaw")
            next_yaw = next_part.get("yaw")
            if _is_finite_number(prev_yaw) and _is_finite_number(next_yaw):
                if _angle_diff_rad(float(prev_yaw), float(next_yaw)) > self.yaw_delta_min:
                    detected.add("yaw")

        for kind in ("release", "grasp", "slip", "empty_close", "yaw"):
            if kind in detected:
                return kind
        return None


@dataclass(frozen=True)
class ContextWindowConfig:
    """How initial, recent, milestone, and evicted completed turns are arranged ahead of the current user turn."""

    keep_first: int
    keep_recent: int
    compact_evicted: bool = False
    compact_keep_images: bool = False
    trigger_tokens: int = 0
    trigger_turns: int = 0
    max_milestones: int = 0
    typed_milestones: bool = False
    milestone_thresholds: MilestoneThresholds = field(default_factory=MilestoneThresholds)

    def __post_init__(self) -> None:
        if self.keep_first < 0 or self.keep_recent < 0:
            raise ValueError(
                f"context window sizes must be non-negative, got keep_first={self.keep_first}, "
                f"keep_recent={self.keep_recent}"
            )
        if self.compact_keep_images and not self.compact_evicted:
            raise ValueError("compact_keep_images requires compact_evicted=True")
        if self.trigger_tokens < 0 or self.trigger_turns < 0:
            raise ValueError(
                f"trigger thresholds must be non-negative, got trigger_tokens={self.trigger_tokens}, "
                f"trigger_turns={self.trigger_turns}"
            )
        if self.max_milestones < 0:
            raise ValueError(f"max_milestones must be non-negative, got {self.max_milestones}")
        if self.typed_milestones and self.max_milestones <= 0:
            raise ValueError("typed_milestones requires max_milestones > 0")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> ContextWindowConfig | None:
        """Parses window settings from the worker environment; returns None when the window is not configured."""
        source = os.environ if env is None else env
        raw_first = source.get(KEEP_FIRST_ENV, "").strip()
        raw_recent = source.get(KEEP_RECENT_ENV, "").strip()
        raw_compact = source.get(COMPACT_EVICTED_ENV, "").strip()
        raw_keep_images = source.get(COMPACT_KEEP_IMAGES_ENV, "").strip()
        raw_trigger_tokens = source.get(TRIGGER_TOKENS_ENV, "").strip()
        raw_trigger_turns = source.get(TRIGGER_TURNS_ENV, "").strip()
        raw_milestones = source.get(MAX_MILESTONES_ENV, "").strip()
        raw_typed = source.get(TYPED_MILESTONES_ENV, "").strip()
        raw_thresholds = {
            MILESTONE_RELEASE_PREV_MIN_ENV: source.get(MILESTONE_RELEASE_PREV_MIN_ENV, "").strip(),
            MILESTONE_RELEASE_PREV_MAX_ENV: source.get(MILESTONE_RELEASE_PREV_MAX_ENV, "").strip(),
            MILESTONE_RELEASE_CUR_MIN_ENV: source.get(MILESTONE_RELEASE_CUR_MIN_ENV, "").strip(),
            MILESTONE_YAW_DELTA_ENV: source.get(MILESTONE_YAW_DELTA_ENV, "").strip(),
            MILESTONE_GRASP_PREV_MIN_ENV: source.get(MILESTONE_GRASP_PREV_MIN_ENV, "").strip(),
            MILESTONE_GRASP_CUR_MIN_ENV: source.get(MILESTONE_GRASP_CUR_MIN_ENV, "").strip(),
            MILESTONE_GRASP_CUR_MAX_ENV: source.get(MILESTONE_GRASP_CUR_MAX_ENV, "").strip(),
            MILESTONE_EMPTY_CLOSE_MAX_ENV: source.get(MILESTONE_EMPTY_CLOSE_MAX_ENV, "").strip(),
            MILESTONE_SLIP_CUR_MAX_ENV: source.get(MILESTONE_SLIP_CUR_MAX_ENV, "").strip(),
        }

        if not raw_first and not raw_recent:
            if (
                raw_compact
                or raw_keep_images
                or raw_trigger_tokens
                or raw_trigger_turns
                or raw_milestones
                or raw_typed
                or any(raw_thresholds.values())
            ):
                raise ValueError(
                    f"{KEEP_FIRST_ENV} or {KEEP_RECENT_ENV} must be set when using "
                    f"{COMPACT_EVICTED_ENV} / {COMPACT_KEEP_IMAGES_ENV} / {TRIGGER_TOKENS_ENV} / "
                    f"{TRIGGER_TURNS_ENV} / {MAX_MILESTONES_ENV} / {TYPED_MILESTONES_ENV}"
                )
            return None

        defaults = MilestoneThresholds()
        thresholds = MilestoneThresholds(
            release_prev_min=_parse_float(
                MILESTONE_RELEASE_PREV_MIN_ENV,
                raw_thresholds[MILESTONE_RELEASE_PREV_MIN_ENV],
                defaults.release_prev_min,
            ),
            release_prev_max=_parse_float(
                MILESTONE_RELEASE_PREV_MAX_ENV,
                raw_thresholds[MILESTONE_RELEASE_PREV_MAX_ENV],
                defaults.release_prev_max,
            ),
            release_cur_min=_parse_float(
                MILESTONE_RELEASE_CUR_MIN_ENV,
                raw_thresholds[MILESTONE_RELEASE_CUR_MIN_ENV],
                defaults.release_cur_min,
            ),
            yaw_delta_min=_parse_float(
                MILESTONE_YAW_DELTA_ENV,
                raw_thresholds[MILESTONE_YAW_DELTA_ENV],
                defaults.yaw_delta_min,
            ),
            grasp_prev_min=_parse_float(
                MILESTONE_GRASP_PREV_MIN_ENV,
                raw_thresholds[MILESTONE_GRASP_PREV_MIN_ENV],
                defaults.grasp_prev_min,
            ),
            grasp_cur_min=_parse_float(
                MILESTONE_GRASP_CUR_MIN_ENV,
                raw_thresholds[MILESTONE_GRASP_CUR_MIN_ENV],
                defaults.grasp_cur_min,
            ),
            grasp_cur_max=_parse_float(
                MILESTONE_GRASP_CUR_MAX_ENV,
                raw_thresholds[MILESTONE_GRASP_CUR_MAX_ENV],
                defaults.grasp_cur_max,
            ),
            empty_close_max=_parse_float(
                MILESTONE_EMPTY_CLOSE_MAX_ENV,
                raw_thresholds[MILESTONE_EMPTY_CLOSE_MAX_ENV],
                defaults.empty_close_max,
            ),
            slip_cur_max=_parse_float(
                MILESTONE_SLIP_CUR_MAX_ENV,
                raw_thresholds[MILESTONE_SLIP_CUR_MAX_ENV],
                defaults.slip_cur_max,
            ),
        )
        return cls(
            keep_first=_parse_non_negative_int(KEEP_FIRST_ENV, raw_first),
            keep_recent=_parse_non_negative_int(KEEP_RECENT_ENV, raw_recent),
            compact_evicted=_parse_bool(COMPACT_EVICTED_ENV, raw_compact),
            compact_keep_images=_parse_bool(COMPACT_KEEP_IMAGES_ENV, raw_keep_images),
            trigger_tokens=_parse_non_negative_int(TRIGGER_TOKENS_ENV, raw_trigger_tokens),
            trigger_turns=_parse_non_negative_int(TRIGGER_TURNS_ENV, raw_trigger_turns),
            max_milestones=_parse_non_negative_int(MAX_MILESTONES_ENV, raw_milestones),
            typed_milestones=_parse_bool(TYPED_MILESTONES_ENV, raw_typed),
            milestone_thresholds=thresholds,
        )

    def should_compress(self, num_completed: int, full_context_tokens: int) -> bool:
        """Whether window eviction/compaction is active given the episode's uncompacted turn and token counts."""
        if self.trigger_tokens == 0 and self.trigger_turns == 0:
            return True
        if self.trigger_tokens > 0 and full_context_tokens >= self.trigger_tokens:
            return True
        if self.trigger_turns > 0 and num_completed >= self.trigger_turns:
            return True
        return False

    def select(self, num_completed: int) -> list[int]:
        """Returns sorted 0-based indices of base (first + recent) completed turns kept in full."""
        if num_completed <= 0:
            return []
        first_end = min(self.keep_first, num_completed)
        recent_start = max(num_completed - self.keep_recent, first_end) if self.keep_recent > 0 else num_completed
        return list(range(0, first_end)) + list(range(recent_start, num_completed))

    def select_with_milestones(
        self, num_completed: int, pinned_indices: Sequence[int] = ()
    ) -> tuple[list[int], list[int]]:
        """Returns ``(full_indices, active_milestone_indices)`` in chronological order.

        At most ``max_milestones`` pinned turns outside the base first/recent window are retained in full (preferring
        the most recent milestones if more than ``max_milestones`` accumulate).
        """
        base = self.select(num_completed)
        if self.max_milestones <= 0 or not pinned_indices:
            return base, []
        base_set = set(base)
        extra_pinned = sorted({idx for idx in pinned_indices if 0 <= idx < num_completed and idx not in base_set})
        active_milestones = extra_pinned[-self.max_milestones :]
        return sorted(base_set | set(active_milestones)), active_milestones

    def select_typed_milestones(
        self, num_completed: int, milestone_kinds: Sequence[str | None]
    ) -> tuple[list[int], list[int]]:
        """Selects full turns using typed, lifecycle-managed milestone slots outside the base first/recent window.

        Slot allocation within ``max_milestones``:
        - Up to 1 slot for the currently active ``grasp`` (cleared by a later ``release``, ``slip``, or ``empty_close``).
        - Up to 1 slot for the most recent unresolved failure (``empty_close`` or ``slip``; cleared on ``release``).
        - Remaining slots (up to ``max_milestones``) filled by the most recent persistent stage milestones
          (``release`` or ``yaw``), which are never crowded out by grasp/retry slots once completed.
        """
        base = self.select(num_completed)
        if self.max_milestones <= 0 or num_completed <= 0:
            return base, []
        if len(milestone_kinds) < num_completed:
            raise ValueError(
                f"milestone_kinds length ({len(milestone_kinds)}) is smaller than num_completed ({num_completed})"
            )

        stage_indices: list[int] = []
        active_grasp: int | None = None
        active_failure: int | None = None

        for idx in range(num_completed):
            kind = milestone_kinds[idx]
            if kind == "release":
                stage_indices.append(idx)
                active_grasp = None
                active_failure = None
            elif kind == "yaw":
                stage_indices.append(idx)
            elif kind == "grasp":
                active_grasp = idx
            elif kind in MILESTONE_FAILURE_KINDS:
                active_grasp = None
                active_failure = idx

        base_set = set(base)
        chosen: list[int] = []
        if active_grasp is not None and active_grasp not in base_set and len(chosen) < self.max_milestones:
            chosen.append(active_grasp)
        if (
            active_failure is not None
            and active_failure not in base_set
            and active_failure not in chosen
            and len(chosen) < self.max_milestones
        ):
            chosen.append(active_failure)

        remaining = self.max_milestones - len(chosen)
        if remaining > 0:
            stage_candidates = [idx for idx in stage_indices if idx not in base_set and idx not in chosen]
            chosen.extend(stage_candidates[-remaining:])

        active_milestones = sorted(chosen)
        return sorted(base_set | set(active_milestones)), active_milestones


@dataclass(frozen=True)
class CompactTurn:
    """Compacted representation of a completed turn (text-only state+action, or original user+images with no CoT)."""

    user_message: dict[str, Any]
    assistant_message: dict[str, Any]
    user_token_ids: list[int]
    assistant_token_ids: list[int]
    images: list[Any] = field(default_factory=list)


@dataclass
class CompletedTurn:
    """One finished user-assistant exchange in its exact continuous-token form."""

    user_message: dict[str, Any]
    assistant_message: dict[str, Any]
    user_token_ids: list[int]
    assistant_token_ids: list[int]
    boundary_token_ids: list[int]
    images: list[Any]
    assistant_logprobs: list[float] | None = None
    pinned: bool = False
    milestone_kind: str | None = None
    compact: CompactTurn | None = None


@dataclass(frozen=True)
class WindowSnapshot:
    """Rebuilt active context for the next generation turn."""

    messages: list[dict[str, Any]]
    prompt_ids: list[int]
    response_mask: list[int]
    response_logprobs: list[float] | None
    image_data: list[Any]
    evicted_turns: int
    compacted_turns: int = 0
    active_milestones: int = 0
    compression_active: bool = False


class SlidingContextWindow:
    """Maintains per-turn token and image segments and rebuilds the active sliding window before each new turn."""

    def __init__(self, config: ContextWindowConfig) -> None:
        self.config = config
        self.system_message: dict[str, Any] | None = None
        self.system_token_ids: list[int] = []
        self.completed_turns: list[CompletedTurn] = []
        self.current_user_message: dict[str, Any] | None = None
        self.current_user_token_ids: list[int] = []
        self.current_images: list[Any] = []
        self.current_state: Mapping[str, Any] | None = None
        self.current_turn_pinned = False
        self.current_milestone_kind: str | None = None
        self.current_assistant_token_ids: list[int] = []
        self.current_assistant_logprobs: list[float] | None = None
        self.evicted_turns = 0
        self.compacted_turns = 0
        self.active_milestones = 0
        self.max_active_milestones = 0
        self.compression_triggered = False
        self.trigger_turn: int | None = None

    @property
    def total_milestones(self) -> int:
        """Total milestone confirmation turns marked during the episode (completed plus active)."""
        return sum(1 for turn in self.completed_turns if turn.pinned or turn.milestone_kind is not None) + int(
            self.current_turn_pinned or self.current_milestone_kind is not None
        )

    @property
    def milestone_counts(self) -> dict[str, int]:
        """Counts of detected milestones grouped by kind across completed turns plus the active turn."""
        counts: dict[str, int] = {}
        for turn in self.completed_turns:
            kind = turn.milestone_kind or ("release" if turn.pinned else None)
            if kind is not None:
                counts[kind] = counts.get(kind, 0) + 1
        active_kind = self.current_milestone_kind or ("release" if self.current_turn_pinned else None)
        if active_kind is not None:
            counts[active_kind] = counts.get(active_kind, 0) + 1
        return counts

    def start(
        self,
        system_message: dict[str, Any],
        user_message: dict[str, Any],
        initial_prompt_ids: list[int],
        images: list[Any],
        *,
        system_token_ids: list[int] | None = None,
        initial_state: Mapping[str, Any] | None = None,
    ) -> None:
        """Initializes the window from the episode's system prompt and first user turn.

        When ``system_token_ids`` is omitted (the common case when ``keep_first >= 1``), the system prefix stays
        attached to the first turn's user tokens so the initial prompt is preserved verbatim. When ``keep_first == 0``,
        the caller passes ``system_token_ids`` so the system prompt survives even after turn 1 is evicted or compacted.
        """
        self.system_message = system_message
        self.completed_turns = []
        self.current_user_message = user_message
        self.current_images = list(images)
        self.current_state = initial_state
        self.current_turn_pinned = False
        self.current_milestone_kind = None
        self.current_assistant_token_ids = []
        self.current_assistant_logprobs = None
        self.evicted_turns = 0
        self.compacted_turns = 0
        self.active_milestones = 0
        self.max_active_milestones = 0
        self.compression_triggered = False
        self.trigger_turn = None

        if system_token_ids is None:
            self.system_token_ids = []
            self.current_user_token_ids = list(initial_prompt_ids)
        else:
            prefix = list(system_token_ids)
            if list(initial_prompt_ids[: len(prefix)]) != prefix:
                raise ValueError("system_token_ids must be a prefix of initial_prompt_ids")
            self.system_token_ids = prefix
            self.current_user_token_ids = list(initial_prompt_ids[len(prefix) :])

    def needs_compact_for_current_turn(self) -> bool:
        """Whether the finishing turn may later be rendered in compacted form and therefore needs a compact cache."""
        return self.config.compact_evicted and len(self.completed_turns) >= self.config.keep_first

    def classify_milestone_transition(
        self, next_state: Mapping[str, Any] | None, action: Mapping[str, Any] | None = None
    ) -> str | None:
        """Classifies ``current_state -> next_state`` into a milestone kind (or None when milestones are disabled)."""
        if self.config.max_milestones <= 0:
            return None
        if self.config.typed_milestones:
            return self.config.milestone_thresholds.classify(self.current_state, next_state, action)
        return "release" if self.config.milestone_thresholds.matches(self.current_state, next_state) else None

    def is_milestone_transition(
        self, next_state: Mapping[str, Any] | None, action: Mapping[str, Any] | None = None
    ) -> bool:
        """Whether moving from ``current_state`` to ``next_state`` qualifies the next turn as a milestone."""
        return self.classify_milestone_transition(next_state, action) is not None

    def record_assistant_turn(
        self,
        assistant_token_ids: list[int],
        assistant_logprobs: list[float] | None = None,
    ) -> None:
        """Records the raw tokens and optional log-probabilities generated for the current turn."""
        self.current_assistant_token_ids = list(assistant_token_ids)
        if assistant_logprobs is None:
            self.current_assistant_logprobs = None
        else:
            if len(assistant_logprobs) != len(assistant_token_ids):
                raise ValueError(
                    f"assistant_logprobs length ({len(assistant_logprobs)}) does not match "
                    f"assistant_token_ids length ({len(assistant_token_ids)})"
                )
            self.current_assistant_logprobs = list(assistant_logprobs)

    def preview_next_turn(
        self,
        *,
        assistant_message: dict[str, Any],
        next_user_message: dict[str, Any],
        merge_result: Any,
        next_user_images: list[Any],
        track_logprobs: bool,
        compact_turn: CompactTurn | None = None,
    ) -> tuple[CompletedTurn, list[int], WindowSnapshot]:
        """Builds the active window for ``next_user_message`` without mutating window state."""
        if self.system_message is None or self.current_user_message is None:
            raise RuntimeError("SlidingContextWindow.start() must be called before preview_next_turn()")

        removed = int(getattr(merge_result, "removed_prefix_token_count", 0) or 0)
        if removed:
            if removed > len(self.current_assistant_token_ids):
                raise ValueError(
                    f"merge removed {removed} prefix tokens from an assistant turn of "
                    f"{len(self.current_assistant_token_ids)} tokens"
                )
            assistant_ids = list(self.current_assistant_token_ids[:-removed])
            assistant_logprobs = (
                list(self.current_assistant_logprobs[:-removed])
                if self.current_assistant_logprobs is not None
                else None
            )
        else:
            assistant_ids = list(self.current_assistant_token_ids)
            assistant_logprobs = (
                list(self.current_assistant_logprobs) if self.current_assistant_logprobs is not None else None
            )

        boundary_ids = list(getattr(merge_result, "inserted_token_ids", ()) or ())
        appended = int(getattr(merge_result, "appended_token_count", 0) or 0)
        next_user_ids = list(merge_result.token_ids[-appended:]) if appended else []

        finished = CompletedTurn(
            user_message=self.current_user_message,
            assistant_message=assistant_message,
            user_token_ids=list(self.current_user_token_ids),
            assistant_token_ids=assistant_ids,
            boundary_token_ids=boundary_ids,
            images=list(self.current_images),
            assistant_logprobs=assistant_logprobs,
            pinned=self.current_turn_pinned or self.current_milestone_kind is not None,
            milestone_kind=self.current_milestone_kind,
            compact=compact_turn,
        )

        all_completed = [*self.completed_turns, finished]
        full_context_tokens = (
            len(self.system_token_ids)
            + sum(len(t.user_token_ids) + len(t.assistant_token_ids) + len(t.boundary_token_ids) for t in all_completed)
            + len(next_user_ids)
        )
        compression_active = self.config.should_compress(len(all_completed), full_context_tokens)

        if not compression_active:
            full_indices = list(range(len(all_completed)))
            active_milestone_indices: list[int] = []
        elif self.config.typed_milestones:
            milestone_kinds = [turn.milestone_kind or ("release" if turn.pinned else None) for turn in all_completed]
            full_indices, active_milestone_indices = self.config.select_typed_milestones(
                len(all_completed), milestone_kinds
            )
        else:
            pinned_indices = [
                idx for idx, turn in enumerate(all_completed) if turn.pinned or turn.milestone_kind is not None
            ]
            full_indices, active_milestone_indices = self.config.select_with_milestones(
                len(all_completed), pinned_indices
            )

        full_set = set(full_indices)
        evicted_turns = len(all_completed) - len(full_indices)

        rendered_turns: list[tuple[CompletedTurn, bool]] = []
        if self.config.compact_evicted:
            for idx, turn in enumerate(all_completed):
                is_full = idx in full_set
                if not is_full and turn.compact is None:
                    raise ValueError(f"compact representation missing for evicted turn {idx}")
                rendered_turns.append((turn, is_full))
            compacted_turns = evicted_turns
        else:
            rendered_turns = [(all_completed[idx], True) for idx in full_indices]
            compacted_turns = 0

        messages: list[dict[str, Any]] = [self.system_message]
        prompt_ids: list[int] = list(self.system_token_ids)
        response_mask: list[int] = []
        response_logprobs: list[float] | None = [] if track_logprobs else None
        image_data: list[Any] = []

        def append_masked(token_ids: list[int], mask_value: int, logprobs: list[float] | None = None) -> None:
            if not token_ids:
                return
            prompt_ids.extend(token_ids)
            response_mask.extend([mask_value] * len(token_ids))
            if response_logprobs is not None:
                if logprobs is not None:
                    response_logprobs.extend(logprobs)
                else:
                    response_logprobs.extend([0.0] * len(token_ids))

        if rendered_turns:
            first, first_is_full = rendered_turns[0]
            if first_is_full:
                messages.extend([first.user_message, first.assistant_message])
                prompt_ids.extend(first.user_token_ids)
                image_data.extend(first.images)
                append_masked(first.assistant_token_ids, 1, first.assistant_logprobs)
                append_masked(first.boundary_token_ids, 0)
            else:
                assert first.compact is not None
                messages.extend([first.compact.user_message, first.compact.assistant_message])
                prompt_ids.extend(first.compact.user_token_ids)
                image_data.extend(first.compact.images)
                append_masked(first.compact.assistant_token_ids, 0)

            for turn, is_full in rendered_turns[1:]:
                if is_full:
                    messages.extend([turn.user_message, turn.assistant_message])
                    image_data.extend(turn.images)
                    append_masked(turn.user_token_ids, 0)
                    append_masked(turn.assistant_token_ids, 1, turn.assistant_logprobs)
                    append_masked(turn.boundary_token_ids, 0)
                else:
                    assert turn.compact is not None
                    messages.extend([turn.compact.user_message, turn.compact.assistant_message])
                    image_data.extend(turn.compact.images)
                    append_masked(turn.compact.user_token_ids, 0)
                    append_masked(turn.compact.assistant_token_ids, 0)

            messages.append(next_user_message)
            image_data.extend(next_user_images)
            append_masked(next_user_ids, 0)
        else:
            messages.append(next_user_message)
            prompt_ids.extend(next_user_ids)
            image_data.extend(next_user_images)

        snapshot = WindowSnapshot(
            messages=messages,
            prompt_ids=prompt_ids,
            response_mask=response_mask,
            response_logprobs=response_logprobs,
            image_data=image_data,
            evicted_turns=evicted_turns,
            compacted_turns=compacted_turns,
            active_milestones=len(active_milestone_indices),
            compression_active=compression_active,
        )
        return finished, next_user_ids, snapshot

    def commit_next_turn(
        self,
        finished_turn: CompletedTurn,
        next_user_message: dict[str, Any],
        next_user_token_ids: list[int],
        next_user_images: list[Any],
        evicted_turns: int,
        *,
        compacted_turns: int = 0,
        active_milestones: int = 0,
        next_state: Mapping[str, Any] | None = None,
        next_turn_pinned: bool = False,
        next_milestone_kind: str | None = None,
    ) -> None:
        """Commits the previewed turn transition once budget and context limits pass."""
        self.completed_turns.append(finished_turn)
        self.current_user_message = next_user_message
        self.current_user_token_ids = list(next_user_token_ids)
        self.current_images = list(next_user_images)
        self.current_state = next_state
        self.current_milestone_kind = next_milestone_kind
        self.current_turn_pinned = next_turn_pinned or next_milestone_kind is not None
        self.current_assistant_token_ids = []
        self.current_assistant_logprobs = None
        self.evicted_turns = evicted_turns
        self.compacted_turns = compacted_turns
        self.active_milestones = active_milestones
        self.max_active_milestones = max(self.max_active_milestones, active_milestones)
        if evicted_turns > 0 and not self.compression_triggered:
            self.compression_triggered = True
            # 1-based index of the upcoming turn (len(completed_turns) completed + 1 current)
            self.trigger_turn = len(self.completed_turns) + 1
