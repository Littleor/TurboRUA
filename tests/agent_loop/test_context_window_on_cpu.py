import asyncio
import json
import types
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from turborua.agent_loop.agent_loop import TurboRUAAgentLoop
from turborua.agent_loop.context_window import (
    DEFAULT_MAX_MILESTONES,
    ContextWindowConfig,
    MilestoneThresholds,
    SlidingContextWindow,
    compact_assistant_message,
    compact_user_message,
)
from turborua.agent_loop.episode import EndReason, Episode
from turborua.monitor.progress_tracker import ProgressTracker
from turborua.sim.env import EpisodeLost
from verl.experimental.agent_loop.agent_loop import AgentLoopOutput
from verl.experimental.agent_loop.tool_parser import FunctionCall
from verl.tools.schemas import OpenAIFunctionParametersSchema, OpenAIFunctionSchema, OpenAIFunctionToolSchema
from verl.workers.rollout.replica import TokenOutput

ENV_CLASS = "tests.WindowEnv"
INSTRUCTION = "put both bowls into the basket"
ROW = {"uid": "window-group", "global_steps": 70}


@dataclass(frozen=True)
class FakeMergeResult:
    token_ids: list[int]
    appended_token_count: int
    kind: str = "context"
    inserted_token_ids: list[int] = field(default_factory=list)
    removed_prefix_token_count: int = 0


def _encode(text: str) -> list[int]:
    return [ord(ch) for ch in text]


def _decode(token_ids: list[int]) -> str:
    return "".join(chr(tok) for tok in token_ids)


class FakeContinuousTokenBuilder:
    """Minimal char-level builder matching ChatML + thinking + newline boundary behavior."""

    def _render_user_turn(self, message: dict, *, add_generation_prompt: bool) -> list[int]:
        parts = []
        for block in message["content"]:
            if block["type"] == "image":
                parts.append(f"<IMG:{block['image']}>")
            else:
                parts.append(block["text"])
        text = f"<|im_start|>user\n{''.join(parts)}<|im_end|>\n"
        if add_generation_prompt:
            text += "<|im_start|>assistant\n<think>\n"
        return _encode(text)

    def _render_assistant_turn(self, message: dict) -> list[int]:
        text = f"<|im_start|>assistant\n<think>\n\n</think>\n\n{message['content']}<|im_end|>\n"
        return _encode(text)

    def _tokenize_single_non_tool(
        self, message: dict, *, tools: list[dict] | None = None, add_generation_prompt: bool = False
    ) -> list[int]:
        del tools
        if message["role"] == "assistant":
            return self._render_assistant_turn(message)
        return self._render_user_turn(message, add_generation_prompt=add_generation_prompt)

    async def build_initial_tokens(self, messages: list[dict], tools: list[dict] | None = None, **kwargs) -> list[int]:
        del tools, kwargs
        system_text = f"<|im_start|>system\n{messages[0]['content']}<|im_end|>\n"
        return _encode(system_text) + self._render_user_turn(messages[1], add_generation_prompt=True)

    async def merge_assistant_token(
        self,
        runtime_token_ids: list[int],
        assistant_token_ids: list[int],
        response_mask: list[int],
        response_logprobs: list[float] | None = None,
        assistant_logprobs: list[float] | None = None,
    ):
        merged = list(runtime_token_ids) + list(assistant_token_ids)
        mask = list(response_mask) + [1] * len(assistant_token_ids)
        logprobs = None
        if response_logprobs is not None or assistant_logprobs is not None:
            base = list(response_logprobs or [])
            added = list(assistant_logprobs) if assistant_logprobs is not None else [0.0] * len(assistant_token_ids)
            logprobs = base + added
        return (
            FakeMergeResult(token_ids=merged, appended_token_count=len(assistant_token_ids), kind="assistant"),
            mask,
            logprobs,
        )

    async def merge_context_msg(
        self,
        previous_messages: list[dict],
        updated_messages: list[dict],
        runtime_token_ids: list[int],
        response_mask: list[int],
        response_logprobs: list[float] | None = None,
        tools: list[dict] | None = None,
    ):
        del tools
        assert updated_messages[: len(previous_messages)] == previous_messages
        appended_message = updated_messages[-1]
        prefix = list(runtime_token_ids)
        inserted: list[int] = []
        if _decode(prefix).endswith("<|im_end|>"):
            inserted = _encode("\n")
            prefix.extend(inserted)
        appended_ids = self._render_user_turn(appended_message, add_generation_prompt=True)
        merged = prefix + appended_ids
        extra_zeros = len(inserted) + len(appended_ids)
        mask = list(response_mask) + [0] * extra_zeros
        logprobs = (list(response_logprobs) + [0.0] * extra_zeros) if response_logprobs is not None else None
        return (
            FakeMergeResult(
                token_ids=merged,
                appended_token_count=len(appended_ids),
                kind="context",
                inserted_token_ids=inserted,
            ),
            mask,
            logprobs,
        )


class MultiTurnTool:
    """Deterministic multi-turn environment emitting two tagged frames per observation."""

    env_class = types.SimpleNamespace(
        task_name=lambda env_args: env_args["task"],
        MAX_STEP_N_BY_SUITE={},
    )
    config = {}
    tool_schema = OpenAIFunctionToolSchema(
        type="function",
        function=OpenAIFunctionSchema(
            name=ENV_CLASS,
            description="Execute the next action and return the observation.",
            parameters=OpenAIFunctionParametersSchema(type="object", properties={}),
        ),
    )

    def __init__(
        self,
        total_turns: int,
        fail_once_at_turn: int | None = None,
        states: list[dict] | None = None,
    ) -> None:
        self.total_turns = total_turns
        self.fail_once_at_turn = fail_once_at_turn
        self.states = states
        self.did_fail = False
        self.turn = 0
        self.closed: list[Episode] = []

    def _state_for(self, turn_num: int) -> dict | None:
        if self.states is None:
            return None
        return self.states[turn_num - 1]

    def _obs(self, turn_num: int) -> list[dict]:
        state = self._state_for(turn_num)
        header = f"{json.dumps(state)}\n\nOBS_T{turn_num}" if state is not None else f"OBS_T{turn_num}"
        return [
            {"type": "text", "text": header},
            {"type": "text", "text": "[cam0]"},
            {"type": "image", "image": f"img_t{turn_num}_cam0"},
            {"type": "text", "text": "[cam1]"},
            {"type": "image", "image": f"img_t{turn_num}_cam1"},
        ]

    async def open(self, episode: Episode) -> tuple[list[dict], dict]:
        del episode
        self.turn = 1
        result = {"instruction": INSTRUCTION}
        state = self._state_for(1)
        if state is not None:
            result["state"] = state
        return self._obs(1), result

    def system_prompt(self, result: dict) -> str:
        return f"SYS:{result['instruction']}"

    async def step(self, episode: Episode, action: dict) -> tuple[list[dict] | None, dict]:
        del episode, action
        if self.fail_once_at_turn is not None and not self.did_fail and self.turn == self.fail_once_at_turn:
            self.did_fail = True
            raise EpisodeLost("simulated simulator restart")
        done = self.turn >= self.total_turns
        if done:
            return None, {"actions": [[0.0] * 7], "rewards": [1.0], "done": True}
        self.turn += 1
        result = {"actions": [[0.0] * 7], "rewards": [0.0], "done": False}
        state = self._state_for(self.turn)
        if state is not None:
            result["state"] = state
        return self._obs(self.turn), result

    async def close(self, episode: Episode) -> None:
        self.closed.append(episode)


class FakeToolParser:
    stop_token_ids: list[int] = []

    async def extract_tool_calls(self, response_ids: list[int], tools: list) -> tuple[str, list[FunctionCall]]:
        text = _decode(response_ids)
        start = text.rfind("```json\n")
        end = text.rfind("\n```")
        args = text[start + len("```json\n") : end] if start != -1 and end > start else json.dumps({"step": 1})
        return text, [FunctionCall(name=tools[0].function.name, arguments=args)]

    async def parse(self, response_ids: list[int], tools: list) -> tuple[str, list[FunctionCall]]:
        return await self.extract_tool_calls(response_ids, tools)


class RecordingServer:
    """Records every generation request's decoded prompt and images, returning distinct CoT + JSON per turn."""

    def __init__(self, *, with_logprobs: bool = True) -> None:
        self.with_logprobs = with_logprobs
        self.calls: list[dict] = []
        self.turn = 0

    async def generate(self, *, prompt_ids: list[int], sampling_params: dict, image_data=None, **kwargs) -> TokenOutput:
        del kwargs
        self.turn += 1
        prompt_text = _decode(prompt_ids)
        self.calls.append(
            {
                "turn": self.turn,
                "prompt_ids": list(prompt_ids),
                "prompt_text": prompt_text,
                "images": list(image_data or []),
                "max_tokens": sampling_params["max_tokens"],
            }
        )
        reply = f"COT_T{self.turn}\n</think>\n\n```json\n{{\"turn\": {self.turn}}}\n```<|im_end|>"
        token_ids = _encode(reply)
        log_probs = [-0.1 * self.turn] * len(token_ids) if self.with_logprobs else None
        return TokenOutput(token_ids=token_ids, log_probs=log_probs, num_preempted=0, extra_fields={})


class WindowHarness:
    """Drives TurboRUAAgentLoop end to end across multiple turns with FakeContinuousTokenBuilder and RecordingServer."""

    def __init__(
        self,
        monkeypatch,
        *,
        total_turns: int,
        response_length: int = 256_000,
        max_model_len: int = 260_096,
        with_logprobs: bool = True,
        fail_once_at_turn: int | None = None,
        states: list[dict] | None = None,
    ) -> None:
        monkeypatch.setattr(ProgressTracker, "report_trajectory", staticmethod(lambda record: None))
        monkeypatch.setenv("TURBORUA_LOG_TURNS", "0")
        self.builder = FakeContinuousTokenBuilder()
        self.server = RecordingServer(with_logprobs=with_logprobs)
        self.tool = MultiTurnTool(total_turns=total_turns, fail_once_at_turn=fail_once_at_turn, states=states)

        self.loop = object.__new__(TurboRUAAgentLoop)
        self.loop.tools = {ENV_CLASS: self.tool}
        self.loop.tool_schemas = [self.tool.tool_schema.model_dump(exclude_unset=True, exclude_none=True)]
        self.loop.tool_parser = FakeToolParser()
        self.loop.server_manager = self.server
        self.loop.continuous_token_builder = self.builder
        self.loop.ct_build_initial_tokens = self.builder.build_initial_tokens
        self.loop.ct_merge_assistant_token = self.builder.merge_assistant_token
        self.loop.ct_merge_context_msg = self.builder.merge_context_msg
        self.loop._assert_mm_supported = lambda has_mm: None
        self.loop.build_sglang_video_payload = lambda videos, mm_inputs: None
        self.loop.process_multi_modal_info = self._empty_mm
        self.loop._get_mm_processor_kwargs = lambda audios: {}
        self.loop.tokenizer = types.SimpleNamespace(decode=_decode)
        self.loop.processor = None
        self.loop.mm_processor_kwargs = {}
        self.loop.response_length = response_length
        self.loop.prompt_length = 4096
        self.loop.max_user_turns = None
        self.loop.max_assistant_turns = None
        self.loop.max_parallel_calls = 1
        self.loop.rollout_config = types.SimpleNamespace(full_determinism=False, max_model_len=max_model_len)
        self.loop.context_window = None
        self.loop._window = None
        self.loop.total_generated_tokens = 0
        self.loop.max_context_tokens = 0
        self.loop.turn_ends = []
        self.loop.turn_start = 0
        self.loop.garbage_start = 0
        self.loop.budget_loop = False

    @staticmethod
    async def _empty_mm(messages: list[dict]) -> dict:
        del messages
        return {}

    def run(self) -> AgentLoopOutput:
        async def _execute() -> AgentLoopOutput:
            self.loop.loop = asyncio.get_running_loop()
            extra_info = {"tool_selection": [ENV_CLASS], "env": json.dumps({"task": "stack_bowls"})}
            return await self.loop.run({}, raw_prompt=[], extra_info=extra_info, **ROW)

        return asyncio.run(_execute())


def test_context_window_config_parsing_and_selection():
    assert ContextWindowConfig.from_env({}) is None
    assert ContextWindowConfig.from_env({"TURBORUA_CONTEXT_KEEP_FIRST": "", "TURBORUA_CONTEXT_KEEP_RECENT": ""}) is None
    assert ContextWindowConfig.from_env({"TURBORUA_CONTEXT_KEEP_FIRST": "1", "TURBORUA_CONTEXT_KEEP_RECENT": "3"}) == (
        ContextWindowConfig(keep_first=1, keep_recent=3)
    )
    assert ContextWindowConfig.from_env({"TURBORUA_CONTEXT_KEEP_RECENT": "3"}) == ContextWindowConfig(
        keep_first=0, keep_recent=3
    )

    with pytest.raises(ValueError):
        ContextWindowConfig.from_env({"TURBORUA_CONTEXT_KEEP_FIRST": "-1"})
    with pytest.raises(ValueError):
        ContextWindowConfig.from_env({"TURBORUA_CONTEXT_KEEP_RECENT": "abc"})

    cfg = ContextWindowConfig(keep_first=1, keep_recent=3)
    assert cfg.select(0) == []
    assert cfg.select(1) == [0]
    assert cfg.select(2) == [0, 1]
    assert cfg.select(3) == [0, 1, 2]
    assert cfg.select(4) == [0, 1, 2, 3]
    assert cfg.select(5) == [0, 2, 3, 4]
    assert cfg.select(6) == [0, 3, 4, 5]
    assert cfg.select(7) == [0, 4, 5, 6]

    assert ContextWindowConfig(keep_first=0, keep_recent=2).select(5) == [3, 4]
    assert ContextWindowConfig(keep_first=1, keep_recent=0).select(5) == [0]
    assert ContextWindowConfig(keep_first=0, keep_recent=0).select(5) == []


def test_sliding_window_keeps_first_and_recent_three_turns_with_full_cot_and_aligned_images(monkeypatch):
    # Baseline without sliding window over 8 turns
    monkeypatch.delenv("TURBORUA_CONTEXT_KEEP_FIRST", raising=False)
    monkeypatch.delenv("TURBORUA_CONTEXT_KEEP_RECENT", raising=False)
    baseline = WindowHarness(monkeypatch, total_turns=8)
    baseline.run()

    # Sliding window: keep first 1 + recent 3 completed turns + current turn input
    monkeypatch.setenv("TURBORUA_CONTEXT_KEEP_FIRST", "1")
    monkeypatch.setenv("TURBORUA_CONTEXT_KEEP_RECENT", "3")
    windowed = WindowHarness(monkeypatch, total_turns=8)
    output = windowed.run()

    assert len(windowed.server.calls) == 8

    # Turns 1..5 are bit-for-bit identical to the unwindowed baseline (no eviction yet)
    for idx in range(5):
        assert windowed.server.calls[idx]["prompt_ids"] == baseline.server.calls[idx]["prompt_ids"]
        assert windowed.server.calls[idx]["images"] == baseline.server.calls[idx]["images"]

    # Turn 6: keeps System + T1 + T3 + T4 + T5 + user_6 (evicts T2)
    t6 = windowed.server.calls[5]
    assert t6["prompt_text"].startswith(f"<|im_start|>system\nSYS:{INSTRUCTION}<|im_end|>\n")
    for kept in (1, 3, 4, 5):
        assert f"OBS_T{kept}" in t6["prompt_text"]
        assert f"COT_T{kept}\n</think>\n\n```json\n{{\"turn\": {kept}}}\n```<|im_end|>\n" in t6["prompt_text"]
    assert "OBS_T2" not in t6["prompt_text"]
    assert "COT_T2" not in t6["prompt_text"]
    assert "OBS_T6" in t6["prompt_text"]
    assert "<tool_call>" not in t6["prompt_text"]
    assert t6["images"] == [
        "img_t1_cam0",
        "img_t1_cam1",
        "img_t3_cam0",
        "img_t3_cam1",
        "img_t4_cam0",
        "img_t4_cam1",
        "img_t5_cam0",
        "img_t5_cam1",
        "img_t6_cam0",
        "img_t6_cam1",
    ]
    assert t6["prompt_text"].count("<IMG:") == len(t6["images"])

    # Turn 7: keeps System + T1 + T4 + T5 + T6 + user_7 (evicts T2, T3)
    t7 = windowed.server.calls[6]
    assert t7["images"] == [
        "img_t1_cam0",
        "img_t1_cam1",
        "img_t4_cam0",
        "img_t4_cam1",
        "img_t5_cam0",
        "img_t5_cam1",
        "img_t6_cam0",
        "img_t6_cam1",
        "img_t7_cam0",
        "img_t7_cam1",
    ]
    assert "OBS_T2" not in t7["prompt_text"] and "OBS_T3" not in t7["prompt_text"]
    assert t7["prompt_text"].count("<IMG:") == len(t7["images"])

    # Turn 8: keeps System + T1 + T5 + T6 + T7 + user_8 (evicts T2, T3, T4)
    t8 = windowed.server.calls[7]
    assert t8["images"] == [
        "img_t1_cam0",
        "img_t1_cam1",
        "img_t5_cam0",
        "img_t5_cam1",
        "img_t6_cam0",
        "img_t6_cam1",
        "img_t7_cam0",
        "img_t7_cam1",
        "img_t8_cam0",
        "img_t8_cam1",
    ]
    assert "OBS_T2" not in t8["prompt_text"] and "OBS_T3" not in t8["prompt_text"] and "OBS_T4" not in t8["prompt_text"]
    assert t8["prompt_text"].count("<IMG:") == len(t8["images"])

    # Prefix caching invariant: System + complete T1 prefix is byte-identical across turns 2..8
    t1_prefix_end = windowed.server.calls[1]["prompt_text"].index("<|im_start|>user\nOBS_T2")
    t1_prefix = windowed.server.calls[1]["prompt_text"][:t1_prefix_end]
    for call in windowed.server.calls[1:]:
        assert call["prompt_text"].startswith(t1_prefix)

    # Final AgentLoopOutput invariants for downstream postprocessing
    full_final_text = _decode(output.prompt_ids + output.response_ids)
    assert _decode(output.prompt_ids) == windowed.server.calls[0]["prompt_text"]
    assert len(output.response_ids) == len(output.response_mask) == len(output.response_logprobs)
    assert full_final_text.count("<IMG:") == len(output.multi_modal_data["images"])
    assert output.multi_modal_data["images"] == t8["images"]
    assert output.reward_score == 1.0

    # Cumulative generated tokens count all 8 turns, not just the 5 turns left in the final window
    expected_total_generated = sum(
        len(_encode(f"COT_T{k}\n</think>\n\n```json\n{{\"turn\": {k}}}\n```<|im_end|>")) for k in range(1, 9)
    )
    cw = output.extra_fields["context_window"]
    assert cw["keep_first"] == 1
    assert cw["keep_recent"] == 3
    assert cw["evicted_turns"] == 3
    assert cw["total_generated_tokens"] == expected_total_generated
    assert cw["final_window_images"] == 10
    assert cw["max_context_tokens"] < len(baseline.server.calls[-1]["prompt_ids"])


def test_sliding_window_allows_episodes_longer_than_cumulative_budget(monkeypatch):
    monkeypatch.setenv("TURBORUA_CONTEXT_KEEP_FIRST", "1")
    monkeypatch.setenv("TURBORUA_CONTEXT_KEEP_RECENT", "2")
    # Tight budget: enough for 1 + 2 + current turns (~700 chars), far smaller than 12 cumulative turns (~2100 chars)
    harness = WindowHarness(monkeypatch, total_turns=12, response_length=900, max_model_len=1400)
    output = harness.run()

    assert harness.loop.end_reason is EndReason.ENV
    assert output.reward_score == 1.0
    assert len(harness.server.calls) == 12
    assert output.extra_fields["context_window"]["evicted_turns"] == 8
    assert output.extra_fields["context_window"]["max_context_tokens"] <= 1400


def test_sliding_window_keep_first_zero_preserves_system_prompt(monkeypatch):
    monkeypatch.setenv("TURBORUA_CONTEXT_KEEP_FIRST", "0")
    monkeypatch.setenv("TURBORUA_CONTEXT_KEEP_RECENT", "2")
    harness = WindowHarness(monkeypatch, total_turns=5)
    output = harness.run()

    t5 = harness.server.calls[4]
    assert t5["prompt_text"].startswith(f"<|im_start|>system\nSYS:{INSTRUCTION}<|im_end|>\n")
    assert "OBS_T1" not in t5["prompt_text"] and "OBS_T2" not in t5["prompt_text"]
    assert "OBS_T3" in t5["prompt_text"] and "OBS_T4" in t5["prompt_text"] and "OBS_T5" in t5["prompt_text"]
    assert t5["images"] == [
        "img_t3_cam0",
        "img_t3_cam1",
        "img_t4_cam0",
        "img_t4_cam1",
        "img_t5_cam0",
        "img_t5_cam1",
    ]
    assert _decode(output.prompt_ids + output.response_ids).count("<IMG:") == len(output.multi_modal_data["images"])


def test_sliding_window_resets_cleanly_after_episode_lost_restart(monkeypatch):
    monkeypatch.setenv("TURBORUA_CONTEXT_KEEP_FIRST", "1")
    monkeypatch.setenv("TURBORUA_CONTEXT_KEEP_RECENT", "2")
    harness = WindowHarness(monkeypatch, total_turns=6, fail_once_at_turn=3)
    output = harness.run()

    assert harness.loop.end_reason is EndReason.ENV
    assert output.reward_score == 1.0
    # 3 turns before EpisodeLost + 6 turns in restarted episode = 9 server calls
    assert len(harness.server.calls) == 9
    assert output.extra_fields["context_window"]["evicted_turns"] == 2
    assert output.extra_fields["context_window"]["final_window_images"] == 8


def test_sliding_window_rejects_process_reward_mode(monkeypatch):
    monkeypatch.setenv("TURBORUA_CONTEXT_KEEP_FIRST", "1")
    monkeypatch.setenv("TURBORUA_CONTEXT_KEEP_RECENT", "3")
    monkeypatch.setenv("TURBORUA_PROCESS_REWARD", "1")
    harness = WindowHarness(monkeypatch, total_turns=2)

    with pytest.raises(ValueError, match="TURBORUA_PROCESS_REWARD"):
        harness.run()


def test_sliding_window_preview_is_pure_when_budget_is_exceeded():
    window = SlidingContextWindow(ContextWindowConfig(keep_first=1, keep_recent=3))
    sys_msg = {"role": "system", "content": "SYS"}
    u1 = {"role": "user", "content": [{"type": "text", "text": "U1"}, {"type": "image", "image": "i1"}]}
    window.start(sys_msg, u1, _encode("SYS|U1"), ["i1"])
    window.record_assistant_turn(_encode("A1"), [-0.5, -0.5])

    merge = FakeMergeResult(
        token_ids=_encode("SYS|U1A1\nU2"),
        appended_token_count=2,
        inserted_token_ids=_encode("\n"),
    )
    _, _, snapshot = window.preview_next_turn(
        assistant_message={"role": "assistant", "content": "A1"},
        next_user_message={"role": "user", "content": [{"type": "text", "text": "U2"}, {"type": "image", "image": "i2"}]},
        merge_result=merge,
        next_user_images=["i2"],
        track_logprobs=True,
    )
    assert snapshot.image_data == ["i1", "i2"]
    assert window.completed_turns == []
    assert window.current_images == ["i1"]


def test_libero_long_config_has_all_500_episodes():
    config_path = Path(__file__).resolve().parents[2] / "turborua/envs/libero/configs/libero_long.json"
    data = json.loads(config_path.read_text())
    assert data["env_class"] == "turborua.envs.libero.env.LiberoEnv"
    assert data["data_source"] == "suite"
    assert data["env"] == {"suite": ["libero_10"], "task_id": "0-9", "trial_id": "0-49"}


def _state(width: float, yaw: float = 0.0, x: float = 45.0) -> dict:
    return {
        "arm": {"x": x, "y": 0.0, "z": 20.0, "roll": 3.14, "pitch": 0.05, "yaw": yaw},
        "gripper": {"width": width},
    }


def test_milestone_thresholds_and_env_parsing():
    assert DEFAULT_MAX_MILESTONES == 3
    thresholds = MilestoneThresholds()
    assert thresholds == MilestoneThresholds(
        release_prev_min=0.55,
        release_prev_max=7.0,
        release_cur_min=7.0,
        yaw_delta_min=0.5,
    )

    # Effective releases: thin rim (> 0.55) and normal objects (< 7.0) opening to >= 7.0
    assert thresholds.matches(_state(0.56), _state(7.0))
    assert thresholds.matches(_state(0.8), _state(7.6))
    assert thresholds.matches(_state(4.2), _state(7.0))
    assert thresholds.matches(_state(6.9), _state(7.4))

    # Filtered out: empty close (<= 0.55), already open (>= 7.0), insufficient open (< 7.0)
    assert not thresholds.matches(_state(0.1), _state(7.9))
    assert not thresholds.matches(_state(0.5), _state(7.8))
    assert not thresholds.matches(_state(0.55), _state(7.8))
    assert not thresholds.matches(_state(7.0), _state(7.9))
    assert not thresholds.matches(_state(2.0), _state(6.9))

    # Yaw rotations with angle wrap-around at +/- pi
    assert thresholds.matches(_state(7.8, yaw=0.0), _state(7.8, yaw=0.51))
    assert thresholds.matches(_state(2.5, yaw=0.0), _state(2.6, yaw=-1.57))
    assert not thresholds.matches(_state(7.8, yaw=3.0), _state(7.8, yaw=-3.0))  # shortest delta ~0.283 rad
    assert thresholds.matches(_state(7.8, yaw=2.8), _state(7.8, yaw=-2.8))  # shortest delta ~0.683 rad

    # Dual-arm / generic schemas and defensive handling of None / non-numeric entries
    dual_prev = {"left_arm": {"yaw": 0.0}, "right_gripper": {"width": 1.2}}
    dual_next = {"left_arm": {"yaw": 0.1}, "right_gripper": {"width": 7.1}}
    assert thresholds.matches(dual_prev, dual_next)
    assert not thresholds.matches(None, _state(7.8))
    assert not thresholds.matches({"gripper": {"width": True}}, {"gripper": {"width": 7.8}})

    # Environment parsing for compact + milestones + custom thresholds
    cfg = ContextWindowConfig.from_env(
        {
            "TURBORUA_CONTEXT_KEEP_FIRST": "1",
            "TURBORUA_CONTEXT_KEEP_RECENT": "3",
            "TURBORUA_CONTEXT_COMPACT_EVICTED": "1",
            "TURBORUA_CONTEXT_MAX_MILESTONES": "3",
        }
    )
    assert cfg == ContextWindowConfig(
        keep_first=1,
        keep_recent=3,
        compact_evicted=True,
        max_milestones=3,
    )

    custom = ContextWindowConfig.from_env(
        {
            "TURBORUA_CONTEXT_KEEP_FIRST": "1",
            "TURBORUA_CONTEXT_KEEP_RECENT": "3",
            "TURBORUA_CONTEXT_MAX_MILESTONES": "2",
            "TURBORUA_CONTEXT_MILESTONE_RELEASE_PREV_MIN": "1.0",
            "TURBORUA_CONTEXT_MILESTONE_RELEASE_CUR_MIN": "7.5",
            "TURBORUA_CONTEXT_MILESTONE_YAW_DELTA": "0.6",
        }
    )
    assert custom is not None
    assert custom.milestone_thresholds == MilestoneThresholds(
        release_prev_min=1.0,
        release_prev_max=7.0,
        release_cur_min=7.5,
        yaw_delta_min=0.6,
    )

    # Misconfigured flags without window sizes fail loudly
    with pytest.raises(ValueError, match="TURBORUA_CONTEXT_KEEP_FIRST"):
        ContextWindowConfig.from_env({"TURBORUA_CONTEXT_COMPACT_EVICTED": "1"})
    with pytest.raises(ValueError, match="TURBORUA_CONTEXT_KEEP_FIRST"):
        ContextWindowConfig.from_env({"TURBORUA_CONTEXT_MAX_MILESTONES": "3"})
    with pytest.raises(ValueError):
        ContextWindowConfig.from_env(
            {"TURBORUA_CONTEXT_KEEP_FIRST": "1", "TURBORUA_CONTEXT_COMPACT_EVICTED": "maybe"}
        )
    with pytest.raises(ValueError):
        ContextWindowConfig.from_env(
            {"TURBORUA_CONTEXT_KEEP_FIRST": "1", "TURBORUA_CONTEXT_MAX_MILESTONES": "-1"}
        )

    # select_with_milestones caps extra pinned turns at max_milestones=3 (latest 3)
    full, active = cfg.select_with_milestones(16, pinned_indices=[0, 3, 5, 7, 10, 14])
    # base={0, 13, 14, 15}; extra pinned outside base=[3, 5, 7, 10] -> latest 3=[5, 7, 10]
    assert active == [5, 7, 10]
    assert full == [0, 5, 7, 10, 13, 14, 15]


def test_compact_message_helpers():
    user_msg = {
        "role": "user",
        "content": [
            {"type": "text", "text": "OBS_T2"},
            {"type": "text", "text": "[cam0]"},
            {"type": "image", "image": "img0"},
        ],
    }
    assert compact_user_message(user_msg, _state(4.2, x=50.0)) == {
        "role": "user",
        "content": [{"type": "text", "text": json.dumps(_state(4.2, x=50.0))}],
    }
    assert compact_user_message(user_msg, None) == {
        "role": "user",
        "content": [{"type": "text", "text": "OBS_T2"}],
    }
    assert compact_assistant_message({"role": "assistant", "content": "ignored"}, {"turn": 2}) == {
        "role": "assistant",
        "content": '```json\n{"turn": 2}\n```',
    }
    assert compact_assistant_message(
        {"role": "assistant", "content": "COT_T2\n</think>\n\n```json\n{\"turn\": 2}\n```"}, None
    ) == {"role": "assistant", "content": '```json\n{"turn": 2}\n```'}


def test_option_a_compacts_evicted_turns_to_state_and_action_with_monotonic_prefix(monkeypatch):
    states = [_state(7.8, x=40.0 + k) for k in range(8)]
    monkeypatch.setenv("TURBORUA_CONTEXT_KEEP_FIRST", "1")
    monkeypatch.setenv("TURBORUA_CONTEXT_KEEP_RECENT", "3")
    monkeypatch.setenv("TURBORUA_CONTEXT_COMPACT_EVICTED", "1")
    monkeypatch.setenv("TURBORUA_CONTEXT_MAX_MILESTONES", "0")

    harness = WindowHarness(monkeypatch, total_turns=8, states=states)
    output = harness.run()

    assert len(harness.server.calls) == 8

    # Turn 6: T1 full, T2 compacted (state + JSON action only, no images or CoT), T3..T5 full, user_6 full
    t6 = harness.server.calls[5]
    assert f"<|im_start|>user\n{json.dumps(states[1])}<|im_end|>\n" in t6["prompt_text"]
    assert '<|im_start|>assistant\n<think>\n\n</think>\n\n```json\n{"turn": 2}\n```<|im_end|>\n' in t6["prompt_text"]
    assert "OBS_T2" not in t6["prompt_text"]
    assert "COT_T2" not in t6["prompt_text"]
    assert "img_t2_cam0" not in t6["images"]
    assert t6["images"] == [
        "img_t1_cam0",
        "img_t1_cam1",
        "img_t3_cam0",
        "img_t3_cam1",
        "img_t4_cam0",
        "img_t4_cam1",
        "img_t5_cam0",
        "img_t5_cam1",
        "img_t6_cam0",
        "img_t6_cam1",
    ]
    assert t6["prompt_text"].count("<IMG:") == len(t6["images"]) == 10

    # Turn 8: T2, T3, T4 compacted in chronological order; T1 and T5..T7 full; user_8 full
    t7 = harness.server.calls[6]
    t8 = harness.server.calls[7]
    for compacted_turn in (2, 3, 4):
        assert f"<|im_start|>user\n{json.dumps(states[compacted_turn - 1])}<|im_end|>\n" in t8["prompt_text"]
        assert (
            f'<|im_start|>assistant\n<think>\n\n</think>\n\n```json\n{{"turn": {compacted_turn}}}\n```<|im_end|>\n'
            in t8["prompt_text"]
        )
        assert f"COT_T{compacted_turn}" not in t8["prompt_text"]
        assert f"OBS_T{compacted_turn}" not in t8["prompt_text"]
    for full_turn in (1, 5, 6, 7):
        assert f"COT_T{full_turn}\n</think>\n\n```json\n{{\"turn\": {full_turn}}}\n```<|im_end|>\n" in t8["prompt_text"]

    # Prefix caching invariant: System + T1 + compact(T2) stays byte-identical across T6, T7, T8
    t2_end = t6["prompt_text"].index("<|im_start|>user\n" + json.dumps(states[2]))
    prefix_through_t2 = t6["prompt_text"][:t2_end]
    assert t7["prompt_text"].startswith(prefix_through_t2)
    assert t8["prompt_text"].startswith(prefix_through_t2)

    # Final AgentLoopOutput invariants
    full_final = _decode(output.prompt_ids + output.response_ids)
    assert full_final.count("<IMG:") == len(output.multi_modal_data["images"]) == 10
    assert len(output.response_ids) == len(output.response_mask) == len(output.response_logprobs)
    assert "<tool_call>" not in full_final
    cw = output.extra_fields["context_window"]
    assert cw["compact_evicted"] is True
    assert cw["max_milestones"] == 0
    assert cw["evicted_turns"] == 3
    assert cw["compacted_turns"] == 3
    assert cw["active_milestones"] == 0
    assert cw["total_milestones"] == 0


def test_option_a_with_milestone_pinning_caps_at_three_and_filters_empty_close(monkeypatch):
    # 16 turns (states[0] is T1 input ... states[15] is T16 input):
    # - T2 -> T3: empty close release 0.3 -> 7.8 (MUST be filtered out, T3 NOT pinned)
    # - T3 -> T4: yaw rotation 0.0 -> 1.57 (Milestone #1 -> T4 pinned)
    # - T5 -> T6: thin-rim release 0.7 -> 7.2 (Milestone #2 -> T6 pinned)
    # - T7 -> T8: box release 4.2 -> 7.0 (Milestone #3 -> T8 pinned)
    # - T10 -> T11: second release 2.5 -> 7.6 (Milestone #4 -> T11 pinned; evicts T4 once T11 leaves recent-3 at T15)
    states = [
        _state(7.8, yaw=0.0, x=41.0),  # T1 input
        _state(0.3, yaw=0.0, x=42.0),  # T2 input (empty close)
        _state(7.8, yaw=0.0, x=43.0),  # T3 input (opened from empty close -> NOT milestone)
        _state(2.5, yaw=1.57, x=44.0),  # T4 input (yaw delta 1.57 -> Milestone #1)
        _state(0.7, yaw=1.57, x=45.0),  # T5 input (thin-rim grasp)
        _state(7.2, yaw=1.57, x=46.0),  # T6 input (thin-rim release -> Milestone #2)
        _state(4.2, yaw=1.57, x=47.0),  # T7 input (box grasp)
        _state(7.0, yaw=1.57, x=48.0),  # T8 input (exact >= 7.0 release -> Milestone #3)
        _state(7.8, yaw=1.57, x=49.0),  # T9 input
        _state(2.5, yaw=1.57, x=50.0),  # T10 input (grasp)
        _state(7.6, yaw=1.57, x=51.0),  # T11 input (release -> Milestone #4)
        _state(7.8, yaw=1.57, x=52.0),  # T12 input
        _state(7.8, yaw=1.57, x=53.0),  # T13 input
        _state(7.8, yaw=1.57, x=54.0),  # T14 input
        _state(7.8, yaw=1.57, x=55.0),  # T15 input
        _state(7.8, yaw=1.57, x=56.0),  # T16 input
    ]
    monkeypatch.setenv("TURBORUA_CONTEXT_KEEP_FIRST", "1")
    monkeypatch.setenv("TURBORUA_CONTEXT_KEEP_RECENT", "3")
    monkeypatch.setenv("TURBORUA_CONTEXT_COMPACT_EVICTED", "1")
    monkeypatch.setenv("TURBORUA_CONTEXT_MAX_MILESTONES", "3")

    harness = WindowHarness(monkeypatch, total_turns=16, states=states)
    output = harness.run()
    assert len(harness.server.calls) == 16

    # At T7 (completed=T1..T6, recent=T4,T5,T6): T3 (empty close) was NOT pinned -> compacted!
    t7 = harness.server.calls[6]
    assert "COT_T3" not in t7["prompt_text"]
    assert "img_t3_cam0" not in t7["images"]
    assert f"<|im_start|>user\n{json.dumps(states[2])}<|im_end|>\n" in t7["prompt_text"]

    # At T13 (completed=T1..T12, recent=T10,T11,T12): T11 is still in recent, so T4, T6, T8 are all 3 active milestones
    t13 = harness.server.calls[12]
    assert t13["images"] == [
        f"img_t{t}_cam{c}" for t in (1, 4, 6, 8, 10, 11, 12, 13) for c in (0, 1)
    ]
    for pinned_turn in (4, 6, 8):
        assert f"COT_T{pinned_turn}\n</think>" in t13["prompt_text"]
    for compact_turn in (2, 3, 5, 7, 9):
        assert f"COT_T{compact_turn}" not in t13["prompt_text"]
        assert f'<|im_start|>assistant\n<think>\n\n</think>\n\n```json\n{{"turn": {compact_turn}}}\n```<|im_end|>\n' in t13["prompt_text"]

    # At T15 (completed=T1..T14, recent=T12,T13,T14): T11 leaves recent -> 4 milestones outside 1+3 -> cap=3 keeps T6, T8, T11
    t15 = harness.server.calls[14]
    assert t15["images"] == [
        f"img_t{t}_cam{c}" for t in (1, 6, 8, 11, 12, 13, 14, 15) for c in (0, 1)
    ]
    # T4 was evicted past the 3-milestone cap, so it falls back to Option A compact text (no images/CoT, keeps state+action)
    assert "COT_T4" not in t15["prompt_text"]
    assert "img_t4_cam0" not in t15["images"]
    assert f"<|im_start|>user\n{json.dumps(states[3])}<|im_end|>\n" in t15["prompt_text"]
    assert '<|im_start|>assistant\n<think>\n\n</think>\n\n```json\n{"turn": 4}\n```<|im_end|>\n' in t15["prompt_text"]
    for pinned_turn in (6, 8, 11):
        assert f"COT_T{pinned_turn}\n</think>" in t15["prompt_text"]

    # At T16 (final turn): still capped at 16 images (1 + 3 milestones + 3 recent + current)
    t16 = harness.server.calls[15]
    assert t16["images"] == [
        f"img_t{t}_cam{c}" for t in (1, 6, 8, 11, 13, 14, 15, 16) for c in (0, 1)
    ]
    assert t16["prompt_text"].count("<IMG:") == len(t16["images"]) == 16

    full_final = _decode(output.prompt_ids + output.response_ids)
    assert full_final.count("<IMG:") == len(output.multi_modal_data["images"]) == 16
    assert len(output.response_ids) == len(output.response_mask) == len(output.response_logprobs)
    cw = output.extra_fields["context_window"]
    assert cw["compact_evicted"] is True
    assert cw["max_milestones"] == 3
    assert cw["active_milestones"] == 3
    assert cw["max_active_milestones"] == 3
    assert cw["total_milestones"] == 4
    assert cw["evicted_turns"] == 8  # T2, T3, T4, T5, T7, T9, T10, T12
    assert cw["compacted_turns"] == 8
    assert cw["final_window_images"] == 16


def test_option_a_keep_first_zero_compacts_turn_one_and_preserves_system_prompt(monkeypatch):
    states = [_state(7.8, x=40.0 + k) for k in range(5)]
    monkeypatch.setenv("TURBORUA_CONTEXT_KEEP_FIRST", "0")
    monkeypatch.setenv("TURBORUA_CONTEXT_KEEP_RECENT", "2")
    monkeypatch.setenv("TURBORUA_CONTEXT_COMPACT_EVICTED", "1")
    monkeypatch.setenv("TURBORUA_CONTEXT_MAX_MILESTONES", "0")

    harness = WindowHarness(monkeypatch, total_turns=5, states=states)
    output = harness.run()

    t5 = harness.server.calls[4]
    assert t5["prompt_text"].startswith(f"<|im_start|>system\nSYS:{INSTRUCTION}<|im_end|>\n")
    assert t5["prompt_text"].count("<|im_start|>system\n") == 1
    assert f"<|im_start|>user\n{json.dumps(states[0])}<|im_end|>\n" in t5["prompt_text"]
    assert "COT_T1" not in t5["prompt_text"] and "COT_T2" not in t5["prompt_text"]
    assert "COT_T3\n</think>" in t5["prompt_text"] and "COT_T4\n</think>" in t5["prompt_text"]
    assert t5["images"] == [f"img_t{t}_cam{c}" for t in (3, 4, 5) for c in (0, 1)]
    full_final = _decode(output.prompt_ids + output.response_ids)
    assert full_final.count("<IMG:") == len(output.multi_modal_data["images"]) == 6
    assert len(output.response_ids) == len(output.response_mask) == len(output.response_logprobs)


def test_typed_milestone_classification_and_v2_env_parsing():
    t = MilestoneThresholds()
    assert t.grasp_prev_min == 6.5
    assert t.grasp_cur_min == 0.65
    assert t.grasp_cur_max == 6.8
    assert t.empty_close_max == 0.55
    assert t.slip_cur_max == 0.45

    close_act = {"gripper": {"width": -7.8}}
    hold_act = {"gripper": {"width": 0.0}}
    open_act = {"gripper": {"width": 7.8}}

    # Grasp: open (>=6.5) -> holding (0.65 < w < 6.8)
    assert t.classify(_state(7.8), _state(1.8), close_act) == "grasp"
    assert t.classify(_state(6.5), _state(0.7), close_act) == "grasp"
    assert t.classify(_state(7.8), _state(0.65), close_act) is None  # boundary not > 0.65 and not <= 0.55

    # Empty close: open (>=6.5) -> pinched shut (<=0.55) with closing or unspecified action
    assert t.classify(_state(7.8), _state(0.4), close_act) == "empty_close"
    assert t.classify(_state(7.8), _state(0.55), None) == "empty_close"
    assert t.classify(_state(7.8), _state(0.4), open_act) is None  # did not command close

    # Mid-air slip: holding (0.65 < pw < 6.8) -> collapsed shut (<=0.45) without open command
    assert t.classify(_state(2.5), _state(0.35), hold_act) == "slip"
    assert t.classify(_state(2.5), _state(0.45), close_act) == "slip"
    assert t.classify(_state(2.5), _state(0.35), open_act) is None  # explicit open command is not slip

    # Release and yaw
    assert t.classify(_state(2.5), _state(7.5), open_act) == "release"
    assert t.classify(_state(0.6), _state(7.2), open_act) == "release"
    assert t.classify(_state(0.4), _state(7.8), open_act) is None  # reopen after empty close is not release
    assert t.classify(_state(7.8, yaw=0.0), _state(7.8, yaw=0.6), hold_act) == "yaw"

    # Priority: release > grasp > slip > empty_close > yaw
    assert t.classify(_state(2.0, yaw=0.0), _state(7.5, yaw=1.5), open_act) == "release"
    assert t.classify(_state(7.8, yaw=0.0), _state(2.0, yaw=1.5), close_act) == "grasp"
    assert t.classify(_state(2.0, yaw=0.0), _state(0.3, yaw=1.5), hold_act) == "slip"
    assert t.classify(_state(7.8, yaw=0.0), _state(0.4, yaw=1.5), close_act) == "empty_close"

    # Env parsing for V2 options
    v2 = ContextWindowConfig.from_env(
        {
            "TURBORUA_CONTEXT_KEEP_FIRST": "1",
            "TURBORUA_CONTEXT_KEEP_RECENT": "3",
            "TURBORUA_CONTEXT_COMPACT_EVICTED": "1",
            "TURBORUA_CONTEXT_COMPACT_KEEP_IMAGES": "1",
            "TURBORUA_CONTEXT_TRIGGER_TOKENS": "24000",
            "TURBORUA_CONTEXT_TRIGGER_TURNS": "10",
            "TURBORUA_CONTEXT_MAX_MILESTONES": "5",
            "TURBORUA_CONTEXT_TYPED_MILESTONES": "1",
            "TURBORUA_CONTEXT_MILESTONE_GRASP_CUR_MIN": "0.7",
            "TURBORUA_CONTEXT_MILESTONE_SLIP_CUR_MAX": "0.4",
        }
    )
    assert v2 == ContextWindowConfig(
        keep_first=1,
        keep_recent=3,
        compact_evicted=True,
        compact_keep_images=True,
        trigger_tokens=24000,
        trigger_turns=10,
        max_milestones=5,
        typed_milestones=True,
        milestone_thresholds=MilestoneThresholds(grasp_cur_min=0.7, slip_cur_max=0.4),
    )

    # Misconfiguration validation
    with pytest.raises(ValueError, match="compact_keep_images"):
        ContextWindowConfig.from_env(
            {"TURBORUA_CONTEXT_KEEP_FIRST": "1", "TURBORUA_CONTEXT_COMPACT_KEEP_IMAGES": "1"}
        )
    with pytest.raises(ValueError, match="typed_milestones"):
        ContextWindowConfig.from_env(
            {"TURBORUA_CONTEXT_KEEP_FIRST": "1", "TURBORUA_CONTEXT_TYPED_MILESTONES": "1"}
        )
    with pytest.raises(ValueError, match="TURBORUA_CONTEXT_KEEP_FIRST"):
        ContextWindowConfig.from_env({"TURBORUA_CONTEXT_TRIGGER_TOKENS": "24000"})
    with pytest.raises(ValueError, match="TURBORUA_CONTEXT_KEEP_FIRST"):
        ContextWindowConfig.from_env({"TURBORUA_CONTEXT_TYPED_MILESTONES": "1"})


def test_think_only_compaction_keeps_original_user_images_and_strips_cot(monkeypatch):
    states = [_state(7.8, x=40.0 + k) for k in range(8)]
    monkeypatch.setenv("TURBORUA_CONTEXT_KEEP_FIRST", "1")
    monkeypatch.setenv("TURBORUA_CONTEXT_KEEP_RECENT", "3")
    monkeypatch.setenv("TURBORUA_CONTEXT_COMPACT_EVICTED", "1")
    monkeypatch.setenv("TURBORUA_CONTEXT_COMPACT_KEEP_IMAGES", "1")
    monkeypatch.setenv("TURBORUA_CONTEXT_MAX_MILESTONES", "0")

    harness = WindowHarness(monkeypatch, total_turns=8, states=states)
    output = harness.run()
    assert len(harness.server.calls) == 8

    # Turn 6: T2 is think-only compacted -> keeps original OBS_T2 + both images, drops only COT_T2
    t6 = harness.server.calls[5]
    assert "OBS_T2" in t6["prompt_text"]
    assert "<IMG:img_t2_cam0>" in t6["prompt_text"]
    assert "<IMG:img_t2_cam1>" in t6["prompt_text"]
    assert "COT_T2" not in t6["prompt_text"]
    assert '<|im_start|>assistant\n<think>\n\n</think>\n\n```json\n{"turn": 2}\n```<|im_end|>\n' in t6["prompt_text"]
    assert t6["images"] == [f"img_t{t}_cam{c}" for t in range(1, 7) for c in (0, 1)]
    assert t6["prompt_text"].count("<IMG:") == len(t6["images"]) == 12

    # Turn 8: T2, T3, T4 think-only compacted (all 16 images preserved across T1..T8!)
    t7 = harness.server.calls[6]
    t8 = harness.server.calls[7]
    for compacted_turn in (2, 3, 4):
        assert f"OBS_T{compacted_turn}" in t8["prompt_text"]
        assert f"<IMG:img_t{compacted_turn}_cam0>" in t8["prompt_text"]
        assert f"COT_T{compacted_turn}" not in t8["prompt_text"]
        assert (
            f'<|im_start|>assistant\n<think>\n\n</think>\n\n```json\n{{"turn": {compacted_turn}}}\n```<|im_end|>\n'
            in t8["prompt_text"]
        )
    for full_turn in (1, 5, 6, 7):
        assert f"COT_T{full_turn}\n</think>" in t8["prompt_text"]
    assert t8["images"] == [f"img_t{t}_cam{c}" for t in range(1, 9) for c in (0, 1)]
    assert t8["prompt_text"].count("<IMG:") == len(t8["images"]) == 16

    # Prefix caching invariant: System + T1 + think_only_compact(T2) stays byte-identical across T6, T7, T8
    t3_marker = f"<|im_start|>user\n{json.dumps(states[2])}\n\nOBS_T3"
    prefix_through_t2 = t6["prompt_text"][: t6["prompt_text"].index(t3_marker)]
    assert t7["prompt_text"].startswith(prefix_through_t2)
    assert t8["prompt_text"].startswith(prefix_through_t2)

    # Final output invariants
    full_final = _decode(output.prompt_ids + output.response_ids)
    assert full_final.count("<IMG:") == len(output.multi_modal_data["images"]) == 16
    assert len(output.response_ids) == len(output.response_mask) == len(output.response_logprobs)
    cw = output.extra_fields["context_window"]
    assert cw["compact_keep_images"] is True
    assert cw["compacted_turns"] == 3
    assert cw["compression_triggered"] is True
    assert cw["trigger_turn"] == 6
    assert cw["final_window_images"] == 16

    # Also verify keep_first=0 with think-only compaction preserves system prompt AND Turn 1 images
    monkeypatch.setenv("TURBORUA_CONTEXT_KEEP_FIRST", "0")
    monkeypatch.setenv("TURBORUA_CONTEXT_KEEP_RECENT", "2")
    h0 = WindowHarness(monkeypatch, total_turns=5, states=states[:5])
    out0 = h0.run()
    t5 = h0.server.calls[4]
    assert t5["prompt_text"].startswith(f"<|im_start|>system\nSYS:{INSTRUCTION}<|im_end|>\n")
    assert "OBS_T1" in t5["prompt_text"] and "COT_T1" not in t5["prompt_text"]
    assert t5["images"] == [f"img_t{t}_cam{c}" for t in range(1, 6) for c in (0, 1)]
    assert _decode(out0.prompt_ids + out0.response_ids).count("<IMG:") == len(out0.multi_modal_data["images"]) == 10


def test_lazy_trigger_keeps_full_context_until_threshold_then_activates(monkeypatch):
    states = [_state(7.8, x=40.0 + k) for k in range(10)]
    # Reference unwindowed baseline
    for var in (
        "TURBORUA_CONTEXT_KEEP_FIRST",
        "TURBORUA_CONTEXT_KEEP_RECENT",
        "TURBORUA_CONTEXT_COMPACT_EVICTED",
        "TURBORUA_CONTEXT_COMPACT_KEEP_IMAGES",
        "TURBORUA_CONTEXT_TRIGGER_TOKENS",
        "TURBORUA_CONTEXT_TRIGGER_TURNS",
        "TURBORUA_CONTEXT_MAX_MILESTONES",
        "TURBORUA_CONTEXT_TYPED_MILESTONES",
    ):
        monkeypatch.delenv(var, raising=False)
    baseline = WindowHarness(monkeypatch, total_turns=10, states=states)
    baseline.run()

    # Set trigger_tokens strictly between baseline T7 prompt length and T8 prompt length
    t7_len = len(baseline.server.calls[6]["prompt_ids"])
    t8_len = len(baseline.server.calls[7]["prompt_ids"])
    threshold = (t7_len + t8_len) // 2
    assert t7_len < threshold <= t8_len

    monkeypatch.setenv("TURBORUA_CONTEXT_KEEP_FIRST", "1")
    monkeypatch.setenv("TURBORUA_CONTEXT_KEEP_RECENT", "3")
    monkeypatch.setenv("TURBORUA_CONTEXT_COMPACT_EVICTED", "1")
    monkeypatch.setenv("TURBORUA_CONTEXT_COMPACT_KEEP_IMAGES", "1")
    monkeypatch.setenv("TURBORUA_CONTEXT_TRIGGER_TOKENS", str(threshold))

    lazy = WindowHarness(monkeypatch, total_turns=10, states=states)
    out = lazy.run()

    # Turns 1..7 must be bit-for-bit identical to the unwindowed baseline!
    for idx in range(7):
        assert lazy.server.calls[idx]["prompt_ids"] == baseline.server.calls[idx]["prompt_ids"]
        assert lazy.server.calls[idx]["images"] == baseline.server.calls[idx]["images"]

    # Turn 8 crosses threshold -> T2, T3, T4 immediately compact (keep images, drop CoT), T1 + T5..T7 full
    t8 = lazy.server.calls[7]
    for compacted in (2, 3, 4):
        assert f"COT_T{compacted}" not in t8["prompt_text"]
        assert f"OBS_T{compacted}" in t8["prompt_text"]
    for full in (1, 5, 6, 7):
        assert f"COT_T{full}\n</think>" in t8["prompt_text"]
    assert len(t8["prompt_ids"]) < len(baseline.server.calls[7]["prompt_ids"])

    cw = out.extra_fields["context_window"]
    assert cw["trigger_tokens"] == threshold
    assert cw["compression_triggered"] is True
    assert cw["trigger_turn"] == 8
    assert cw["compacted_turns"] == 5  # T2..T6 compacted at T10

    # Short episode staying below threshold never triggers compression at all
    short_lazy = WindowHarness(monkeypatch, total_turns=7, states=states[:7])
    short_out = short_lazy.run()
    assert short_out.extra_fields["context_window"]["compression_triggered"] is False
    assert short_out.extra_fields["context_window"]["trigger_turn"] is None
    assert short_out.extra_fields["context_window"]["compacted_turns"] == 0

    # Turn-based lazy trigger works independently
    monkeypatch.setenv("TURBORUA_CONTEXT_TRIGGER_TOKENS", "0")
    monkeypatch.setenv("TURBORUA_CONTEXT_TRIGGER_TURNS", "7")  # activates once 7 turns completed (entering T8)
    turn_lazy = WindowHarness(monkeypatch, total_turns=9, states=states[:9])
    turn_out = turn_lazy.run()
    for idx in range(7):
        assert turn_lazy.server.calls[idx]["prompt_ids"] == baseline.server.calls[idx]["prompt_ids"]
    assert turn_out.extra_fields["context_window"]["compression_triggered"] is True
    assert turn_out.extra_fields["context_window"]["trigger_turn"] == 8


def test_typed_milestone_slots_lifecycle_with_five_slots(monkeypatch):
    # Direct unit test of lifecycle state machine with max_milestones=5
    cfg = ContextWindowConfig(
        keep_first=1,
        keep_recent=3,
        compact_evicted=True,
        compact_keep_images=True,
        max_milestones=5,
        typed_milestones=True,
    )
    # 15 completed turns (0..14), base = {0, 12, 13, 14}:
    # idx 2: empty_close -> active_failure=2
    # idx 3: grasp       -> active_grasp=3
    # idx 4: slip        -> active_grasp=None, active_failure=4 (overwrites 2)
    # idx 5: grasp       -> active_grasp=5
    # idx 6: release     -> stage=[6], clears active_grasp & active_failure
    # idx 7: yaw         -> stage=[6, 7]
    # idx 8: release     -> stage=[6, 7, 8]
    # idx 9: empty_close -> active_failure=9
    # idx 10: grasp      -> active_grasp=10
    # idx 11: yaw        -> stage=[6, 7, 8, 11] (yaw does NOT clear active_grasp or active_failure!)
    kinds = [
        None,           # 0 (first)
        None,           # 1
        "empty_close",  # 2 (superseded)
        "grasp",        # 3 (cleared by slip)
        "slip",         # 4 (cleared by release 6)
        "grasp",        # 5 (cleared by release 6)
        "release",      # 6 (stage #1 - evicted once 3 stage slots fill with 7, 8, 11)
        "yaw",          # 7 (stage #2)
        "release",      # 8 (stage #3)
        "empty_close",  # 9 (active failure)
        "grasp",        # 10 (active grasp)
        "yaw",          # 11 (stage #4)
        None,           # 12 (recent)
        None,           # 13 (recent)
        None,           # 14 (recent)
    ]
    full, active = cfg.select_typed_milestones(15, kinds)
    # 1 grasp (10) + 1 failure (9) + 3 latest stage (7, 8, 11) = 5 active slots!
    assert active == [7, 8, 9, 10, 11]
    assert full == [0, 7, 8, 9, 10, 11, 12, 13, 14]

    # Once a later release arrives (idx 12), active grasp & failure clear -> all 5 slots go to stage milestones!
    kinds_after_release = list(kinds)
    kinds_after_release[12] = "release"
    # At 17 completed turns, base = {0, 14, 15, 16}; stage=[6, 7, 8, 11, 12], grasp=None, failure=None
    full2, active2 = cfg.select_typed_milestones(17, kinds_after_release + [None, None])
    assert active2 == [6, 7, 8, 11, 12]
    assert full2 == [0, 6, 7, 8, 11, 12, 14, 15, 16]

    # End-to-end WindowHarness test combining think-only + typed M5 + grasp/failure/release lifecycle
    states = [
        _state(7.8, yaw=0.0, x=41.0),   # T1 (first)
        _state(0.4, yaw=0.0, x=42.0),   # T2: empty_close (7.8 -> 0.4) -> Slot B
        _state(7.8, yaw=0.0, x=43.0),   # T3: reopen after empty_close (NOT release)
        _state(2.2, yaw=0.0, x=44.0),   # T4: grasp (7.8 -> 2.2) -> Slot A
        _state(0.3, yaw=0.0, x=45.0),   # T5: slip (2.2 -> 0.3) -> clears Slot A, updates Slot B=T5
        _state(7.8, yaw=0.0, x=46.0),   # T6: reopen after slip
        _state(2.5, yaw=0.0, x=47.0),   # T7: grasp (7.8 -> 2.5) -> Slot A=T7
        _state(2.5, yaw=0.0, x=48.0),   # T8: carrying
        _state(2.5, yaw=0.0, x=49.0),   # T9: carrying
        _state(2.5, yaw=0.0, x=50.0),   # T10: carrying
        _state(2.5, yaw=0.0, x=51.0),   # T11: carrying -> T5 (failure) & T7 (grasp) both outside recent (T8..T10)
        _state(7.6, yaw=0.0, x=52.0),   # T12: release (2.5 -> 7.6) -> Slot C=T12, clears Slot A & Slot B!
        _state(7.8, yaw=0.0, x=53.0),   # T13
        _state(7.8, yaw=0.0, x=54.0),   # T14
        _state(7.8, yaw=0.0, x=55.0),   # T15
        _state(7.8, yaw=0.0, x=56.0),   # T16 -> recent=(T13..T15), T12 pinned in Slot C, T5/T7 released to compact!
    ]
    monkeypatch.setenv("TURBORUA_CONTEXT_KEEP_FIRST", "1")
    monkeypatch.setenv("TURBORUA_CONTEXT_KEEP_RECENT", "3")
    monkeypatch.setenv("TURBORUA_CONTEXT_COMPACT_EVICTED", "1")
    monkeypatch.setenv("TURBORUA_CONTEXT_COMPACT_KEEP_IMAGES", "1")
    monkeypatch.setenv("TURBORUA_CONTEXT_TRIGGER_TOKENS", "0")
    monkeypatch.setenv("TURBORUA_CONTEXT_TRIGGER_TURNS", "0")
    monkeypatch.setenv("TURBORUA_CONTEXT_MAX_MILESTONES", "5")
    monkeypatch.setenv("TURBORUA_CONTEXT_TYPED_MILESTONES", "1")

    harness = WindowHarness(monkeypatch, total_turns=16, states=states)
    output = harness.run()
    assert len(harness.server.calls) == 16

    # At T11 (completed=T1..T10, recent=T8,T9,T10):
    # - T5 (latest slip failure) and T7 (active grasp) MUST BOTH have full CoT!
    # - T2 (superseded empty_close) and T4 (cleared grasp) MUST be think-only compacted (keep images, drop CoT)!
    t11 = harness.server.calls[10]
    assert "COT_T5\n</think>" in t11["prompt_text"]
    assert "COT_T7\n</think>" in t11["prompt_text"]
    assert "COT_T2" not in t11["prompt_text"] and "OBS_T2" in t11["prompt_text"]
    assert "COT_T4" not in t11["prompt_text"] and "OBS_T4" in t11["prompt_text"]
    assert len(t11["images"]) == 22  # all 11 turns keep both images!

    # At T16 (completed=T1..T15, recent=T13,T14,T15):
    # - T12 (release) cleared active grasp (T7) and failure (T5), so T12 stays full and T5/T7 drop CoT!
    t16 = harness.server.calls[15]
    assert "COT_T12\n</think>" in t16["prompt_text"]
    assert "COT_T5" not in t16["prompt_text"]
    assert "COT_T7" not in t16["prompt_text"]
    assert len(t16["images"]) == 32  # all 16 turns keep both images!
    assert t16["prompt_text"].count("<IMG:") == 32

    cw = output.extra_fields["context_window"]
    assert cw["typed_milestones"] is True
    assert cw["max_milestones"] == 5
    assert cw["active_milestones"] == 1  # only T12 active at T16
    assert cw["max_active_milestones"] == 2  # T5 + T7 simultaneously active at T11
    assert cw["milestone_counts"] == {"empty_close": 1, "grasp": 2, "slip": 1, "release": 1}
    assert cw["total_milestones"] == 5
