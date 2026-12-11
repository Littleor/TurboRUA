import copy
import json
from types import SimpleNamespace

from turborua.agent_loop.agent_loop import TurboRUAAgentLoop
from turborua.agent_loop.episode import Episode


def test_episode_usage_counts_generated_and_observation_tokens_without_changing_training_output(tmp_path, monkeypatch):
    monkeypatch.setenv("TURBORUA_LOG_DIR", str(tmp_path))
    monkeypatch.setattr("turborua.agent_loop.agent_loop.time.time", lambda: 120.0)
    monkeypatch.setattr("turborua.agent_loop.agent_loop.time.monotonic", lambda: 50.0)
    loop = object.__new__(TurboRUAAgentLoop)
    loop.episode = Episode({"suite": "libero_goal", "task_id": 1, "trial_id": 40})
    loop.tool = SimpleNamespace(env_class=SimpleNamespace(MAX_STEP_N_BY_SUITE={"libero_goal": 300}))
    loop.response_budget = 160000
    loop.rollout_config = SimpleNamespace(max_model_len=164096)
    output = SimpleNamespace(
        prompt_ids=[11, 12],
        response_ids=[20, 21, 22, 23, 24],
        response_mask=[1, 1, 0, 0, 1],
        reward_score=1.0,
        extra_fields={"episode": {"success": True}},
    )
    record = {"uid": "prompt-group", "success": True, "executed_steps": 42, "num_chunks": 3}
    before_output, before_record = copy.deepcopy(vars(output)), copy.deepcopy(record)

    loop._log_episode(output, record, started_at=100.0, started_monotonic=30.0)

    [path] = tmp_path.glob("episodes_*.jsonl")
    actual = json.loads(path.read_text())
    assert actual["episode_uid"] == loop.episode.uid
    assert actual["generated_tokens"] == 3
    assert actual["continuation_tokens"] == 5 and actual["continuation_limit"] == 160000
    assert actual["prompt_tokens"] == 2 and actual["context_tokens"] == 7
    assert actual["context_limit"] == 164096 and actual["native_step_limit"] == 300
    assert actual["elapsed_seconds"] == 20.0
    assert vars(output) == before_output and record == before_record


def test_usage_log_failure_does_not_interrupt_a_trajectory(tmp_path, monkeypatch):
    monkeypatch.setenv("TURBORUA_LOG_DIR", str(tmp_path / "missing"))
    loop = object.__new__(TurboRUAAgentLoop)
    loop.episode = Episode({"suite": "libero_goal"})
    loop.tool = SimpleNamespace(env_class=SimpleNamespace())
    loop.rollout_config = SimpleNamespace(max_model_len=128)
    loop.response_budget = 100
    output = SimpleNamespace(prompt_ids=[1], response_ids=[2], response_mask=[1])

    loop._log_episode(output, {}, started_at=0.0, started_monotonic=0.0)
