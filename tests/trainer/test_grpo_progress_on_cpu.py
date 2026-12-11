import numpy as np
import pytest
import torch

from turborua.agent_loop.agent_loop import TurboRUAAgentLoopOutput
from turborua.agent_loop.episode import Episode
from turborua.trainer import advantage
from turborua.trainer.advantage import FAILED_TURN_MARK, compute_grpo_progress_advantage, penalized, turn_overlength
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage


def advantage_rows(efficiency: list, end_reason: str = "env") -> list[dict]:
    """The agent loop's extra_fields["advantage"] of trajectories with these efficiencies."""
    return [{"end_reason": end_reason, "efficiency": row} for row in efficiency]


def episode(start: float, progress: list[float], success: bool = False) -> Episode:
    run = Episode({"suite": "libero_goal", "task_id": 0, "trial_id": 0}, start_progress=start, progress=progress)
    run.success = success

    return run


def test_the_reward_is_the_share_first_reached_past_the_start():
    # milestone 1, 2, back to 1, failed: the reward of milestone 2, earned by the action that reached it
    assert episode(0.0, [0.25, 0.5, 0.25, 0.0]).process_reward() == (0.5, 1)
    # from milestone 2 (of start, 1, 2, 3, goal): milestone 3 is half the way that was left
    assert episode(0.5, [0.5, 0.75, 0.5]).process_reward() == (0.5, 1)
    # nothing beyond the start earns nothing, the start's own milestones included
    assert episode(0.5, [0.5, 0.25]).process_reward() == (0.0, None)
    assert episode(0.5, [0.75], success=True).process_reward() == (1.0, None)
    assert Episode({"suite": "x"}).process_reward() == (0.0, None)


def test_the_output_puts_the_reward_on_its_token():
    output = TurboRUAAgentLoopOutput(
        prompt_ids=[1],
        response_ids=[2, 3, 4, 5],
        response_mask=[1, 1, 0, 1],
        reward_score=0.5,
        metrics={},
        reward_token=1,
    )
    fields = output.as_dict()

    assert fields["rm_scores"].tolist() == [0.0, 0.5, 0.0, 0.0] and "reward_token" not in fields


def test_tokens_after_the_reward_get_its_advantage_at_most_zero():
    rewards = torch.zeros(4, 4)
    rewards[0, 3] = 1.0  # success, on the last token
    rewards[1, 1] = 0.25  # a quarter of the milestones on the second token, below the group's mean
    rewards[2, 1] = 0.75  # three quarters, above it
    mask = torch.ones(4, 4)
    index = np.array(["g"] * 4)

    advantages, _ = compute_grpo_progress_advantage(rewards, mask, index, config={"norm_adv_by_std_in_grpo": True})
    grpo, _ = compute_grpo_outcome_advantage(rewards, mask, index)

    # GRPO's for the success and the failures, below the mean all along, and up to its reward for the one above it
    assert torch.allclose(advantages[[0, 1, 3]], grpo[[0, 1, 3]]) and torch.allclose(advantages[2, :2], grpo[2, :2])
    # after its reward, the one above the mean gets no credit and no blame
    assert grpo[2, 0] > 0 and advantages[2, 2:].tolist() == [0.0, 0.0]


def test_tokens_after_the_reward_get_no_credit():
    rewards = torch.zeros(4, 3)
    rewards[0, 1] = 0.5  # half the milestones, the rest nothing: mean 0.125, deviation 0.25

    advantages, _ = compute_grpo_progress_advantage(rewards, torch.ones(4, 3), np.array(["g"] * 4), config={})

    assert advantages[0].tolist() == pytest.approx([1.5, 1.5, 0.0], abs=1e-4)
    assert advantages[1].tolist() == pytest.approx([-0.5] * 3, abs=1e-4)


def test_a_failure_below_the_mean_keeps_its_advantage_after_the_peak():
    # seven trajectories at 0.8 that then fail, one success: their -0.354, not what earning nothing would get (-11.3)
    rewards = torch.zeros(8, 6)
    rewards[:7, 1] = 0.8
    rewards[7, 5] = 1.0

    advantages, _ = compute_grpo_progress_advantage(rewards, torch.ones(8, 6), np.array(["g"] * 8), config={})

    assert advantages[7].tolist() == pytest.approx([2.475] * 6, abs=1e-3)
    assert advantages[0].tolist() == pytest.approx([-0.354] * 6, abs=1e-3)


def test_the_output_marks_its_failed_turn_and_keeps_the_reward():
    output = TurboRUAAgentLoopOutput(
        prompt_ids=[1],
        response_ids=[2, 3, 4, 5, 6, 7],
        response_mask=[1, 1, 0, 1, 1, 1],
        reward_score=0.5,
        metrics={},
        reward_token=1,
        failed_turn=3,
    )
    fields = output.as_dict()

    assert fields["rm_scores"].tolist() == [0.0, 0.5, 0.0, FAILED_TURN_MARK, -FAILED_TURN_MARK, 0.0]
    assert fields["rm_scores"].sum().item() == 0.5 and "failed_turn" not in fields


def test_a_failed_turn_gets_at_most_the_penalty():
    rewards = torch.zeros(4, 6)
    rewards[0, 5] = 1.0  # success
    rewards[1, 1] = 0.5  # half the milestones, then a failed turn from token 3
    rewards[1, 3], rewards[1, 4] = FAILED_TURN_MARK, -FAILED_TURN_MARK
    rewards[2, 4], rewards[2, 5] = FAILED_TURN_MARK, -FAILED_TURN_MARK  # nothing, then a failed turn from token 4
    mask = torch.ones(4, 6)
    index = np.array(["g"] * 4)
    unmarked = rewards.masked_fill(rewards.abs() == FAILED_TURN_MARK, 0.0)

    advantages, _ = compute_grpo_progress_advantage(rewards, mask, index, config={})
    expected, _ = compute_grpo_progress_advantage(unmarked, mask, index, config={})

    # the marks change no trajectory's reward, nor any token's advantage before a failed turn
    assert torch.equal(advantages[[0, 3]], expected[[0, 3]])
    assert torch.equal(advantages[1, :3], expected[1, :3]) and torch.equal(advantages[2, :4], expected[2, :4])
    # a failed turn's tokens get -1, after a milestone that earned a positive advantage or a failure that earned more
    assert expected[1, 1] > 0 and advantages[1, 3:].tolist() == [-1.0] * 3
    assert -1 < expected[2, 0] < 0 and advantages[2, 4:].tolist() == [-1.0] * 2


def test_a_failed_turn_keeps_a_lower_advantage():
    rewards = torch.zeros(4, 3)
    rewards[:3, 2] = 1.0  # three successes
    rewards[3, 1], rewards[3, 2] = FAILED_TURN_MARK, -FAILED_TURN_MARK  # a failure, its failed turn from token 1

    advantages, _ = compute_grpo_progress_advantage(rewards, torch.ones(4, 3), np.array(["g"] * 4), config={})

    assert advantages[3].tolist() == pytest.approx([-1.5] * 3, abs=1e-3)


@pytest.mark.parametrize("floor", [False, True])
def test_an_env_failure_is_not_blamed_up_to_its_best_milestone(floor):
    rewards = torch.zeros(4, 4)
    rewards[0, 3] = 1.0  # success
    rewards[1, 1] = 0.25  # out of steps after a quarter of the milestones, earned by its second token
    rewards[2, 1] = 0.25  # the same, then its budget ran out
    # the fourth: out of steps with nothing
    extra = [{"end_reason": end, "efficiency": None} for end in ["env", "env", "budget", "env"]]
    config = {"norm_adv_by_std_in_grpo": False, "failure_prefix_floor": floor}

    advantages, _ = compute_grpo_progress_advantage(
        rewards, torch.ones(4, 4), np.array(["g"] * 4), config=config, adv_extra=extra
    )

    # no std normalization: each its distance from the mean, 0.375
    assert advantages[0].tolist() == pytest.approx([0.625] * 4)
    # the env failure's tokens up to its milestone get 0 with the floor, the ones after it its -0.125
    assert advantages[1].tolist() == pytest.approx([0.0, 0.0, -0.125, -0.125] if floor else [-0.125] * 4)
    # a language failure and one with nothing keep theirs all along
    assert advantages[2].tolist() == pytest.approx([-0.125] * 4)
    assert advantages[3].tolist() == pytest.approx([-0.375] * 4)


def test_the_efficiency_offsets_keep_the_floor_and_the_order(monkeypatch):
    monkeypatch.delenv("TURBORUA_TURN_LENGTH_PENALTY", raising=False)
    # four successes, then env failures out of steps: two at a fifth of the milestones (the first faster), two at 0.4
    rewards = torch.zeros(8, 4)
    rewards[:4, 3] = 1.0
    rewards[4:6, 1] = 0.2
    rewards[6:, 1] = 0.4
    costs = [(8, 100), (10, 120), (12, 140), (14, 160), (3, 30), (6, 60), (5, 50), (5, 50)]
    tiers = ["success"] * 4 + ["lift"] * 2 + ["over"] * 2
    efficiency = [{"tier": tier, "actions": n, "steps": t} for tier, (n, t) in zip(tiers, costs, strict=True)]
    config = {
        "norm_adv_by_std_in_grpo": False,
        "failure_prefix_floor": True,
        "efficiency_beta": 0.5,
        "efficiency_gap_fraction": 0.49,
    }
    metrics = {}

    advantages, _ = compute_grpo_progress_advantage(
        rewards, torch.ones(8, 4), np.array(["g"] * 8), config=config, adv_extra=advantage_rows(efficiency),
        adv_metrics=metrics,
    )

    # the failures, below the mean (0.65), are held at 0 with no offset: the faster at 0.2 not over those at 0.4
    prefixes = advantages[:, 0]
    assert prefixes[4:].tolist() == [0.0] * 4
    # the successes keep their offsets, by cost, above them (0.35 from the mean before the offsets)
    assert prefixes[0] > prefixes[1] > prefixes[2] > prefixes[3] > 0
    assert metrics["efficiency/min_gap_retained"] > 0


def test_env_failures_at_their_groups_mean_take_no_offset(monkeypatch):
    monkeypatch.delenv("TURBORUA_TURN_LENGTH_PENALTY", raising=False)
    # a success, two env failures out of steps at 0.5 (the group's mean, the first faster) and one with nothing
    rewards = torch.zeros(4, 4)
    rewards[0, 3] = 1.0
    rewards[1:3, 1] = 0.5
    efficiency = [{"tier": "success", "actions": 8, "steps": 80}, {"tier": "over", "actions": 3, "steps": 30}]
    efficiency += [{"tier": "over", "actions": 9, "steps": 90}, None]
    config = {
        "norm_adv_by_std_in_grpo": False,
        "failure_prefix_floor": True,
        "efficiency_beta": 0.5,
        "efficiency_gap_fraction": 0.49,
    }

    advantages, _ = compute_grpo_progress_advantage(
        rewards, torch.ones(4, 4), np.array(["g"] * 4), config=config, adv_extra=advantage_rows(efficiency)
    )

    # on the floor both: the faster one not lifted over the slower one, which the floor would hold at 0
    assert advantages[1:3].tolist() == [[0.0] * 4] * 2


def test_the_advantages_do_not_depend_on_the_order_of_the_rows(monkeypatch):
    monkeypatch.delenv("TURBORUA_TURN_LENGTH_PENALTY", raising=False)
    # env failures out of steps whose mean, 0.4, float32 rounds up or down with the order it sums them in
    scores = [0.2, 0.2, 0.4, 0.4, 0.4, 0.4, 0.6, 0.6]
    costs = [(3, 30), (6, 60), (4, 40), (5, 50), (6, 60), (8, 80), (5, 50), (10, 100)]
    tiers = ["a", "a", "b", "b", "b", "b", "c", "c"]
    config = {
        "norm_adv_by_std_in_grpo": False,
        "failure_prefix_floor": True,
        "efficiency_beta": 0.5,
        "efficiency_gap_fraction": 0.49,
    }
    orders = [list(range(8))] + [list(np.random.default_rng(seed).permutation(8)) for seed in range(30)]
    by_trajectory = []
    for order in orders:
        rewards = torch.zeros(8, 4)
        rewards[:, 1] = torch.tensor([scores[k] for k in order])
        efficiency = [{"tier": tiers[k], "actions": costs[k][0], "steps": costs[k][1]} for k in order]
        advantages, _ = compute_grpo_progress_advantage(
            rewards, torch.ones(8, 4), np.array(["g"] * 8), config=config, adv_extra=advantage_rows(efficiency)
        )
        by_trajectory.append(advantages[np.argsort(order)])

    for advantages in by_trajectory[1:]:
        torch.testing.assert_close(advantages, by_trajectory[0], rtol=0, atol=1e-6)


def test_the_floor_needs_the_end_reasons():
    with pytest.raises(ValueError, match="metadata missing"):
        compute_grpo_progress_advantage(
            torch.zeros(2, 2), torch.ones(2, 2), np.array(["g", "g"]), config={"failure_prefix_floor": True}
        )


@pytest.fixture
def short_turns(monkeypatch):
    # a first turn of 2 tokens, later ones of 1, the cap at 5
    monkeypatch.setattr(advantage, "FIRST_TURN_LENGTH", 2)
    monkeypatch.setattr(advantage, "TURN_LENGTH", 1)
    monkeypatch.setattr(advantage, "TURN_LENGTH_CAP", 5)


def test_a_turn_is_over_its_length_on_a_ramp_to_the_cap(short_turns):
    mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0]])

    over = turn_overlength(mask)

    # the first turn past its 2 tokens: 1/3, 2/3, 1 at the cap; the second past its 1; the messages none
    assert over[0].tolist() == pytest.approx([0, 0, 1 / 3, 2 / 3, 1, 0, 0, 0, 0.25, 0.5, 0.75, 0])


def test_tokens_past_a_turns_length_get_at_most_the_ramp(short_turns, monkeypatch):
    rewards = torch.zeros(2, 6)
    rewards[0, 5] = 1.0  # a success with a long first turn
    mask = torch.tensor([[1, 1, 1, 1, 0, 1], [1, 1, 0, 1, 1, 1]])
    index = np.array(["g"] * 2)
    plain, _ = compute_grpo_progress_advantage(rewards, mask, index, config={})

    monkeypatch.setenv("TURBORUA_TURN_LENGTH_PENALTY", "1")
    advantages, _ = compute_grpo_progress_advantage(rewards, mask, index, config={})

    # the success's tokens within the lengths keep their advantage, the first turn's third and fourth get -1/3, -2/3
    assert plain[0, 0] > 0 and torch.equal(advantages[0, [0, 1, 5]], plain[0, [0, 1, 5]])
    assert advantages[0, 2:4].tolist() == pytest.approx([-1 / 3, -2 / 3]) and advantages[0, 4] == 0
    # the failure's second turn past its token keeps its lower advantage (-0.707) over -0.25 and -0.5
    assert torch.equal(advantages[1], plain[1]) and plain[1, 4] < -0.5


def test_the_turn_length_penalty_is_scaled(short_turns, monkeypatch):
    rewards = torch.zeros(2, 6)
    rewards[0, 5] = 1.0
    mask = torch.tensor([[1, 1, 1, 1, 0, 1], [1, 1, 0, 1, 1, 1]])
    monkeypatch.setenv("TURBORUA_TURN_LENGTH_PENALTY", "0.2")

    advantages, _ = compute_grpo_progress_advantage(rewards, mask, np.array(["g"] * 2), config={})

    assert advantages[0, 2:4].tolist() == pytest.approx([-0.2 / 3, -0.4 / 3])


def test_the_turn_cap_is_the_runs_turn_tokens(short_turns, monkeypatch):
    monkeypatch.setenv("TURBORUA_TURN_TOKENS", "3")

    # the first turn's 2 tokens, then 1/1 of the way to the cap of 3
    assert turn_overlength(torch.tensor([[1, 1, 1, 1]]))[0].tolist() == [0, 0, 1, 1]


@pytest.mark.parametrize("cap", ["1", "2"])
def test_a_turn_cap_within_the_first_turns_length_leaves_no_tokens_past_it(short_turns, monkeypatch, cap):
    monkeypatch.setenv("TURBORUA_TURN_TOKENS", cap)

    # the first turn's length is 2, a later one's 1: past it from the later turn's second token, at the cap of 2
    expected = [0, 0, 0, 0, 0, 1] if cap == "2" else [0] * 6
    assert turn_overlength(torch.tensor([[1, 1, 1, 0, 1, 1]]))[0].tolist() == expected


def test_penalized_trajectories_have_a_failed_turn_or_tokens_past_a_turns_length(short_turns, monkeypatch):
    rewards = torch.zeros(3, 6)
    rewards[0, 3], rewards[0, 4] = FAILED_TURN_MARK, -FAILED_TURN_MARK
    mask = torch.tensor([[1, 1, 0, 1, 1, 1], [1, 1, 1, 0, 1, 0], [1, 1, 0, 1, 0, 1]])

    assert penalized(rewards, mask).tolist() == [True, False, False]
    monkeypatch.setenv("TURBORUA_TURN_LENGTH_PENALTY", "0.2")
    # the second's first turn runs a token past its 2
    assert penalized(rewards, mask).tolist() == [True, True, False]


def test_efficiency_orders_prefixes_and_preserves_the_outcome_gap(monkeypatch):
    monkeypatch.delenv("TURBORUA_TURN_LENGTH_PENALTY", raising=False)
    scores = torch.zeros(8, 5)
    scores[:4, 4] = 1.0
    scores[4:6, 1] = 0.99
    scores[6, 1] = 0.98
    mask = torch.ones_like(scores)
    mask[:, 2] = 0
    index = np.array(["group"] * len(scores))
    costs = [(2, 9), (4, 12), (5, 10), (10, 30), (2, 5), (8, 30), (1, 1), (1, 1)]
    aux = [{"tier": "success" if i < 4 else "over", "actions": n, "steps": t} for i, (n, t) in enumerate(costs)]
    base, _ = compute_grpo_progress_advantage(scores, mask, index)
    actual, returns = compute_grpo_progress_advantage(
        scores, mask, index, config={"efficiency_beta": 0.1}, adv_extra=advantage_rows(aux)
    )
    assert actual[0, 0] > actual[3, 0] and actual[4, 0] > actual[5, 0]
    assert actual[:4, 0].min() > actual[4:6, 0].max() > actual[6, 0]
    assert actual[4:6, 0].min() > actual[6, 0] > actual[7, 0]
    assert torch.equal(actual[4:, 2:], base[4:, 2:])
    assert torch.equal(actual[6:], base[6:])
    assert actual[:, 2].eq(0).all() and torch.equal(actual, returns)
    assert advantage.efficiency_pair(aux[1], aux[2]) == 0


def test_all_success_efficiency_changes_policy_gradient():
    scores = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
    aux = [{"tier": "success", "actions": n, "steps": t} for n, t in [(8, 110), (10, 140)]]
    adv, _ = compute_grpo_progress_advantage(
        scores,
        torch.ones_like(scores),
        np.array(["g", "g"]),
        config={"efficiency_beta": 0.1},
        adv_extra=advantage_rows(aux),
    )
    expected = 0.1 * (2 / 10 + 30 / 140) / 2
    assert torch.allclose(adv[:, 0], torch.tensor([expected, -expected]))
    log_ratio = torch.zeros_like(adv, requires_grad=True)
    loss = -(adv * log_ratio.exp()).mean(1).mean()
    loss.backward()
    assert log_ratio.grad[0].lt(0).all() and log_ratio.grad[1].gt(0).all()


def test_efficiency_uses_first_peak_and_actual_executed_steps():
    ep = Episode({}, start_progress=0.0)
    for progress, steps, stage in [(0.2, 6, "reach"), (0.8, 9, "over"), (0.4, 3, "grasp"), (0.8, 2, "over")]:
        ep.update(
            {
                "progress": progress,
                "actions": [0] * steps,
                "milestone_stages": {"obj": stage},
                "rewards": [0.0] * steps,
                "done": False,
            }
        )
    assert ep.peak_efficiency == {"tier": '{"obj": "over"}', "actions": 2, "steps": 15}
    assert ep.process_reward() == (0.8, 1)


def test_final_efficiency_cap_preserves_close_tiers_and_reports_actual_token_changes(monkeypatch):
    monkeypatch.delenv("TURBORUA_TURN_LENGTH_PENALTY", raising=False)
    scores = torch.zeros(8, 4)
    scores[:6, 1] = torch.tensor([1, 1, 0.99, 0.99, 0.98, 0.98])
    mask = torch.ones_like(scores)
    mask[:, 0] = 0
    idx = np.array(["prompt"] * 8)
    meta = [{"tier": tier, "actions": n, "steps": n * 5} for tier in ("success", "over", "lift") for n in (1, 100)] + [
        None,
        None,
    ]
    base, _ = compute_grpo_progress_advantage(scores, mask, idx)
    metrics = {}
    v2, _ = compute_grpo_progress_advantage(
        scores,
        mask,
        idx,
        config={"efficiency_beta": 0.5, "efficiency_gap_fraction": 0.49},
        adv_extra=advantage_rows(meta),
        adv_metrics=metrics,
    )
    assert v2[:2, 1].min() > v2[2:4, 1].max()
    assert v2[2:4, 1].min() > v2[4:6, 1].max()
    assert 0.01999 <= metrics["efficiency/min_gap_retained"] < 0.021
    assert metrics["efficiency/effective_rows"] == 6
    assert metrics["efficiency/effective_token_fraction"] == pytest.approx(
        (base != v2).sum().item() / mask.sum().item()
    )
    assert torch.equal(base[:, 2:], v2[:, 2:])
    assert v2[:, 0].eq(0).all()


def test_efficiency_metric_excludes_tokens_clipped_by_existing_penalties(monkeypatch):
    monkeypatch.setattr(advantage, "FIRST_TURN_LENGTH", 0)
    monkeypatch.setenv("TURBORUA_TURN_TOKENS", "4")
    monkeypatch.setenv("TURBORUA_TURN_LENGTH_PENALTY", "1")
    scores = torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 2)
    meta = [{"tier": "success", "actions": n, "steps": n} for n in (2, 3)]
    metrics = {}
    base, _ = compute_grpo_progress_advantage(scores, torch.ones_like(scores), np.array(["x", "x"]))
    changed, _ = compute_grpo_progress_advantage(
        scores,
        torch.ones_like(scores),
        np.array(["x", "x"]),
        config={"efficiency_beta": 0.5, "efficiency_gap_fraction": 0.49},
        adv_extra=advantage_rows(meta),
        adv_metrics=metrics,
    )
    assert torch.equal(base, changed)
    assert metrics["efficiency/adjusted_rows"] == 2
    assert metrics["efficiency/effective_rows"] == 0
