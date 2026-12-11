from __future__ import annotations

import collections
import time
from typing import Any

import ray

from turborua.utils.logging_utils import get_logger
from turborua.utils.ray_utils import ON_RAY_HEAD

logger = get_logger(__name__)

# the end reasons of a trajectory whose last turn failed (TURBORUA_FAILED_TURN_PENALTY: penalized whatever its group earned)
FAILED_TURN_ENDS = ("parse", "degenerate")


class ProgressTracker:
    """Detached Ray actor (see ``handle``) holding one record per finished trajectory; the progress panel reads its
    ``stats``."""

    NAME = "turborua_progress"  # the actor's name in the Ray cluster
    NAMESPACE = "turborua"  # its Ray namespace

    def __init__(self) -> None:
        self.start_time = time.time()
        self.records: list[dict[str, Any]] = []

    @classmethod
    def report_trajectory(cls, record: dict[str, Any]) -> None:
        """Fire-and-forget report from an agent loop at the end of a trajectory; never raises."""
        try:
            cls.handle().report.remote(record)
        except Exception as exc:  # progress must never fail a trajectory
            logger.warning("progress report failed: %s", exc)

    def report(self, record: dict[str, Any]) -> None:
        self.records.append(record)

    def size(self) -> int:
        return len(self.records)

    def since(self, cursor: int) -> tuple[list[dict[str, Any]], int]:
        """The records after the first ``cursor`` ones, and how many there are in all."""
        return self.records[cursor:], len(self.records)

    @staticmethod
    def metrics(records: list[dict[str, Any]]) -> dict[str, float]:
        """The rollout/ metrics of finished trajectories (every one, the groups the DAPO filter evicts included): the
        reward, the success and the milestone share (Episode.process_reward), overall and per suite; the turns, the generated tokens and the end reasons."""
        if not records:
            return {}

        def mean(values) -> float:
            values = list(values)
            return sum(values) / len(values)

        metrics = {"rollout/trajectories": len(records)}
        groups: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for r in records:
            groups["all"].append(r)
            groups[f"suite/{r['env'].get('suite')}"].append(r)
            if "back" in r["env"]:
                groups[f"back/{r['env']['back']}"].append(r)
        for name, rs in groups.items():
            prefix = "rollout" if name == "all" else f"rollout/{name}"
            metrics[f"{prefix}/reward"] = mean(float(r.get("reward", r["success"])) for r in rs)
            metrics[f"{prefix}/success"] = mean(float(r["success"]) for r in rs)
            metrics[f"{prefix}/milestone"] = mean(float(r.get("milestone", 0.0)) for r in rs)
            metrics[f"{prefix}/milestone_any"] = mean(float(r.get("milestone", 0.0) > 0) for r in rs)
            metrics[f"{prefix}/n"] = len(rs)

        turns = [int(r["num_chunks"]) for r in records]
        tokens = [int(r.get("generated_tokens", 0)) for r in records]
        metrics.update(
            {
                "rollout/turns/mean": mean(turns),
                "rollout/turns/max": max(turns),
                "rollout/tokens/mean": mean(tokens),
                "rollout/tokens/max": max(tokens),
                # the model's tokens per turn: a turn's reasoning and its action
                "rollout/tokens/per_turn": sum(tokens) / max(sum(turns), 1),
            }
        )
        for reason, n in collections.Counter(r["end_reason"] for r in records).items():
            metrics[f"rollout/end_reason/{reason}"] = n / len(records)

        return metrics

    def stats(self, rollout_n: int) -> dict[str, Any]:
        """The latest step's trajectories: counts, end reasons, per-task successes and, by prompt uid, the judged groups
        (every trajectory rewarded) and the kept ones, as the trainer's DAPO filter keeps them (TurboRUAReplayBuffer):
        rewards that differ (the milestone share with TURBORUA_PROCESS_REWARD=1), or a trajectory that ended on a failed
        turn, whose penalty trains whatever the group earned."""
        step = max((r["step"] for r in self.records), default=None)
        step_records = [r for r in self.records if r["step"] == step]

        groups: dict[Any, list[dict[str, Any]]] = collections.defaultdict(list)
        tasks: dict[str, list[int]] = {}
        for r in step_records:
            groups[r["uid"]].append(r)
            counts = tasks.setdefault(r["task"], [0, 0])
            counts[0] += 1
            counts[1] += int(bool(r["success"]))

        def rewards(group: list[dict[str, Any]]) -> list[float]:
            return [float(r.get("reward", r["success"])) for r in group]

        judged_groups = [g for g in groups.values() if len(g) == rollout_n]
        kept_groups = [
            g
            for g in judged_groups
            if rollout_n == 1 or len(set(rewards(g))) > 1 or any(r["end_reason"] in FAILED_TURN_ENDS for r in g)
        ]

        return {
            "started": self.start_time,
            "step": step,
            "finished": len(step_records),
            "success": sum(int(bool(r["success"])) for r in step_records),
            "accept": rollout_n * len(kept_groups),
            "judged": len(judged_groups),
            "accept_groups": len(kept_groups),
            "zero": sum(1 for g in judged_groups if max(rewards(g)) <= 0),
            "one": sum(1 for g in judged_groups if min(rewards(g)) >= 1),
            # avg@n: the mean pass rate (success) over every judged group, the rejected ones included
            "avg_at_n": (
                sum(sum(bool(r["success"]) for r in g) / len(g) for g in judged_groups) / len(judged_groups)
                if judged_groups
                else None
            ),
            "turns": sum(int(r["num_chunks"]) for r in self.records),
            "end_reason": dict(collections.Counter(r["end_reason"] for r in step_records)),
            "tasks": tasks,
        }

    @classmethod
    def handle(cls) -> ray.actor.ActorHandle:
        """The cluster's tracker actor, created on first use (from any process of the Ray cluster)."""
        actor_cls = ray.remote(num_cpus=0)(cls)
        options = dict(
            name=cls.NAME, namespace=cls.NAMESPACE, get_if_exists=True, lifetime="detached", resources=ON_RAY_HEAD
        )

        return actor_cls.options(**options).remote()
