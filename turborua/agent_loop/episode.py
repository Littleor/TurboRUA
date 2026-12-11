from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any
from uuid import uuid4


class EndReason(str, Enum):
    """How an episode ends, each by the text its EPISODE_END record names it with."""

    ENV = "env"  # the environment finished it
    PARSE = "parse"  # an answer without a usable action
    DEGENERATE = "degenerate"  # an answer whose reasoning degenerated into garbage (turborua/agent_loop/degenerate.py)
    REPEAT = "repeat"  # a turn cut off in a loop of reasoning repeated word for word (turborua/agent_loop/repetition.py)
    BUDGET = "budget"  # its response tokens ran out


@dataclass(eq=False)  # each episode is a run of its own: two are never the same by their contents
class Episode:
    """One run of a trajectory, as the agent loop records it: its env args, the native actions executed and what the
    model's actions earned; the tool's client knows it by its uid."""

    env_args: dict[str, Any]  # the env class's arguments (the row's extra_info["env"], decoded)
    uid: str = field(default_factory=lambda: uuid4().hex)  # this trajectory's own id: the n of a group share their env
    actions: list[Any] = field(default_factory=list)  # every native action executed, in order
    num_chunks: int = 0  # the model's actions carried out
    chunk_rewards: list[float] = field(default_factory=list)  # the reward of each of the model's actions
    done: bool = False  # the simulator ended the episode
    success: bool = False  # it ended with the task done
    # the share of the task's milestones met at the start and after each of the model's actions (the env's results'
    # "progress"; None for a family without milestones)
    start_progress: float | None = None
    progress: list[float] = field(default_factory=list)

    peak_efficiency: dict | None = None

    def update(self, result: dict[str, Any]) -> None:
        """Accounts for one of the model's actions by the simulator's ``result``, whose ``actions`` are the native
        actions taken."""
        self.actions.extend(result["actions"])
        if "progress" in result:
            progress = float(result["progress"])
            stages = result.get("milestone_stages")
            if stages is not None and progress > max(self.progress, default=self.start_progress or 0.0):
                self.peak_efficiency = {
                    "tier": json.dumps(stages, sort_keys=True),
                    "actions": self.num_chunks + 1,
                    "steps": len(self.actions),
                }
            self.progress.append(progress)
        self.chunk_rewards.append(float(sum(float(r) for r in result["rewards"])))

        self.num_chunks += 1
        self.done = bool(result["done"])
        self.success = self.is_success(result)

    def process_reward(self) -> tuple[float, int | None]:
        """The episode's reward with milestones and the model's action that earned it (None: its last one): 1.0 for the
        task done, else the share of the milestones between the start and the goal that the episode got to at best,
        earned by the action that first got there; what the start already met earns nothing."""
        if self.success:
            return 1.0, None
        if self.start_progress is None or not self.progress or max(self.progress) <= self.start_progress:
            return 0.0, None

        best = max(self.progress)

        return (best - self.start_progress) / (1.0 - self.start_progress), self.progress.index(best)

    def record(self) -> dict[str, Any]:
        """Returns the run as the val dumps and the evaluation's records keep it."""
        return {
            "env": self.env_args,
            "uid": self.uid,
            "actions": self.actions,
            "executed_steps": len(self.actions),
            "num_chunks": self.num_chunks,
            "chunk_rewards": self.chunk_rewards,
            "done": self.done,
            "success": self.success,
            "start_progress": self.start_progress,
            "progress": self.progress,
        }

    @staticmethod
    def is_success(result: dict[str, Any]) -> bool:
        """Returns whether ``result`` ends its episode with the task done: its action earned a reward."""
        return bool(result["done"]) and sum(float(reward) for reward in result["rewards"]) > 0.0
