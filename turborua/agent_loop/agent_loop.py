from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any

import torch

from turborua.agent_loop.context_window import (
    CompactTurn,
    ContextWindowConfig,
    SlidingContextWindow,
    compact_assistant_message,
    compact_user_message,
)
from turborua.agent_loop.degenerate import onset
from turborua.agent_loop.episode import EndReason, Episode
from turborua.agent_loop.protocol import InvalidAction
from turborua.agent_loop.repetition import RepeatStopServer, tail_repeats
from turborua.agent_loop.tool_parser import NoToolCall
from turborua.monitor.progress_tracker import ProgressTracker
from turborua.sim.env import EpisodeLost
from turborua.trainer.advantage import FAILED_TURN_MARK
from turborua.utils.file_utils import append_line
from turborua.utils.logging_utils import get_logger
from verl.experimental.agent_loop.agent_loop import AgentLoopOutput
from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState, ToolAgentLoop
from verl.utils.profiler import simple_timer

logger = get_logger(__name__)


class TurboRUAAgentLoopOutput(AgentLoopOutput):
    """verl's output with the trajectory's reward on the token it was earned by, the end of the turn whose action
    earned it, instead of the response's last (grpo_progress judges the tokens after it as earning nothing), and its
    failed turn, the last, marked from its first token, or a degenerate one's from the token where its garbage starts
    (FAILED_TURN_MARK: grpo_progress holds the advantage of the tokens from it down)."""

    reward_token: int | None = None
    failed_turn: int | None = None

    def as_dict(self) -> dict[str, Any]:
        output = super().as_dict()
        reward_token = output.pop("reward_token", None)
        failed_turn = output.pop("failed_turn", None)
        if reward_token is not None:
            output["rm_scores"] = torch.zeros_like(output["rm_scores"])
            output["rm_scores"][reward_token] = self.reward_score
        if failed_turn is not None and failed_turn + 1 < len(output["rm_scores"]):
            output["rm_scores"][failed_turn] += FAILED_TURN_MARK
            output["rm_scores"][failed_turn + 1] -= FAILED_TURN_MARK

        return output


def token_at(tokenizer: Any, ids: list[int], offset: int) -> int:
    """The index in ``ids`` of the token that holds character ``offset`` of their decoded text: the most tokens whose
    text ends at or before it, so the tokens before it hold none of the text from there on; at most the second to last,
    which leaves a token after it for FAILED_TURN_MARK's pair."""
    low, high = 0, max(len(ids) - 2, 0)
    while low < high:
        middle = (low + high + 1) // 2
        if len(tokenizer.decode(ids[:middle])) <= offset:
            low = middle
        else:
            high = middle - 1

    return low


class PriorityClient:
    """The replicas' client for one trajectory, each of its requests given the trajectory's priority (vLLM: the lower,
    the sooner)."""

    def __init__(self, server_manager: Any, priority: int) -> None:
        self.server_manager, self.priority = server_manager, priority

    def __getattr__(self, name: str) -> Any:  # what the client does not change is the manager's
        if name == "server_manager":
            raise AttributeError(name)
        return getattr(self.server_manager, name)

    async def generate(self, **kwargs) -> Any:
        return await self.server_manager.generate(**kwargs, priority=self.priority)


class SeedClient:
    """The replicas' client for one trajectory, each of its requests sampled with a seed of its own: a hash of the
    trajectory's key (the run's seed, its episode, its session in the group) and the request's prompt length, which
    grows with every request of the trajectory. A rerun samples the same random numbers where its text is the same."""

    def __init__(self, server_manager: Any, key: str) -> None:
        self.server_manager, self.key = server_manager, key

    def __getattr__(self, name: str) -> Any:  # what the client does not change is the manager's
        if name == "server_manager":
            raise AttributeError(name)
        return getattr(self.server_manager, name)

    async def generate(self, *, prompt_ids: list[int], sampling_params: dict[str, Any], **kwargs) -> Any:
        digest = hashlib.blake2b(f"{self.key}:{len(prompt_ids)}".encode(), digest_size=8).digest()
        seed = int.from_bytes(digest, "big") >> 1  # vLLM: a non-negative 64-bit integer
        return await self.server_manager.generate(
            prompt_ids=prompt_ids, sampling_params={**sampling_params, "seed": seed}, **kwargs
        )


# Registered by turborua/agent_loop/config.yaml (name + _target_): verl keeps that whole entry in its registry; a
# code registration would overwrite it with a bare _target_ the moment this module is imported.
class TurboRUAAgentLoop(ToolAgentLoop):
    """``ToolAgentLoop`` with the environment family's turn structure (observations as user turns, chunked episodes)."""

    LOG_TAIL_CHARS = 300  # of the answer, logged when it has no usable json block
    # restarts of a trajectory whose environment state was lost (its environment process crashed): a third lost run
    # in a row fails the trajectory (and so its group)
    MAX_RESTARTS = 2
    # a turn that ran the episode's budget out with a block repeated this many times at its end (repetition.py) ran
    # out in a loop: with TURBORUA_FAILED_TURN_PENALTY=1 it is the failed turn
    BUDGET_LOOP_REPEATS = 3

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        # the trajectory's state (one loop instance per trajectory)
        self.tool = None  # the environment its row selects (run): one of the run's tools, a family's each, by env class
        self.response_budget: int | None = None  # the trajectory's response tokens (run): its tool's, else the run's
        self.episode: Episode | None = None  # created when a run of the trajectory starts (run)
        self.end_reason: EndReason | None = None  # how the episode ended, once it has
        self.turn_ends: list[int] = []  # per turn of the model, the length of the response at its end (run)
        self.turn_start = 0  # the length of the response when the model's last turn started (run)
        self.garbage_start = 0  # where in the response a degenerate last turn's garbage starts (run)
        self.budget_loop = False  # whether the last turn ran the budget out in a loop (run)
        self.context_window: ContextWindowConfig | None = None  # optional sliding window over completed turns (run)
        self._window: SlidingContextWindow | None = None  # active episode's window state (run)
        self._gen_prompt_token_ids: list[int] | None = None  # cached generation-prompt suffix for think-only compaction
        self._last_step_action: dict[str, Any] | None = None  # parsed action from the step that just finished (run)
        self._last_step_state: dict[str, Any] | None = None  # post-step state from the step that just finished (run)
        self.total_generated_tokens = 0  # cumulative tokens generated across every turn of the episode (run)
        self.max_context_tokens = 0  # peak active context length seen during the episode (run)

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        # the row's tool (EpisodeDataset), the only one verl's run then parses the answers for
        self.tool = self.tools[kwargs["extra_info"]["tool_selection"][0]]
        # with TURBORUA_SEED in the workers' environment, every request of the trajectory has a seed of its own from it,
        # the row's episode and the trajectory's session in its group (SeedClient); below the repeat stop, whose
        # requests for one turn are several
        if os.environ.get("TURBORUA_SEED"):
            key = f"{os.environ['TURBORUA_SEED']}:{kwargs['extra_info']['env']}:{kwargs.get('session_id', 0)}"
            self.server_manager = SeedClient(self.server_manager, key)
        # with TURBORUA_REPEAT_STOP=K in the workers' environment, a turn whose text runs into a block repeated K times in a
        # row is cut off there and ends the episode (repetition.py); 0 turns it off
        if int(os.environ.get("TURBORUA_REPEAT_STOP") or 0):
            self.server_manager = RepeatStopServer(
                self.server_manager, self.tokenizer, int(os.environ["TURBORUA_REPEAT_STOP"])
            )
        # with TURBORUA_REQUEST_PRIORITY=1 in the workers' environment, every request of the trajectory has its row's
        # index as its priority: with rollout.scheduling_policy=priority the replica serves the earlier rows first and
        # preempts the later ones, whose turns would otherwise outrank a long trajectory's next turn
        if os.environ.get("TURBORUA_REQUEST_PRIORITY") == "1":
            self.server_manager = PriorityClient(self.server_manager, int(kwargs["extra_info"]["index"]))
        # a family may stop its episodes before the run's response length (its tool config's response_budget)
        self.response_budget = int(self.tool.config.get("response_budget") or self.response_length)
        self.context_window = ContextWindowConfig.from_env()
        if self.context_window is not None and os.environ.get("TURBORUA_PROCESS_REWARD") == "1":
            raise ValueError("sliding context window cannot be combined with TURBORUA_PROCESS_REWARD=1")

        # each run of the trajectory is an episode of its own, from the row's env args (EpisodeDataset), which the
        # tool closes however the run ends; a run whose episode was lost (a stateful one) cannot go on: the
        # trajectory starts over in a new episode, the lost run discarded
        for restart in range(self.MAX_RESTARTS + 1):
            self.episode, self.end_reason = Episode(json.loads(kwargs["extra_info"]["env"])), None
            self.turn_ends, self.budget_loop = [], False
            self._window = SlidingContextWindow(self.context_window) if self.context_window is not None else None
            self._last_step_action, self._last_step_state = None, None
            self.total_generated_tokens, self.max_context_tokens = 0, 0
            started_at, started_monotonic = time.time(), time.monotonic()
            try:
                output = await super().run(sampling_params, **kwargs)
                break
            except EpisodeLost as exc:
                if restart == self.MAX_RESTARTS:
                    raise
                logger.warning(
                    "TRAJECTORY_RESTART env=%s uid=%s restart=%d: %s",
                    self.episode.env_args,
                    self.episode.uid,
                    restart + 1,
                    exc,
                )
            finally:
                await self.tool.close(self.episode)

        # the reward is the environment's success, or with TURBORUA_PROCESS_REWARD=1 in the workers' environment the
        # episode's milestone reward on the token of the turn that earned it (the algorithm's grpo_progress); with
        # reward_score set here verl calls no reward function, and the extra info becomes the
        # val-aux/<data_source>/<key> metrics
        # with TURBORUA_FAILED_TURN_PENALTY=1 as well, the turn that ended the episode without a usable action is marked
        # for grpo_progress to hold its advantage down (_failed_turn)
        milestone_reward, action_index = self.episode.process_reward()
        if os.environ.get("TURBORUA_PROCESS_REWARD") == "1":
            output.reward_score = milestone_reward
            failed_turn = self._failed_turn()
            if action_index is not None or failed_turn is not None:
                fields = {name: getattr(output, name) for name in output.model_fields_set | {"extra_fields"}}
                output = TurboRUAAgentLoopOutput(
                    **fields,
                    reward_token=None if action_index is None else self.turn_ends[action_index] - 1,
                    failed_turn=failed_turn,
                )
        else:
            output.reward_score = float(self.episode.success)
        output.extra_fields["reward_extra_info"] = {
            "success": float(self.episode.success),
            "done": float(self.episode.done),
            "milestone": milestone_reward,
        }

        if os.environ.get("TURBORUA_EFFICIENCY") == "1":
            efficiency = self.episode.peak_efficiency if action_index is not None else None
            if self.episode.success:
                efficiency = {"tier": "success", "actions": self.episode.num_chunks, "steps": len(self.episode.actions)}
            output.extra_fields["efficiency"] = efficiency
        if os.environ.get("TURBORUA_PROCESS_REWARD") == "1":
            # what grpo_progress reads of the trajectory (algorithm.adv_extra_key=advantage)
            output.extra_fields["advantage"] = {
                "end_reason": self.end_reason.value,
                "efficiency": output.extra_fields.get("efficiency"),
            }

        # the episode's record for the val dumps and the evaluation's records, as a dict (verl ships extra_fields as
        # JSON); written only now: verl takes an empty extra_fields as the mark of the first generation
        output.extra_fields["episode"] = self.episode.record()
        window = getattr(self, "_window", None)
        if window is not None:
            output.extra_fields["context_window"] = {
                "keep_first": window.config.keep_first,
                "keep_recent": window.config.keep_recent,
                "compact_evicted": window.config.compact_evicted,
                "compact_keep_images": window.config.compact_keep_images,
                "trigger_tokens": window.config.trigger_tokens,
                "trigger_turns": window.config.trigger_turns,
                "max_milestones": window.config.max_milestones,
                "typed_milestones": window.config.typed_milestones,
                "compression_triggered": window.compression_triggered,
                "trigger_turn": window.trigger_turn,
                "evicted_turns": window.evicted_turns,
                "compacted_turns": window.compacted_turns,
                "active_milestones": window.active_milestones,
                "max_active_milestones": window.max_active_milestones,
                "total_milestones": window.total_milestones,
                "milestone_counts": window.milestone_counts,
                "total_generated_tokens": self.total_generated_tokens,
                "max_context_tokens": self.max_context_tokens,
                "final_window_tokens": len(output.prompt_ids) + len(output.response_ids),
                "final_window_images": len((output.multi_modal_data or {}).get("images") or []),
            }

        generated_tokens = self.total_generated_tokens if window is not None else int(sum(output.response_mask))

        # uid is the prompt's id, shared by the n trajectories of a group; global_steps is the training step (both from
        # verl's batch)
        record = {
            "env": self.episode.env_args,
            "task": self.tool.env_class.task_name(self.episode.env_args),
            "success": self.episode.success,
            "done": self.episode.done,
            "end_reason": self.end_reason.value,
            "num_chunks": self.episode.num_chunks,
            "executed_steps": len(self.episode.actions),
            "reward": output.reward_score,
            "milestone": milestone_reward,
            "generated_tokens": generated_tokens,
            "uid": kwargs["uid"],
            "step": int(kwargs["global_steps"]),
        }
        if window is not None:
            record["max_context_tokens"] = self.max_context_tokens
            record["evicted_turns"] = window.evicted_turns
            record["compacted_turns"] = window.compacted_turns
            record["compression_triggered"] = window.compression_triggered
            record["trigger_turn"] = window.trigger_turn
            record["active_milestones"] = window.active_milestones
            record["max_active_milestones"] = window.max_active_milestones
            record["total_milestones"] = window.total_milestones
            record["milestone_counts"] = window.milestone_counts
        if "efficiency" in output.extra_fields:
            record["efficiency"] = output.extra_fields["efficiency"]
        logger.warning("EPISODE_END %s", record)
        ProgressTracker.report_trajectory(record)
        self._log_episode(output, record, started_at, started_monotonic)

        return output

    def _failed_turn(self) -> int | None:
        """With TURBORUA_FAILED_TURN_PENALTY=1, where in the response the failed turn's penalty starts: the first token of
        a last turn without a usable action or that ran the budget out in a loop, where a degenerate one's garbage
        starts; None for an episode without one."""
        if os.environ.get("TURBORUA_FAILED_TURN_PENALTY") != "1":
            return None
        if self.end_reason == EndReason.PARSE or (self.end_reason == EndReason.BUDGET and self.budget_loop):
            return self.turn_start
        if self.end_reason == EndReason.DEGENERATE:
            return self.garbage_start
        return None

    def _log_episode(self, output: AgentLoopOutput, record: dict, started_at: float, started_monotonic: float) -> None:
        """Record exact usage for monitoring without changing the output sent to training."""
        log_dir = os.environ.get("TURBORUA_LOG_DIR")
        if not log_dir:
            return
        try:
            limits = getattr(self.tool.env_class, "MAX_STEP_N_BY_SUITE", {})
            window = getattr(self, "_window", None)
            window_generated_tokens = int(sum(output.response_mask))
            usage = {
                **record,
                "episode_uid": self.episode.uid,
                "started_at": started_at,
                "finished_at": time.time(),
                "elapsed_seconds": time.monotonic() - started_monotonic,
                "native_step_limit": limits.get(self.episode.env_args.get("suite")),
                "prompt_tokens": len(output.prompt_ids),
                "generated_tokens": self.total_generated_tokens if window is not None else window_generated_tokens,
                "continuation_tokens": len(output.response_mask),
                "continuation_limit": self.response_budget,
                "context_tokens": len(output.prompt_ids) + len(output.response_ids),
                "context_limit": self.rollout_config.max_model_len,
            }
            if window is not None:
                usage["window_generated_tokens"] = window_generated_tokens
                usage["max_context_tokens"] = self.max_context_tokens
                usage["evicted_turns"] = window.evicted_turns
                usage["compacted_turns"] = window.compacted_turns
                usage["compression_triggered"] = window.compression_triggered
                usage["trigger_turn"] = window.trigger_turn
                usage["active_milestones"] = window.active_milestones
                usage["max_active_milestones"] = window.max_active_milestones
                usage["total_milestones"] = window.total_milestones
                usage["milestone_counts"] = window.milestone_counts
            append_line(os.path.join(log_dir, f"episodes_{os.getpid()}.jsonl"), json.dumps(usage))
        except Exception as exc:
            logger.warning("episode usage log failed: %r", exc)

    async def _handle_pending_state(self, agent_data: AgentData, sampling_params: dict[str, Any]) -> AgentState:
        """Opens the episode and builds the system and first user message from its initial observation."""
        if agent_data.messages:
            raise ValueError(
                f"the dataset row carries a prompt; EpisodeDataset rows must not: {agent_data.messages[:1]}"
            )

        # the initial observation: the task instruction and the first frames
        content, result = await self.tool.open(self.episode)
        self.episode.start_progress = result.get("progress")

        agent_data.image_data = []
        self._add_messages(
            agent_data,
            {"role": "system", "content": self.tool.system_prompt(result)},
            {"role": "user", "content": content},
        )

        # the system prompt carries the whole protocol: no tool schema may reach the model (_prompt_tool_schemas); a
        # prompt that names a tool all the same fails the episode instead of being trained on or scored
        state = await super()._handle_pending_state(agent_data, sampling_params)
        prompt = await self.loop.run_in_executor(None, self.tokenizer.decode, agent_data.prompt_ids)
        if any(name in prompt for name in self.tools):
            raise RuntimeError(f"the prompt renders a tool schema ({sorted(self.tools)}): no prompt may carry one")

        window = getattr(self, "_window", None)
        if window is not None:
            system_token_ids = (
                await self._split_initial_system_prefix(agent_data.messages[1], agent_data.prompt_ids)
                if window.config.keep_first == 0
                else None
            )
            window.start(
                agent_data.messages[0],
                agent_data.messages[1],
                agent_data.prompt_ids,
                agent_data.image_data,
                system_token_ids=system_token_ids,
                initial_state=result.get("state"),
            )
            self.max_context_tokens = max(self.max_context_tokens, len(agent_data.prompt_ids))

        return state

    async def _split_initial_system_prefix(
        self, first_user_message: dict[str, Any], initial_prompt_ids: list[int]
    ) -> list[int]:
        """Splits out the system-turn prefix of ``initial_prompt_ids`` when turn 1 may be evicted (keep_first=0)."""
        first_user_ids = await self.loop.run_in_executor(
            None,
            lambda: self.continuous_token_builder._tokenize_single_non_tool(
                first_user_message,
                tools=[],
                add_generation_prompt=True,
            ),
        )
        if not first_user_ids or list(initial_prompt_ids[-len(first_user_ids) :]) != list(first_user_ids):
            raise ValueError("initial_prompt_ids does not end with the tokenized first user turn")
        return list(initial_prompt_ids[: -len(first_user_ids)])

    async def _get_generation_prompt_token_ids(self) -> list[int]:
        """Returns the model's generation-prompt token suffix (e.g. ``<|im_start|>assistant\\n<think>\\n``), cached."""
        cached = getattr(self, "_gen_prompt_token_ids", None)
        if cached is not None:
            return cached

        def _compute() -> list[int]:
            dummy = {"role": "user", "content": [{"type": "text", "text": "x"}]}
            no_gen = list(
                self.continuous_token_builder._tokenize_single_non_tool(
                    dummy,
                    tools=[],
                    add_generation_prompt=False,
                )
            )
            with_gen = list(
                self.continuous_token_builder._tokenize_single_non_tool(
                    dummy,
                    tools=[],
                    add_generation_prompt=True,
                )
            )
            if len(with_gen) <= len(no_gen) or with_gen[: len(no_gen)] != no_gen:
                raise ValueError("unable to derive generation prompt suffix from continuous_token_builder")
            return with_gen[len(no_gen) :]

        suffix = await self.loop.run_in_executor(None, _compute)
        self._gen_prompt_token_ids = suffix
        return suffix

    async def _build_compact_turn(
        self,
        user_message: dict[str, Any],
        user_state: dict[str, Any] | None,
        assistant_message: dict[str, Any],
        action: dict[str, Any] | None,
        *,
        keep_images: bool = False,
        user_token_ids: list[int] | None = None,
        user_images: list[Any] | None = None,
    ) -> CompactTurn:
        """Builds a compacted representation of one finished turn.

        When ``keep_images`` is False, builds text-only state + final JSON action (no images, no reasoning).
        When ``keep_images`` is True (think-only compaction), preserves the original multimodal user message, images,
        and exact user token prefix (stripping only the trailing generation prompt) while replacing the assistant turn
        with its reasoning-free JSON action.
        """
        compact_assistant = compact_assistant_message(assistant_message, action)
        if keep_images:
            if user_token_ids is None:
                raise ValueError("user_token_ids is required when compact_keep_images=True")
            gen_prompt_ids = await self._get_generation_prompt_token_ids()
            if len(user_token_ids) < len(gen_prompt_ids) or list(user_token_ids[-len(gen_prompt_ids) :]) != gen_prompt_ids:
                raise ValueError("user_token_ids does not end with the model's generation prompt suffix")
            compact_user_ids = list(user_token_ids[: -len(gen_prompt_ids)])
            compact_assistant_ids = await self.loop.run_in_executor(
                None,
                lambda: list(
                    self.continuous_token_builder._tokenize_single_non_tool(
                        compact_assistant,
                        tools=[],
                        add_generation_prompt=False,
                    )
                ),
            )
            return CompactTurn(
                user_message=user_message,
                assistant_message=compact_assistant,
                user_token_ids=compact_user_ids,
                assistant_token_ids=compact_assistant_ids,
                images=list(user_images or ()),
            )

        compact_user = compact_user_message(user_message, user_state)

        def _tokenize() -> tuple[list[int], list[int]]:
            user_ids = list(
                self.continuous_token_builder._tokenize_single_non_tool(
                    compact_user,
                    tools=[],
                    add_generation_prompt=False,
                )
            )
            assistant_ids = list(
                self.continuous_token_builder._tokenize_single_non_tool(
                    compact_assistant,
                    tools=[],
                    add_generation_prompt=False,
                )
            )
            return user_ids, assistant_ids

        compact_user_ids, compact_assistant_ids = await self.loop.run_in_executor(None, _tokenize)
        return CompactTurn(
            user_message=compact_user,
            assistant_message=compact_assistant,
            user_token_ids=compact_user_ids,
            assistant_token_ids=compact_assistant_ids,
        )

    async def _handle_generating_state(
        self, agent_data: AgentData, sampling_params: dict[str, Any], ignore_termination: bool = False
    ) -> AgentState:
        # verl's response so far = every token after the initial prompt (the mask has one entry per such token, 1 for
        # generated, 0 for injected); _resume_generating left room in it, so the turn gets at least one token. A turn
        # may use all of the episode's remaining budget, or with TURBORUA_TURN_TOKENS in the workers' environment at most
        # that many tokens: a turn cut off there has no action, a parse failure
        self.turn_start = len(agent_data.response_mask)
        max_tokens = self.response_budget - len(agent_data.response_mask)
        window = getattr(self, "_window", None)
        rollout_config = getattr(self, "rollout_config", None)
        if window is not None and rollout_config is not None and getattr(rollout_config, "max_model_len", None):
            max_tokens = min(max_tokens, rollout_config.max_model_len - len(agent_data.prompt_ids))
        if os.environ.get("TURBORUA_TURN_TOKENS"):
            max_tokens = min(max_tokens, int(os.environ["TURBORUA_TURN_TOKENS"]))
        await super()._handle_generating_state(
            agent_data, {**sampling_params, "max_tokens": max_tokens}, ignore_termination
        )
        self.turn_ends.append(len(agent_data.response_mask))
        if window is not None:
            generated = len(agent_data.response_ids)
            self.total_generated_tokens += generated
            self.max_context_tokens = max(self.max_context_tokens, len(agent_data.prompt_ids))
            assistant_logprobs = (
                list(agent_data.response_logprobs[-generated:])
                if generated and getattr(agent_data, "response_logprobs", None)
                else None
            )
            window.record_assistant_turn(agent_data.response_ids, assistant_logprobs)
        await self._log_turn(agent_data)

        # the state the base class returned is not used: the turn's outcome is read from what it left, in this order
        context_full = (
            window is not None
            and rollout_config is not None
            and getattr(rollout_config, "max_model_len", None) is not None
            and len(agent_data.prompt_ids) >= rollout_config.max_model_len
        )
        if len(agent_data.response_mask) >= self.response_budget or context_full:  # this turn used up the episode's token budget
            self.end_reason = EndReason.BUDGET
            if os.environ.get("TURBORUA_FAILED_TURN_PENALTY") == "1":
                answer = await self.loop.run_in_executor(None, self.tokenizer.decode, agent_data.response_ids)
                repeats = await self.loop.run_in_executor(None, tail_repeats, answer)
                self.budget_loop = repeats >= self.BUDGET_LOOP_REPEATS
                # one that ran it out degenerated, not in a loop, is a degenerate turn: marked from its garbage
                if not self.budget_loop:
                    await self._degenerated(agent_data, answer)
            return AgentState.TERMINATED

        if int(os.environ.get("TURBORUA_REPEAT_STOP") or 0) and self.server_manager.looped:
            logger.warning("REPEAT_STOP env=%s turn_tokens=%d", self.episode.env_args, len(agent_data.response_ids))
            self.end_reason = EndReason.REPEAT
            return AgentState.TERMINATED

        # with TURBORUA_FAILED_TURN_PENALTY=1, an answer whose reasoning degenerated ends the episode, its action not taken
        if os.environ.get("TURBORUA_FAILED_TURN_PENALTY") == "1":
            answer = await self.loop.run_in_executor(None, self.tokenizer.decode, agent_data.response_ids)
            if await self._degenerated(agent_data, answer):
                return AgentState.TERMINATED

        if not agent_data.tool_calls:  # the base class's parse found no usable json block: parse again for the reason
            try:
                await self.tool_parser.parse(agent_data.response_ids, [self.tool.tool_schema])
            except NoToolCall as exc:
                logger.warning(
                    "PARSE_FAILURE env=%s error=%r answer_tail=%r",
                    self.episode.env_args,
                    str(exc),
                    exc.answer[-self.LOG_TAIL_CHARS :],
                )
                self.end_reason = EndReason.PARSE
                return AgentState.TERMINATED

        return AgentState.PROCESSING_TOOLS

    async def _degenerated(self, agent_data: AgentData, answer: str) -> bool:
        """Whether the turn's reasoning degenerated into garbage (degenerate.py): then the episode ends DEGENERATE, its
        garbage from garbage_start in the response."""
        garbage = await self.loop.run_in_executor(None, onset, answer)
        if garbage is None:
            return False
        token = await self.loop.run_in_executor(None, token_at, self.tokenizer, agent_data.response_ids, garbage)
        self.garbage_start = self.turn_start + token
        logger.warning(
            "DEGENERATE_TURN env=%s garbage_from=%d/%d answer_tail=%r",
            self.episode.env_args,
            garbage,
            len(answer),
            answer[-self.LOG_TAIL_CHARS :],
        )
        self.end_reason = EndReason.DEGENERATE
        return True

    async def _handle_processing_tools_state(self, agent_data: AgentData) -> AgentState:
        with simple_timer("tool_calls", agent_data.metrics):
            action = json.loads(agent_data.tool_calls[0].arguments)
            try:
                content, result = await self.tool.step(self.episode, action)
            except InvalidAction as exc:  # the block is not a valid action: the tool's reason
                logger.warning("PARSE_FAILURE env=%s error=%r", self.episode.env_args, str(exc))
                self.end_reason = EndReason.PARSE
                return AgentState.TERMINATED

        self.episode.update(result)

        if self.episode.done:
            self.end_reason = EndReason.ENV
            return AgentState.TERMINATED

        self._last_step_action = action
        self._last_step_state = result.get("state")
        return await self._resume_generating(agent_data, {"role": "user", "content": content})

    def _prompt_tool_schemas(self, agent_data: AgentData) -> list[dict[str, Any]]:
        # verl's are those of the tools the row selects (extra_info.tool_selection): a prompt of TurboRUA's renders none
        return []

    async def _log_turn(self, agent_data: AgentData) -> None:
        """Writes the turn the model just generated as one JSON line in $TURBORUA_LOG_DIR/turns_<pid>.jsonl: the episode's
        uid and env args, the turn and the text."""
        # the reasoning can be read while the episodes run; the val dump has it only at the end of a validation
        if os.environ.get("TURBORUA_LOG_TURNS") == "0":  # TURBORUA_LOG_TURNS='0' in the workers' environment turns it off
            return

        try:  # a diagnostic: it never ends an episode
            text = await self.loop.run_in_executor(None, self.tokenizer.decode, agent_data.response_ids)
            record = {
                "time": round(time.time(), 1),
                "uid": self.episode.uid,
                "env": self.episode.env_args,
                "turn": self.episode.num_chunks,
                "text": text,
            }
            append_line(os.path.join(os.environ["TURBORUA_LOG_DIR"], f"turns_{os.getpid()}.jsonl"), json.dumps(record))
        except Exception as exc:
            logger.warning("turn log failed: %r", exc)

    async def _resume_generating(self, agent_data: AgentData, message: dict) -> AgentState:
        """Returns to GENERATING with one more user message (tokenized incrementally, mask 0), or ends the episode when
        the message does not fit the budget, keeping nothing of it."""
        merge_result, response_mask, response_logprobs = await self.ct_merge_context_msg(
            agent_data.messages,
            agent_data.messages + [message],
            agent_data.prompt_ids,
            agent_data.response_mask,
            agent_data.response_logprobs or None,
            tools=[],
        )
        window = getattr(self, "_window", None)
        if window is not None:
            if agent_data.response_topk_ids is not None:
                raise NotImplementedError("sliding context window does not support response_topk_ids")
            action = getattr(self, "_last_step_action", None)
            next_state = getattr(self, "_last_step_state", None)
            next_images = self._message_images(message)
            compact_turn = (
                await self._build_compact_turn(
                    window.current_user_message,
                    window.current_state,
                    agent_data.messages[-1],
                    action,
                    keep_images=window.config.compact_keep_images,
                    user_token_ids=window.current_user_token_ids,
                    user_images=window.current_images,
                )
                if window.needs_compact_for_current_turn() and window.current_user_message is not None
                else None
            )
            next_milestone_kind = window.classify_milestone_transition(next_state, action)
            finished_turn, next_user_token_ids, snapshot = window.preview_next_turn(
                assistant_message=agent_data.messages[-1],
                next_user_message=message,
                merge_result=merge_result,
                next_user_images=next_images,
                track_logprobs=bool(agent_data.response_logprobs),
                compact_turn=compact_turn,
            )
            rollout_config = getattr(self, "rollout_config", None)
            context_limit = getattr(rollout_config, "max_model_len", None) if rollout_config is not None else None
            if len(snapshot.response_mask) >= self.response_budget or (
                context_limit is not None and len(snapshot.prompt_ids) >= context_limit
            ):
                self.end_reason = EndReason.BUDGET
                return AgentState.TERMINATED

            window.commit_next_turn(
                finished_turn,
                message,
                next_user_token_ids,
                next_images,
                snapshot.evicted_turns,
                compacted_turns=snapshot.compacted_turns,
                active_milestones=snapshot.active_milestones,
                next_state=next_state,
                next_turn_pinned=next_milestone_kind is not None,
                next_milestone_kind=next_milestone_kind,
            )
            agent_data.messages = snapshot.messages
            agent_data.image_data = snapshot.image_data
            agent_data.prompt_ids = snapshot.prompt_ids
            agent_data.response_mask = snapshot.response_mask
            if snapshot.response_logprobs is not None:
                agent_data.response_logprobs = snapshot.response_logprobs
            agent_data.user_turns += 1
            return AgentState.GENERATING

        if len(response_mask) >= self.response_budget:
            self.end_reason = EndReason.BUDGET
            return AgentState.TERMINATED

        self._add_messages(agent_data, message)
        agent_data.prompt_ids = merge_result.token_ids
        agent_data.response_mask = response_mask
        if agent_data.response_logprobs:
            agent_data.response_logprobs = response_logprobs or []
        if agent_data.response_topk_ids is not None:  # score centering: the message's tokens get placeholder heads
            agent_data.response_topk_ids, agent_data.response_topk_log_probs = (
                self.continuous_token_builder.align_response_topk(
                    merge_result,
                    agent_data.response_topk_ids,
                    agent_data.response_topk_log_probs,
                )
            )

        agent_data.user_turns += 1

        return AgentState.GENERATING

    @staticmethod
    def _message_images(message: dict) -> list[Any]:
        """Returns the image objects embedded in ``message``, in order."""
        if not isinstance(message["content"], list):
            return []
        return [block["image"] for block in message["content"] if block.get("type") == "image"]

    @classmethod
    def _add_messages(cls, agent_data: AgentData, *messages: dict) -> None:
        """Adds ``messages`` to the conversation with their images, which the replica and the trainer pair with the
        messages' image tokens."""
        # every message enters the conversation here: one added elsewhere would come without its images
        agent_data.messages.extend(messages)

        for message in messages:
            agent_data.image_data.extend(cls._message_images(message))
