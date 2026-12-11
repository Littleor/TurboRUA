import asyncio
import types

import pytest

from turborua.agent_loop.agent_loop import TurboRUAAgentLoop, token_at
from turborua.agent_loop.degenerate import onset
from turborua.agent_loop.episode import EndReason, Episode
from verl.experimental.agent_loop.tool_agent_loop import AgentState, ToolAgentLoop

GARBAGE = "The bowl is left of the plate. " + "?:*!?:" * 60 + "\n</think>\n\n```json\n{}\n```"
REASONING = "The bowl is left of the plate. I move left.\n</think>\n\n```json\n{}\n```"


class Tokenizer:
    """Decodes a turn's one token to the turn's text."""

    def __init__(self, text: str) -> None:
        self.text = text

    def decode(self, ids) -> str:
        return self.text


async def generate(self, agent_data, sampling_params, ignore_termination=False) -> AgentState:
    """The base class's generation step: a turn of three tokens, with an action."""
    agent_data.response_ids = [7, 7, 7]
    agent_data.response_mask = agent_data.response_mask + [1, 1, 1]
    agent_data.tool_calls = ["the action"]
    return AgentState.PROCESSING_TOOLS


def turn(monkeypatch, text: str) -> tuple[TurboRUAAgentLoop, AgentState]:
    monkeypatch.setenv("TURBORUA_LOG_TURNS", "0")
    monkeypatch.setattr(ToolAgentLoop, "_handle_generating_state", generate)
    loop = object.__new__(TurboRUAAgentLoop)
    loop.response_budget, loop.end_reason, loop.turn_ends = 100, None, []
    loop.episode, loop.tokenizer = Episode({"suite": "libero_goal"}), Tokenizer(text)

    async def run() -> AgentState:
        loop.loop = asyncio.get_running_loop()
        return await loop._handle_generating_state(types.SimpleNamespace(response_mask=[1] * 10), {})

    return loop, asyncio.run(run())


@pytest.mark.parametrize("penalty", ["0", "1"])
def test_a_degenerate_turn_ends_the_episode_with_the_penalty_on(monkeypatch, penalty):
    monkeypatch.setenv("TURBORUA_FAILED_TURN_PENALTY", penalty)

    loop, state = turn(monkeypatch, GARBAGE)

    if penalty == "1":
        assert (state, loop.end_reason) == (AgentState.TERMINATED, EndReason.DEGENERATE)
    else:
        assert (state, loop.end_reason) == (AgentState.PROCESSING_TOOLS, None)
    assert (loop.turn_start, loop.turn_ends) == (10, [13])


class Characters:
    """One token per character of the text, two for a pair of them past the first ten (tokens of two lengths)."""

    def __init__(self, text: str) -> None:
        self.pieces = list(text[:10]) + [text[i : i + 2] for i in range(10, len(text), 2)]

    def decode(self, ids) -> str:
        return "".join(self.pieces[i] for i in ids)


def test_a_degenerate_turn_is_marked_from_where_its_garbage_starts(monkeypatch):
    monkeypatch.setenv("TURBORUA_FAILED_TURN_PENALTY", "1")
    tokenizer = Characters(GARBAGE)

    async def generate_text(self, agent_data, sampling_params, ignore_termination=False) -> AgentState:
        agent_data.response_ids = list(range(len(tokenizer.pieces)))
        agent_data.response_mask = agent_data.response_mask + [1] * len(tokenizer.pieces)
        return AgentState.PROCESSING_TOOLS

    loop, _ = turn(monkeypatch, GARBAGE)
    monkeypatch.setattr(ToolAgentLoop, "_handle_generating_state", generate_text)
    loop.tokenizer, loop.end_reason, loop.turn_ends, loop.response_budget = tokenizer, None, [], 10**6

    async def run() -> AgentState:
        loop.loop = asyncio.get_running_loop()
        return await loop._handle_generating_state(types.SimpleNamespace(response_mask=[1] * 10), {})

    assert asyncio.run(run()) == AgentState.TERMINATED
    # the response's 10 tokens, then the turn's up to the garbage: none of them holds any of it
    start = onset(GARBAGE)
    assert (
        len(tokenizer.decode(range(loop.garbage_start - 10)))
        <= start
        < len(tokenizer.decode(range(loop.garbage_start - 9)))
    )


@pytest.mark.parametrize("offset", [0, 9, 10, 11, 25, 10**6])
def test_the_token_at_a_character_holds_it(offset):
    tokenizer = Characters("x" * 40)
    ids = list(range(len(tokenizer.pieces)))

    token = token_at(tokenizer, ids, offset)

    assert len(tokenizer.decode(ids[:token])) <= offset and token <= len(ids) - 2
    assert offset >= 38 or offset < len(tokenizer.decode(ids[: token + 1]))


# a block of 322 characters (7 sentences) repeated at the turn's end: repetition.py's loop, not degenerate.py's garbage
LOOP = "I move the arm left and check the bowl again. " * 40


@pytest.mark.parametrize(("penalty", "text", "marked"), [("1", LOOP, True), ("1", REASONING, False), ("0", LOOP, False)])
def test_a_turn_that_runs_the_budget_out_in_a_loop_is_the_failed_turn(monkeypatch, penalty, text, marked):
    monkeypatch.setenv("TURBORUA_FAILED_TURN_PENALTY", penalty)
    monkeypatch.setenv("TURBORUA_LOG_TURNS", "0")
    monkeypatch.setattr(ToolAgentLoop, "_handle_generating_state", generate)
    loop = object.__new__(TurboRUAAgentLoop)
    # the turn's three tokens reach the budget of 13
    loop.response_budget, loop.end_reason, loop.turn_ends, loop.budget_loop = 13, None, [], False
    loop.episode, loop.tokenizer = Episode({"suite": "libero_goal"}), Tokenizer(text)

    async def run() -> AgentState:
        loop.loop = asyncio.get_running_loop()
        return await loop._handle_generating_state(types.SimpleNamespace(response_mask=[1] * 10), {})

    assert (asyncio.run(run()), loop.end_reason) == (AgentState.TERMINATED, EndReason.BUDGET)
    assert loop._failed_turn() == (10 if marked else None)


@pytest.mark.parametrize("penalty", ["0", "1"])
def test_a_turn_that_runs_the_budget_out_degenerated_is_a_degenerate_turn(monkeypatch, penalty):
    monkeypatch.setenv("TURBORUA_FAILED_TURN_PENALTY", penalty)
    monkeypatch.setenv("TURBORUA_LOG_TURNS", "0")
    monkeypatch.setattr(ToolAgentLoop, "_handle_generating_state", generate)
    loop = object.__new__(TurboRUAAgentLoop)
    loop.response_budget, loop.end_reason, loop.turn_ends, loop.budget_loop = 13, None, [], False
    loop.episode, loop.tokenizer = Episode({"suite": "libero_goal"}), Tokenizer(GARBAGE)

    async def run() -> AgentState:
        loop.loop = asyncio.get_running_loop()
        return await loop._handle_generating_state(types.SimpleNamespace(response_mask=[1] * 10), {})

    assert asyncio.run(run()) == AgentState.TERMINATED
    if penalty == "1":
        assert (loop.end_reason, loop._failed_turn()) == (EndReason.DEGENERATE, loop.garbage_start)
    else:
        assert (loop.end_reason, loop._failed_turn()) == (EndReason.BUDGET, None)


def test_the_failed_turn_of_a_parse_failure_and_a_degenerate_turn(monkeypatch):
    monkeypatch.setenv("TURBORUA_FAILED_TURN_PENALTY", "1")
    loop = object.__new__(TurboRUAAgentLoop)
    loop.turn_start, loop.garbage_start, loop.budget_loop = 10, 14, False

    loop.end_reason = EndReason.PARSE
    assert loop._failed_turn() == 10
    loop.end_reason = EndReason.DEGENERATE
    assert loop._failed_turn() == 14
    loop.end_reason = EndReason.ENV
    assert loop._failed_turn() is None


def test_a_sound_turn_goes_on_to_its_action(monkeypatch):
    monkeypatch.setenv("TURBORUA_FAILED_TURN_PENALTY", "1")

    loop, state = turn(monkeypatch, REASONING)

    assert (state, loop.end_reason) == (AgentState.PROCESSING_TOOLS, None)
