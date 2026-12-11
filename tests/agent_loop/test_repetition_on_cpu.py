import asyncio
import types

from turborua.agent_loop import repetition
from turborua.agent_loop.agent_loop import TurboRUAAgentLoop
from turborua.agent_loop.episode import EndReason, Episode
from turborua.agent_loop.repetition import RepeatStopServer, tail_repeats
from verl.experimental.agent_loop.tool_agent_loop import AgentState, ToolAgentLoop

EOS = 0
REASONING = "".join(f"The gripper is at x={i}, so the bowl is {i % 7} cm to its left; I move {i % 5} cm down. " for i in range(80))
# a block of ~450 characters with no shorter repeat inside it
BLOCK = "".join(f"Wait: the fingers are at z={i}, the rim at {i}.5. Looking down, is the rim above the tips? " for i in range(5))


class Tokenizer:
    """One token per character: a token's id is its character's code."""

    eos_token_id, pad_token_id = EOS, None

    def decode(self, ids) -> str:
        return "".join(chr(i) for i in ids if i != EOS)


class Server:
    """Answers each request with the next ``max_tokens`` characters of ``text`` after the turn's tokens so far."""

    def __init__(self, prompt: list[int], text: str) -> None:
        self.prompt, self.ids, self.requests = prompt, [ord(c) for c in text] + [EOS], []

    async def generate(self, *, prompt_ids, sampling_params, **kwargs):
        done = len(prompt_ids) - len(self.prompt)
        assert prompt_ids[: len(self.prompt)] == self.prompt and prompt_ids[len(self.prompt) :] == self.ids[:done]
        self.requests.append(sampling_params["max_tokens"])
        out = self.ids[done : done + sampling_params["max_tokens"]]
        return types.SimpleNamespace(
            token_ids=out,
            log_probs=None,
            num_preempted=0,
            stop_reason="completed",
            model_copy=lambda update: types.SimpleNamespace(**update),
        )


def run_turn(text: str, max_tokens: int, repeats: int = 12):
    server = Server([5, 6, 7], text)
    client = RepeatStopServer(server, Tokenizer(), repeats)
    output = asyncio.run(client.generate(prompt_ids=[5, 6, 7], sampling_params={"max_tokens": max_tokens}))
    return client, server, Tokenizer().decode(output.token_ids)


def test_reasoning_does_not_repeat():
    assert tail_repeats(REASONING) == 1
    assert tail_repeats("short") == 1


def test_a_loop_counts_its_repeats():
    assert tail_repeats(REASONING + BLOCK * 12) >= 12
    # a block repeated at the end of a turn that then went on is no longer at the end
    assert tail_repeats(REASONING + BLOCK * 12 + REASONING) == 1


def test_a_short_turn_is_one_request():
    client, server, text = run_turn(REASONING[:1000], max_tokens=100_000)

    assert (text, server.requests, client.looped) == (REASONING[:1000], [repetition.CHUNK_TOKENS], False)


def test_a_long_turn_continues_in_chunks_up_to_its_limit(monkeypatch):
    monkeypatch.setattr(repetition, "CHUNK_TOKENS", 1000)

    client, server, text = run_turn(REASONING * 3, max_tokens=2500)

    assert (text, server.requests, client.looped) == ((REASONING * 3)[:2500], [1000, 1000, 500], False)


def test_a_loop_is_cut_off_once_it_repeats_enough(monkeypatch):
    monkeypatch.setattr(repetition, "CHUNK_TOKENS", 500)

    client, server, text = run_turn(REASONING + BLOCK * 200, max_tokens=200_000)

    assert client.looped
    assert 12 <= tail_repeats(text) and len(text) < len(REASONING) + 14 * len(BLOCK)


def test_a_cut_off_turn_ends_the_episode_on_repeat(monkeypatch):
    async def generate(self, agent_data, sampling_params, ignore_termination=False):
        agent_data.response_ids = [7, 7, 7]
        agent_data.response_mask = agent_data.response_mask + [1, 1, 1]
        agent_data.tool_calls = []
        return AgentState.TERMINATED

    monkeypatch.setenv("TURBORUA_LOG_TURNS", "0")
    monkeypatch.setenv("TURBORUA_REPEAT_STOP", "12")
    monkeypatch.setattr(ToolAgentLoop, "_handle_generating_state", generate)
    loop = object.__new__(TurboRUAAgentLoop)
    loop.response_budget, loop.end_reason, loop.turn_ends = 100, None, []
    loop.episode, loop.tokenizer = Episode({"suite": "libero_goal"}), Tokenizer()
    loop.server_manager = RepeatStopServer(None, Tokenizer(), 12)
    loop.server_manager.looped = True

    async def run():
        loop.loop = asyncio.get_running_loop()
        return await loop._handle_generating_state(types.SimpleNamespace(response_mask=[1] * 10), {})

    assert (asyncio.run(run()), loop.end_reason) == (AgentState.TERMINATED, EndReason.REPEAT)
