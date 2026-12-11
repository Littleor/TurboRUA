import asyncio
import types

from turborua.agent_loop import repetition
from turborua.agent_loop.agent_loop import PriorityClient
from turborua.agent_loop.repetition import RepeatStopServer


class Server:
    """Records each request's priority and answers it with max_tokens tokens, the last turn's short of them."""

    def __init__(self, turn_tokens: int) -> None:
        self.turn_tokens, self.priorities = turn_tokens, []

    async def generate(self, *, prompt_ids, sampling_params, priority=0, **kwargs):
        self.priorities.append(priority)
        n = min(sampling_params["max_tokens"], self.turn_tokens - len(prompt_ids))
        return types.SimpleNamespace(
            token_ids=[ord("a")] * n,
            log_probs=None,
            num_preempted=0,
            stop_reason="completed",
            model_copy=lambda update: types.SimpleNamespace(**update),
        )


def test_every_request_of_a_trajectory_has_its_priority(monkeypatch):
    monkeypatch.setattr(repetition, "CHUNK_TOKENS", 100)
    server = Server(turn_tokens=250)
    tokenizer = types.SimpleNamespace(eos_token_id=0, pad_token_id=None, decode=lambda ids: "".join(map(chr, ids)))
    # TurboRUAAgentLoop's order: the repeat stop wraps the replicas' client, the priority wraps that
    client = PriorityClient(RepeatStopServer(server, tokenizer, repeats=12), priority=7)

    output = asyncio.run(client.generate(request_id="r", prompt_ids=[], sampling_params={"max_tokens": 1000}))

    assert len(output.token_ids) == 250 and server.priorities == [7, 7, 7]
    assert client.looped is False  # the wrapped client's own attributes show through
