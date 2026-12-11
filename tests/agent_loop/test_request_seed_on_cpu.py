import asyncio
import types

from turborua.agent_loop import repetition
from turborua.agent_loop.agent_loop import SeedClient
from turborua.agent_loop.repetition import RepeatStopServer


class Server:
    """Records each request's seed and answers it with max_tokens tokens, the last turn's short of them."""

    def __init__(self, turn_tokens: int) -> None:
        self.turn_tokens, self.seeds = turn_tokens, []

    async def generate(self, *, prompt_ids, sampling_params, **kwargs):
        self.seeds.append(sampling_params["seed"])
        n = min(sampling_params["max_tokens"], self.turn_tokens - len(prompt_ids))
        return types.SimpleNamespace(
            token_ids=[ord("a")] * n,
            log_probs=None,
            num_preempted=0,
            stop_reason="completed",
            model_copy=lambda update: types.SimpleNamespace(**update),
        )


def seeds(key: str) -> list[int]:
    server = Server(turn_tokens=250)
    tokenizer = types.SimpleNamespace(eos_token_id=0, pad_token_id=None, decode=lambda ids: "".join(map(chr, ids)))
    # TurboRUAAgentLoop's order: the seed wraps the replicas' client, the repeat stop wraps that
    client = RepeatStopServer(SeedClient(server, key), tokenizer, repeats=12)
    asyncio.run(client.generate(request_id="r", prompt_ids=[], sampling_params={"max_tokens": 1000}))
    return server.seeds


def test_each_request_of_a_trajectory_has_a_seed_of_its_own_that_a_rerun_repeats(monkeypatch):
    monkeypatch.setattr(repetition, "CHUNK_TOKENS", 100)

    first = seeds('64:{"task_id": 1}:0')

    assert len(first) == 3 and len(set(first)) == 3  # the turn's three requests
    assert all(0 <= seed < 2**63 for seed in first)
    assert seeds('64:{"task_id": 1}:0') == first
    # another session of the group, another episode or another run's seed samples other numbers
    for key in ('64:{"task_id": 1}:1', '64:{"task_id": 2}:0', '65:{"task_id": 1}:0'):
        assert not set(seeds(key)) & set(first)
