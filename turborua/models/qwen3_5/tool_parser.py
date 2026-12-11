from turborua.agent_loop.tool_parser import JsonBlockToolParser
from verl.experimental.agent_loop.tool_parser import ToolParser


@ToolParser.register("qwen3_5")
class Qwen3_5ToolParser(JsonBlockToolParser):
    """TurboRUA's ```json answer as Qwen3.5 writes it (rollout.multi_turn.format=qwen3_5): after its last </think>."""

    THINK_END = "</think>"
