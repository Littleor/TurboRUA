import pytest

from turborua.agent_loop.degenerate import SYMBOL_WINDOW, degenerate, onset

REASONING = "The gripper is above the bowl at (325, 190) in the agentview; the plate is to its left. I move down 5 cm."


@pytest.mark.parametrize(
    "text",
    [
        REASONING + "\n</think>\n\n```json\n{}\n```",
        # an indented plan and an action's zero quantities are no garbage
        "Plan:\n" + "\n".join(f"        - step {i}: x {i}.0, y -{i}.0" for i in range(40)),
        '{"arm": {"x": 0, "y": 0, "z": 0, "roll": 0, "pitch": 0, "yaw": 0}, "gripper": {"width": 0}}',
        "[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]",
        # a long list of coordinates: few letters, many characters
        "Waypoints: " + ";".join(f"({50 - i * 1.3:.1f},{14 + i * 2.7:.1f},{16.9 + i * 0.1:.1f})" for i in range(30)),
        "Hmm!! Wait. Hmm!! " + REASONING * 20,
        # a Hmm!! now and then
        ("Hmm!! " + REASONING * 10 + " ") * 3,
        # what follows the reasoning is the answer's, not judged here
        REASONING + "</think>" + "?:" * 500,
    ],
)
def test_reasoning_is_not_degenerate(text):
    assert not degenerate(text)


@pytest.mark.parametrize(
    "text",
    [
        REASONING + " " + "?:*!?:" * 60,  # a run of symbols
        REASONING + "\n\n$$\n\n@@\n\n###\n\n" * 40,
        REASONING + " Hmm!! Hmm!! Hmm!!",  # a burst of Hmm!!
        REASONING + " " + "hmm: " * 20,  # a piece repeated over and over
        REASONING + " The gripper is holding the bowl." * 8,
        REASONING + " " + "2522352255502" * 30,  # runs of a few digits
        REASONING + " Gripper:" + "8525252.253522252.2.2532.2535342525223.25" * 10,
    ],
)
def test_garbage_is_degenerate(text):
    assert degenerate(text + "\n</think>\n\n```json\n{}\n```")


# twenty different sentences: no rule flags any of them
PLAN = "".join(f"Step {i}: the gripper moves to ({i}.5, {2 * i}.0, 15.0), above the bowl.\n" for i in range(20))


@pytest.mark.parametrize(
    "garbage",
    [
        "?:*!?:" * 60,
        "\n\n$$\n\n@@\n\n###\n\n" * 40,
        "Hmm!! Hmm!! Hmm!!",
        "hmm: " * 20,
        " The gripper is holding the bowl." * 8,
        "2522352255502" * 30,
        "Gripper:" + "8525252.253522252.2.2532.2535342525223.25" * 10,
        "~:~~~:~~:~~:-:~~:~:~:~:" * 20,
        "3333333333333333 33333 23. 1333.23333.23.0313.,3.2333s313313\n" * 6,
    ],
)
def test_the_garbage_starts_after_the_sound_reasoning_and_within_a_window_of_it(garbage):
    text = PLAN + garbage + "\n</think>\n\n```json\n{}\n```"

    start = onset(text)

    # all the garbage is from the start on, and at most a window of the sound reasoning with it
    assert len(PLAN) - SYMBOL_WINDOW <= start <= len(PLAN)
    assert not degenerate(text[:start]) and onset(text[:start]) is None


@pytest.mark.parametrize(
    "text",
    [
        PLAN,
        PLAN + "</think>" + "?:" * 500,
        "Waypoints: " + ";".join(f"({50 - i * 1.3:.1f},{14 + i * 2.7:.1f},{16.9 + i * 0.1:.1f})" for i in range(30)),
    ],
)
def test_sound_reasoning_has_no_start_of_garbage(text):
    assert onset(text) is None


def test_the_start_is_the_earliest_garbage_any_rule_flags():
    # a piece repeated, then a run of symbols: the repetition first
    text = PLAN + "hmm: " * 20 + PLAN + "?:*!?:" * 60

    assert len(PLAN) - SYMBOL_WINDOW <= onset(text) <= len(PLAN)
