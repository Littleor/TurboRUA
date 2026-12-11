import subprocess

import pytest

from repository import REPO

MODEL_FILE = REPO / "examples/models/qwen3_5_4b.sh"
# what a recipe sets before it sources the file
SETTINGS = "MODEL=/model RUN=/run MAX_MODEL_LEN=164096"


def sourced(command: str, settings: str = "") -> subprocess.CompletedProcess:
    script = f"set -euo pipefail; {SETTINGS} {settings}; source {MODEL_FILE}; {command}"
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True)


@pytest.mark.parametrize(("size", "tokens"), [("512 512", "256"), ("640 480", "300"), ("640 360", "220")])
def test_an_image_is_its_sides_in_whole_tokens(size, tokens):
    assert sourced(f"model_image_tokens {size}").stdout.strip() == tokens


def test_default_sizes_match_qwen3_5_4b():
    assert sourced('echo "$GPUS_PER_NODE $TP $SESSIONS_PER_REPLICA"').stdout.strip() == "4 1 32"


def test_a_size_the_recipe_set_wins():
    process = sourced('echo "$TP $SESSIONS_PER_REPLICA"', "TP=2 SESSIONS_PER_REPLICA=16")

    assert process.stdout.strip() == "2 16"


def test_every_argument_array_is_filled_and_no_key_comes_twice():
    command = 'printf "%s\\n" "${MODEL_ARGS[@]}" "${MODEL_ROLLOUT_ARGS[@]}" "${MODEL_TRAINING_ARGS[@]}"'
    arguments = sourced(command).stdout.splitlines()
    keys = [argument.split("=", 1)[0].lstrip("+") for argument in arguments]
    arrays = ("MODEL_ARGS", "MODEL_ROLLOUT_ARGS", "MODEL_TRAINING_ARGS")
    counts = sourced("echo " + " ".join(f"${{#{array}[@]}}" for array in arrays)).stdout.split()

    assert "actor_rollout_ref.model.path=/model" in arguments
    assert len(keys) == len(set(keys))
    assert len(counts) == len(arrays) and "0" not in counts
