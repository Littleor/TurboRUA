import argparse
import filecmp
import json
import os
import pkgutil
import re
import sys
from pathlib import Path
from unittest import mock

import pytest
from omegaconf import OmegaConf

from recipe_dry_run import RecipeDryRun, RecipeDump, RecipeLaunch
from repository import REPO
from verl.utils.dataset.rl_dataset import get_dataset_class

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="the recipes call GNU readlink")
LAUNCHES = RecipeDryRun.recipes(REPO)
ENTRY_MODULES = ("turborua.trainer.main", "turborua.eval.embodied")  # TurboRUA's Ray entry points, each with Hydra
CLASS_PATH = re.compile(r"(turborua|verl)(\.\w+)+")  # a module or a class of TurboRUA's or verl's, by dotted path
RUNTIME_ENV_KEY = "ray_kwargs.ray_init.runtime_env.env_vars"  # what a launch gives its Ray workers
TOOL_CONFIG_KEY = "actor_rollout_ref.rollout.multi_turn.tool_config_path"
EPISODE_FILE_KEYS = ("data.train_files", "data.val_files")
LAUNCH_VARIABLES = ("TURBORUA_LOG_DIR",)
FAMILY_VARIABLES = {
    "turborua.envs.libero.env.LiberoEnv": ("LIBERO_MESA_DIR", "LIBERO_PYTHON", "LIBERO_CONFIG_PATH"),
    "turborua.envs.libero_plus.env.LiberoPlusEnv": (
        "LIBERO_MESA_DIR",
        "LIBERO_PYTHON",
        "LIBERO_CONFIG_PATH",
        "MAGICK_HOME",
    ),
    "turborua.envs.libero_pro.env.LiberoProEnv": ("LIBERO_MESA_DIR", "LIBERO_PYTHON", "LIBERO_CONFIG_PATH"),
    "turborua.envs.robodojo.env.RoboDojoEnv": ("ROBODOJO_SERVER_N",),
    "turborua.envs.robolab.env.RoboLabEnv": ("ROBOLAB_SERVER_N",),
}
SIZE_KEYS = (
    "actor_rollout_ref.rollout.max_num_seqs",
    "actor_rollout_ref.rollout.agent.num_workers",
    "trainer.v1.sampler.max_inflight_sessions",
)
# default sizes: Stage 1 RL has 6 replicas x 16 sessions = 96; eval has 4 replicas x 32 sessions = 128
EXPECTED_SIZES = {
    "run_stage1": (32, 24, 96),
    "eval_libero": (64, 32, 128),
    "eval_libero_plus": (64, 32, 128),
    "eval_libero_pro": (64, 32, 128),
    "eval_robodojo": (64, 32, 128),
    "eval_robolab": (64, 32, 128),
}


class ComposedConfig:
    """The config a launch's entry point composes, as the tests read it."""

    def __init__(self, config: dict) -> None:
        self.config = config

    def value(self, key: str):
        """The value at a dotted key."""
        value = self.config
        for part in key.split("."):
            value = value[part]

        return value

    def named_paths(self) -> set[str]:
        """Every module or class of TurboRUA's or verl's the config names, as a value or as a key."""
        nodes, paths = [self.config], set()
        while nodes:
            node = nodes.pop()
            if isinstance(node, dict):
                nodes.extend([*node, *node.values()])
            elif isinstance(node, list):
                nodes.extend(node)
            elif isinstance(node, str) and CLASS_PATH.fullmatch(node):
                paths.add(node)

        return paths

    def tool_configs(self) -> list[dict]:
        """The configs of the launch's tools, read under the workers' environment alone."""
        with mock.patch.dict(os.environ, self.value(RUNTIME_ENV_KEY), clear=True):
            tools = OmegaConf.to_container(OmegaConf.load(self.value(TOOL_CONFIG_KEY)), resolve=True)["tools"]

        return [tool["config"] for tool in tools]

    def tool_env_classes(self) -> list[str]:
        """The env classes of the launch's tools."""
        return [config["env_class"] for config in self.tool_configs()]


@pytest.fixture(scope="module")
def dry_run(tmp_path_factory) -> RecipeDryRun:
    return RecipeDryRun(REPO, tmp_path_factory.mktemp("recipes"))


@pytest.fixture(scope="module", params=LAUNCHES, ids=lambda recipe: Path(recipe).stem)
def launch(request, dry_run) -> RecipeLaunch:
    return dry_run.run(request.param)


@pytest.fixture(scope="module")
def composed(launch) -> ComposedConfig:
    return ComposedConfig(launch.composed_config)


def test_a_recipe_launches_an_entry_point_and_gives_no_key_twice(launch):
    keys = launch.override_keys()

    assert launch.module in ENTRY_MODULES
    assert sorted(keys) == sorted(set(keys))


def test_the_overrides_of_a_recipe_compose_in_its_entry_point(launch):
    # an override that is no key of the entry point's config, or that adds a key it has, raises here
    assert launch.composed_config


def test_every_module_and_class_a_launch_names_can_be_imported(composed, monkeypatch):
    monkeypatch.chdir(REPO)
    worker_modules = composed.value(RUNTIME_ENV_KEY)["VERL_USE_EXTERNAL_MODULES"].split(",")

    for path in [*composed.named_paths(), *worker_modules]:
        pkgutil.resolve_name(path)
    dataset_class = get_dataset_class(OmegaConf.create(composed.value("data")))
    assert dataset_class.__name__ == composed.value("data.custom_cls.name")


def test_the_process_a_recipe_starts_has_a_gpu_machine_s_environment(launch, dry_run):
    assert launch.environment["TRITON_CACHE_DIR"] == str(dry_run.local_dir / "triton")
    assert launch.environment["CUDA_CACHE_PATH"] == str(dry_run.local_dir / "cuda")
    assert int(launch.environment["CUDA_CACHE_MAXSIZE"]) == 4 * 1024**3
    assert launch.environment["HF_HOME"] == str(dry_run.work_dir / "cache" / "hf")


def test_the_workers_of_a_launch_get_every_variable_its_tools_read(composed):
    runtime_environment = composed.value(RUNTIME_ENV_KEY)
    env_classes = composed.tool_env_classes()
    read_variables = {
        *LAUNCH_VARIABLES,
        *(variable for env_class in env_classes for variable in FAMILY_VARIABLES[env_class]),
    }

    assert all(isinstance(value, str) for value in runtime_environment.values())
    assert read_variables <= runtime_environment.keys()


def test_the_workers_of_a_launch_encode_on_the_calling_thread(composed):
    assert composed.value(RUNTIME_ENV_KEY)["TOKENIZERS_PARALLELISM"] == "false"


def test_the_sizes_of_a_launch_are_those_the_recipes_own_arithmetic_gave(composed):
    run = composed.value("trainer.experiment_name")
    assert tuple(composed.value(key) for key in SIZE_KEYS) == EXPECTED_SIZES[run]


def test_the_episodes_of_a_launch_are_files_of_the_tree_each_played_by_one_of_its_tools(composed):
    env_classes = composed.tool_env_classes()
    episode_files = [file for key in EPISODE_FILE_KEYS for file in composed.value(key)]

    assert episode_files
    assert {json.loads(Path(file).read_text())["env_class"] for file in episode_files} <= set(env_classes)


def test_two_dumps_of_a_recipe_are_the_same_files(tmp_path):
    recipe = LAUNCHES[0]
    for name in ("first", "second"):
        RecipeDump(argparse.Namespace(root=str(REPO), out=str(tmp_path / name), recipe=[recipe])).run()

    directory = Path(recipe).stem
    files = sorted(path.name for path in (tmp_path / "first" / directory).iterdir())
    _, mismatched_files, missing_files = filecmp.cmpfiles(
        tmp_path / "first" / directory, tmp_path / "second" / directory, files, shallow=False
    )
    assert files == ["config.txt", "environment.txt", "overrides.txt", "panel.txt"]
    assert (mismatched_files, missing_files) == ([], [])


def test_stage1_rl_recipe_matches_expected_algorithm_and_kl_settings(tmp_path):
    launch = RecipeDryRun(REPO, tmp_path).run("examples/rl/run_stage1.sh")
    config = launch.composed_config
    actor = config["actor_rollout_ref"]["actor"]
    algorithm = config["algorithm"]
    env_vars = config["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]

    assert launch.module == "turborua.trainer.main"
    assert algorithm["adv_estimator"] == "grpo_progress"
    assert algorithm["efficiency_beta"] == 0.5
    assert algorithm["efficiency_gap_fraction"] == 0.49
    assert algorithm["efficiency_slots_per_eight"] == 2
    assert algorithm["norm_adv_by_std_in_grpo"] is False
    assert algorithm["failure_prefix_floor"] is True
    assert actor["use_kl_loss"] is True
    assert actor["kl_loss_coef"] == 0.01
    assert actor["kl_loss_type"] == "low_var_kl"
    assert actor["loss_agg_mode"] == "seq-mean-token-mean"
    assert config["actor_rollout_ref"]["ref"]["fsdp_config"]["param_offload"] is True
    assert env_vars["TURBORUA_PROCESS_REWARD"] == "1"
    assert env_vars["TURBORUA_EFFICIENCY"] == "1"
    assert env_vars["TURBORUA_FAILED_TURN_PENALTY"] == "1"
    assert env_vars["TURBORUA_TURN_TOKENS"] == "40000"


def test_evaluation_keeps_user_episode_and_session_overrides(tmp_path):
    launch = RecipeDryRun(REPO, tmp_path).run(
        "examples/eval/eval_libero.sh",
        {"SESSIONS_PER_REPLICA": "2", "MAX_RESPONSE": "8000", "EPISODES": "/smoke.json"},
    )
    config = launch.composed_config
    env_vars = config["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]

    assert config["data"]["train_files"] == ["/smoke.json"]
    assert config["actor_rollout_ref"]["rollout"]["max_model_len"] == 12096
    assert config["trainer"]["v1"]["sampler"]["max_inflight_sessions"] == 8
    assert env_vars["TURBORUA_PROCESS_REWARD"] == "0"
    assert (env_vars["TURBORUA_REPEAT_STOP"], env_vars["TURBORUA_TURN_TOKENS"]) == ("12", "64000")
    assert (env_vars["TURBORUA_SEED"], config["data"]["seed"]) == ("64", 64)
    assert not any(key.startswith("actor_rollout_ref.actor.") for key in launch.override_keys())
    assert config["actor_rollout_ref"]["rollout"]["custom"]["lmcache"]["enable"] is False
    assert not any(key.startswith("TURBORUA_CONTEXT_") for key in env_vars)


def test_evaluation_forwards_sliding_context_window_variables_when_set(tmp_path):
    launch = RecipeDryRun(REPO, tmp_path).run(
        "examples/eval/eval_libero.sh",
        {
            "CONTEXT_KEEP_FIRST": "1",
            "CONTEXT_KEEP_RECENT": "6",
            "CONTEXT_COMPACT_EVICTED": "1",
            "CONTEXT_COMPACT_KEEP_IMAGES": "1",
            "CONTEXT_TRIGGER_TOKENS": "12000",
            "CONTEXT_TRIGGER_TURNS": "10",
            "CONTEXT_MAX_MILESTONES": "3",
            "CONTEXT_TYPED_MILESTONES": "1",
        },
    )
    env_vars = launch.composed_config["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]

    assert env_vars["TURBORUA_CONTEXT_KEEP_FIRST"] == "1"
    assert env_vars["TURBORUA_CONTEXT_KEEP_RECENT"] == "6"
    assert env_vars["TURBORUA_CONTEXT_COMPACT_EVICTED"] == "1"
    assert env_vars["TURBORUA_CONTEXT_COMPACT_KEEP_IMAGES"] == "1"
    assert env_vars["TURBORUA_CONTEXT_TRIGGER_TOKENS"] == "12000"
    assert env_vars["TURBORUA_CONTEXT_TRIGGER_TURNS"] == "10"
    assert env_vars["TURBORUA_CONTEXT_MAX_MILESTONES"] == "3"
    assert env_vars["TURBORUA_CONTEXT_TYPED_MILESTONES"] == "1"


def test_optional_lmcache_is_disabled_by_default(tmp_path):
    launch = RecipeDryRun(REPO, tmp_path).run("examples/rl/run_stage1.sh")
    config = launch.composed_config

    assert config["actor_rollout_ref"]["rollout"]["custom"]["lmcache"]["enable"] is False
    assert "trial_sampler" not in config["data"]
