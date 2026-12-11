import inspect
import json
import pkgutil
from pathlib import Path

import pytest
import yaml
from omegaconf import OmegaConf

from repository import REPO
from turborua.agent_loop.dataset import EpisodeDataset
from turborua.sim.env import BaseEnv
from verl.experimental.agent_loop.agent_loop import AgentLoopBase
from verl.tools.base_tool import BaseTool

ENVS = REPO / "turborua" / "envs"
FAMILIES = sorted(path.parent for path in ENVS.glob("*/env.py"))  # a family: a directory with its env class
# the tool config of each family, and any recipes' own
TOOL_CONFIGS = sorted([*ENVS.glob("*/configs/tool_config.yaml"), *REPO.glob("examples/**/*_tool_config.yaml")])
# the families' episode files: the JSON files of their configs that name an env class
EPISODE_FILES = sorted(path for path in ENVS.glob("*/configs/*.json") if '"env_class"' in path.read_text())
AGENT_LOOP_CONFIG = REPO / "turborua" / "agent_loop" / "config.yaml"
BASE_CONFIG = REPO / "turborua" / "configs" / "base.yaml"


class ShippedConfigs:
    """What the tests read of the tool configs and the episode files."""

    @staticmethod
    def tools(tool_config: Path) -> list[dict]:
        """A tool config's tools, its environment variables unresolved: the classes it names are none of them."""
        return OmegaConf.to_container(OmegaConf.load(tool_config), resolve=False)["tools"]

    @classmethod
    def tool_env_classes(cls) -> set[str]:
        """The env classes the tool configs name, by their paths."""
        return {tool["config"]["env_class"] for tool_config in TOOL_CONFIGS for tool in cls.tools(tool_config)}

    @staticmethod
    def episodes(episode_file: Path) -> list[dict]:
        """The env args of every episode of a file, as the dataset makes its rows of them."""
        dataset = object.__new__(EpisodeDataset)
        dataset.data_files, dataset.max_samples = [str(episode_file)], -1

        dataset._read_files_and_tokenize()

        return [json.loads(row["extra_info"]["env"]) for row in dataset.dataframe]


def test_every_family_ships_its_tool_config_and_an_episode_file():
    assert FAMILIES
    for family in FAMILIES:
        assert family / "configs" / "tool_config.yaml" in TOOL_CONFIGS
        assert [episode_file for episode_file in EPISODE_FILES if episode_file.parents[1] == family]


@pytest.mark.parametrize("tool_config", TOOL_CONFIGS, ids=lambda path: str(path.relative_to(REPO)))
def test_a_tool_config_names_a_tool_and_the_env_class_of_a_family(tool_config):
    tools = ShippedConfigs.tools(tool_config)

    assert tools
    for tool in tools:
        env_class = pkgutil.resolve_name(tool["config"]["env_class"])
        assert issubclass(pkgutil.resolve_name(tool["class_name"]), BaseTool)
        assert issubclass(env_class, BaseEnv)
        # its kind's client, which the tool makes by this path
        pkgutil.resolve_name(env_class.CLIENT_CLASS_PATH)


@pytest.mark.parametrize("episode_file", EPISODE_FILES, ids=lambda path: str(path.relative_to(ENVS)))
def test_every_episode_of_a_file_is_arguments_of_its_env_class_which_a_tool_config_names(episode_file):
    env_class_path = json.loads(episode_file.read_text())["env_class"]
    env_class = pkgutil.resolve_name(env_class_path)
    constructor = inspect.signature(env_class.__init__)

    episodes = ShippedConfigs.episodes(episode_file)

    assert env_class_path in ShippedConfigs.tool_env_classes()
    assert episodes
    for env_args in episodes:
        # as the simulator process calls it, without the simulator: the arguments are the constructor's own
        constructor.bind(None, **env_args)
        assert isinstance(env_class.task_name(env_args), str)


def test_the_agent_loop_config_holds_the_loop_the_trainer_config_names():
    loops = yaml.safe_load(AGENT_LOOP_CONFIG.read_text())
    agent = yaml.safe_load(BASE_CONFIG.read_text())["actor_rollout_ref"]["rollout"]["agent"]

    assert all(issubclass(pkgutil.resolve_name(loop["_target_"]), AgentLoopBase) for loop in loops)
    assert agent["default_agent_loop"] in [loop["name"] for loop in loops]
    # by a path from the repository, a recipe's working directory
    assert REPO / agent["agent_loop_config_path"] == AGENT_LOOP_CONFIG
