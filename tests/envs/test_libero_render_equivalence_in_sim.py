"""Differential check against the original reset/render path, in real CPU simulators."""

import os
import pickle
from pathlib import Path

import numpy as np
import pytest

from turborua.envs.libero.env import LiberoEnv
from turborua.envs.libero.milestones import Milestones
from turborua.sim.schemas import ServerContext

pytestmark = pytest.mark.skipif(
    not {"LIBERO_PYTHON", "LIBERO_MESA_DIR"} <= os.environ.keys(),
    reason="needs the LIBERO simulator environment",
)


class ObservedLiberoEnv(LiberoEnv):
    KEPT_SCENE_N = 0

    def _close_scene(self):
        if self.scene is not None:
            data = self.scene.sim.data
            self.physics = {
                key: np.asarray(getattr(data, key)).copy()
                for key in ("qpos", "qvel", "qacc", "qacc_warmstart", "ctrl", "act")
            }
            self.physics["time"] = float(data.time)
            self.physics["numpy_rng"] = np.random.get_state()
        super()._close_scene()

    def rollout(self, history, action):
        result = super().rollout(history, action)
        result["physics"] = self.physics
        return result


class OriginalRenderEnv(ObservedLiberoEnv):
    def _open_scene(self, render_initial=True):
        """The pre-optimization path: render setup/reset and every initial observation."""
        self._close_scene()
        bddl_file = self._benchmark().get_task_bddl_file_path(self.task_id)
        with self._permissive_torch_load():
            init_state = self._benchmark().get_task_init_states(self.task_id)[self.trial_id]
        self.scene = self._scene_cls(
            bddl_file_name=bddl_file,
            camera_heights=self.FRAME_SIZE,
            camera_widths=self.FRAME_SIZE,
            hard_reset=False,
        )
        self.scene.seed(self.SEED)
        self.scene.reset()
        self.scene.set_init_state(init_state)
        for _ in range(self.STABILIZATION_STEP_N - 1):
            self._step(self.STABILIZATION_ACTION)
        self.milestones = Milestones(self.scene.env)
        observation, _, _, _ = self.scene.step(self.STABILIZATION_ACTION)
        return observation


@pytest.fixture(scope="module")
def simulators(tmp_path_factory):
    processes = []
    for cls in (OriginalRenderEnv, ObservedLiberoEnv):
        [process], _ = cls.setup_env(ServerContext({}, tmp_path_factory.mktemp(cls.__name__), [], print))
        process.variables["PYTHONPATH"] = f"{Path(__file__).parent}:{process.variables['PYTHONPATH']}"
        process.start()
        processes.append(process)
        assert process.wait_ready(LiberoEnv.START_TIMEOUT_S)
    yield processes
    for process in processes:
        process.close()
        process.wait_or_kill(10)


def assert_identical(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_identical(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            assert_identical(left, right)
    elif isinstance(expected, np.ndarray) or hasattr(expected, "__array_interface__"):
        actual_array, expected_array = np.asarray(actual), np.asarray(expected)
        np.testing.assert_array_equal(actual_array, expected_array)
        assert actual_array.dtype == expected_array.dtype
        assert actual_array.tobytes() == expected_array.tobytes()
    else:
        assert actual == expected


@pytest.mark.parametrize("suite", ["libero_goal", "libero_spatial", "libero_object", "libero_10"])
@pytest.mark.parametrize(("task_id", "trial_id"), [(0, 0), (5, 40)])
def test_skipped_frames_preserve_pixels_dynamics_rewards_and_rng(simulators, suite, task_id, trial_id):
    env_args = {"suite": suite, "task_id": task_id, "trial_id": trial_id}
    zero = {"arm": dict.fromkeys(("x", "y", "z", "roll", "pitch", "yaw"), 0.0), "gripper": {"width": 0.0}}
    history = []
    for action in (None, zero, {"arm": {**zero["arm"], "x": 2.0}, "gripper": {"width": -1.0}}):
        request = {"env_args": env_args, "history": history, "action": action}
        results = [pickle.loads(p.call(request, LiberoEnv.ROLLOUT_TIMEOUT_S)) for p in simulators]
        for result in results:
            assert "error" not in result, result.get("error")
        assert_identical(results[1], results[0])
        history.extend(results[0]["actions"])

    # Preserve the original boundary behavior: a motion may return "reached" on
    # the last step; the following call then observes the exhausted episode budget.
    history = [LiberoEnv.STABILIZATION_ACTION.tolist()] * (LiberoEnv.MAX_STEP_N_BY_SUITE[suite] - 1)
    request = {"env_args": env_args, "history": history, "action": zero}
    results = [pickle.loads(p.call(request, LiberoEnv.ROLLOUT_TIMEOUT_S)) for p in simulators]
    for result in results:
        assert "error" not in result, result.get("error")
    assert_identical(results[1], results[0])
    history.extend(results[0]["actions"])
    assert len(history) == LiberoEnv.MAX_STEP_N_BY_SUITE[suite]
    results = [pickle.loads(p.call(request, LiberoEnv.ROLLOUT_TIMEOUT_S)) for p in simulators]
    for result in results:
        assert "error" not in result, result.get("error")
        assert result["done"] and result["images"] is None
    assert_identical(results[1], results[0])
