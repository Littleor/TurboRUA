from __future__ import annotations

# NVIDIA GL shader cache path, set before libGL loads (before mujoco / OpenGL / robosuite / libero are imported): the
# default ~/.cache/nvidia/GLCache on the network file system makes the driver hang in the cache lookup inside
# mujoco.MjrContext; a local per-uid directory also avoids collisions between users.
import os

os.environ.setdefault("__GL_SHADER_DISK_CACHE_PATH", f"/tmp/nvidia-glcache-{os.getuid()}")

import copy
import functools
import logging
import re
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from turborua.envs.libero.controller import MotionController
from turborua.envs.libero.milestones import Milestones
from turborua.sim.env import StatelessEnv
from turborua.sim.process import SimulatorProcess
from turborua.sim.schemas import EnvResult, ServerContext

# LIBERO, robosuite and mujoco are imported inside the methods: they exist only in the simulator's Python (the verl side
# imports it for setup_env and CAMERAS), and mujoco and robosuite only after _bind_rendering chose the GL device

logger = logging.getLogger(__name__)


class LiberoEnv(StatelessEnv):
    """The env class of the LIBERO environment family: a call replays the episode's native actions (LIBERO's 20 Hz OSC
    deltas) and has a MotionController carry out one action of the protocol."""

    ACTION_DIM = 7  # LIBERO's native action: end-effector deltas (xyz, axis-angle) + gripper
    FRAME_SIZE = 512  # square frames, pixels
    # the side an instruction names -> the side the rotated frames show it on
    MIRRORED_SIDE_BY_SIDE = {"left": "right", "right": "left"}
    # the native actions an episode of each suite may take
    MAX_STEP_N_BY_SUITE = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
    SEED = 7  # the LIBERO evaluation's seed
    TRIALS_PER_TASK = 50  # LIBERO's initial states per task
    STABILIZATION_STEP_N = 10  # no-op steps after the reset while the objects settle (the LIBERO evaluation's wait)
    STABILIZATION_ACTION = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])  # no motion, the gripper open
    RENDER_THREAD_N = 4  # llvmpipe threads per simulator process
    # one BLAS/OpenMP thread per process: a rollout machine runs many servers, and more threads would oversubscribe its
    # cores
    SINGLE_THREAD_VARIABLES = {
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    # the protocol's cameras -> LIBERO's observation keys
    OBSERVATION_KEY_BY_CAMERA = {"agentview": "agentview_image", "wrist": "robot0_eye_in_hand_image"}
    # the Ray resource a rollout machine offers per CPU slot of a server (scripts/start_ray_node.sh)
    SLOT_RESOURCE = "libero"
    # a server: one simulator process on one of those slots
    SERVER_RESOURCES = {"num_cpus": 1, "resources": {SLOT_RESOURCE: 1}}
    START_TIMEOUT_S = 600.0  # importing LIBERO/mujoco in the simulator process from a cold file cache
    # the family's conversation (EnvironmentTool)
    SCHEMA = MotionController.SCHEMA
    CAMERAS = ("agentview", "wrist")  # the frames of an observation, in this order
    # a result's share of the task's milestones met (Milestones.progress) after the call, which the call log keeps
    LOG_KEYS = ("progress", "continued")  # and whether the call continued a kept scene instead of replaying
    ENVIRONMENT_PROMPT = Path(__file__).with_name("environment_prompt.md").read_text().strip()
    # beyond this the simulator process is hung, even in a replay of the longest episode (520 steps)
    ROLLOUT_TIMEOUT_S = 180.0

    # scenes a process keeps after their calls, for the next call of their episode to continue instead of replaying
    # (0: every call replays; the process's least recently kept is closed beyond it). A continued scene is bit for bit
    # the replay's; it is found again when the episode's calls return to its server (StatelessClient): one per process
    KEPT_SCENE_N = int(os.environ.get("LIBERO_KEPT_SCENES", "1"))
    # what an observable keeps of its sampling, which rendering the frames between two calls must leave as it was
    OBSERVABLE_SAMPLING_KEYS = ("_time_since_last_sample", "_current_delay", "_current_observed_value", "_sampled")
    _kept: OrderedDict = OrderedDict()  # process-wide: id -> (episode args, native actions run, scene, milestones, obs)

    # LIBERO benchmark object per suite (instruction, bddl file, init states), process-wide
    _benchmark_by_suite: dict[str, Any] = {}

    def __init__(
        self,
        suite: str,
        task_id: int,
        trial_id: int,
        instruction: str | None = None,
        paraphrase: str | None = None,
        variant: int | None = None,
    ) -> None:
        """``instruction``: given as is in place of the task's (LIBERO-Para's paraphrases, which name no side: their
        "left" and "right" are "left out" and "right now"); ``paraphrase`` and ``variant`` only label such an episode,
        its LIBERO-Para category and its ver there."""
        if suite not in self.MAX_STEP_N_BY_SUITE:
            raise ValueError(f"unknown suite {suite!r}; known: {sorted(self.MAX_STEP_N_BY_SUITE)}")
        assert 0 <= int(trial_id) < self.TRIALS_PER_TASK, (
            f"trial {trial_id} out of range (0..{self.TRIALS_PER_TASK - 1})"
        )

        self.suite = suite
        self.task_id = int(task_id)
        self.trial_id = int(trial_id)
        self.instruction = instruction

        self.scene: Any = None  # the OffScreenRenderEnv of the current call
        self.milestones: Milestones | None = None  # the current call's, made at the episode's initial state
        self._render_cache: dict[tuple, Any] = {}

        self._scene_cls = self._bind_rendering()

    @classmethod
    def server_n(cls, config: dict[str, Any], cluster_resources: dict[str, float]) -> int:
        """Returns one server per slot the cluster's rollout machines offer."""
        slot_n = int(cluster_resources.get(cls.SLOT_RESOURCE, 0))
        if slot_n == 0:
            raise RuntimeError(
                f"no machine of the Ray cluster offers the resource {cls.SLOT_RESOURCE}: scripts/start_ray_node.sh "
                "gives a rollout machine LIBERO_SERVERS_PER_NODE of it, a server each"
            )

        return slot_n

    @classmethod
    def setup_env(cls, context: ServerContext) -> tuple[list[SimulatorProcess], int]:
        """Sets up the server's one simulator process: the LIBERO simulator environment's Python (LIBERO_PYTHON) runs it
        from this repository with the machine's variables, one BLAS thread and Mesa's software rendering
        (LIBERO_MESA_DIR)."""
        mesa_dir = os.environ["LIBERO_MESA_DIR"]
        variables = {
            **os.environ,
            **cls.SINGLE_THREAD_VARIABLES,
            # Mesa's EGL vendor and DRI drivers, its software device, llvmpipe with RENDER_THREAD_N threads, no CUDA
            "LD_LIBRARY_PATH": f"{mesa_dir}/lib"
            + (os.pathsep + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else ""),
            "__EGL_VENDOR_LIBRARY_FILENAMES": f"{mesa_dir}/share/glvnd/egl_vendor.d/50_mesa.json",
            "LIBGL_DRIVERS_PATH": f"{mesa_dir}/lib/dri",
            "GALLIUM_DRIVER": "llvmpipe",
            "LIBGL_ALWAYS_SOFTWARE": "1",  # without it Mesa refuses to initialize the display
            "LP_NUM_THREADS": str(cls.RENDER_THREAD_N),
            "XDG_RUNTIME_DIR": os.path.join(os.environ.get("TMPDIR", "/tmp"), f"xdg_{os.environ['USER']}"),
            "CUDA_VISIBLE_DEVICES": "",
        }

        process = SimulatorProcess(
            "sim", cls, os.environ["LIBERO_PYTHON"], [], variables, SimulatorProcess.REPO_ROOT, context.log_dir
        )

        return [process], 1

    @classmethod
    def task_name(cls, env_args: dict[str, Any]) -> str:
        return f"{env_args['suite']}/task_{env_args['task_id']}"

    def rollout(self, history: list[list[float]], action: dict[str, Any] | None) -> EnvResult:
        """Replays ``history`` (native actions) unrendered from the episode's initial state and carries out ``action``
        (None: the initial observation) within the suite's step budget. A scene this process kept that executed exactly
        ``history`` continues instead of the replay (LIBERO_KEPT_SCENES)."""
        max_step_n = self.MAX_STEP_N_BY_SUITE[self.suite]
        history = np.asarray(history, dtype=np.float64).reshape(-1, self.ACTION_DIM)
        if len(history) > max_step_n:
            raise ValueError(f"{len(history)} history actions exceed the {self.suite} budget of {max_step_n} steps")

        kept = self._take_kept(history)
        try:
            if kept is not None:
                self.scene, self.milestones, observation = kept
            else:
                observation = self._open_scene(render_initial=not len(history) and action is None)

                for native_action in history:  # as executed: no discretization of the gripper (0 holds it)
                    observation = self._step(native_action)

            actions: list[list[float]] = []
            rewards: list[float] = []
            outcome = None
            done = len(history) >= max_step_n  # nothing left to execute: the budget is already spent
            if action is not None and not done:
                with self._no_render():  # the controller steps the scene and reads only proprioception
                    observation, actions, rewards, done, outcome = MotionController(
                        self.scene, observation, action
                    ).move(max_step_n - len(history))

            result: EnvResult = {
                "images": None,  # the frames come below, while the episode goes on
                "state": MotionController.state(self.scene, observation),
                "actions": actions,
                "rewards": rewards,
                "done": done,
                "executed": len(actions),
                "outcome": outcome,  # reached | stopped | done | budget | timeout
                "instruction": self.instruction
                or re.sub(
                    r"\b(left|right)\b",
                    lambda match: self.MIRRORED_SIDE_BY_SIDE[match.group(1)],
                    str(self._benchmark().get_task(self.task_id).language),
                ),
                "progress": self.milestones.progress(),
                "continued": kept is not None,
            }
            if os.environ.get("TURBORUA_EFFICIENCY") == "1":
                result["milestone_stages"] = self.milestones.stages()
            ran = np.concatenate([history, np.asarray(actions, dtype=np.float64).reshape(-1, self.ACTION_DIM)])
            continued = copy.deepcopy(observation)  # what the next call continues from, as a replay would reach it
            if not done:
                if kept is not None or len(history) or actions:  # the reset rendered its last step, the rest nothing
                    observation = self._render_observation()

                # each camera's RGB frame, rotated 180 degrees
                result["images"] = [
                    Image.fromarray(
                        np.ascontiguousarray(
                            observation[self.OBSERVATION_KEY_BY_CAMERA[camera]][::-1, ::-1], dtype=np.uint8
                        )
                    )
                    for camera in self.CAMERAS
                ]
            if not done:
                self._keep(ran, continued)
        finally:
            self._close_scene()  # drop the EGL renderer and the MuJoCo scene (one kept is no longer self.scene)

        return result

    def _render_observation(self) -> dict[str, np.ndarray]:
        """The scene's observation with fresh frames, rendered in the scene's own GL context (the process's other scenes
        made theirs current); the observables are left as they were, so that the scene goes on as a replay would."""
        env = self.scene.env
        self.scene.sim._render_context_offscreen.gl_ctx.make_current()
        sampling = {
            name: {key: copy.deepcopy(getattr(observable, key)) for key in self.OBSERVABLE_SAMPLING_KEYS}
            for name, observable in env._observables.items()
        }
        obs_cache = copy.deepcopy(env._obs_cache)
        observation = {key: np.copy(value) for key, value in env._get_observations(force_update=True).items()}
        for name, observable in env._observables.items():
            for key, value in sampling[name].items():
                setattr(observable, key, value)
        env._obs_cache = obs_cache

        return observation

    def _take_kept(self, history: np.ndarray) -> tuple[Any, Milestones, dict[str, np.ndarray]] | None:
        """Takes out the kept scene of this episode's args that executed exactly ``history``, if any."""
        for key, (env_key, ran, scene, milestones, observation) in LiberoEnv._kept.items():
            if env_key == self._env_key() and len(ran) == len(history) and np.array_equal(ran, history):
                del LiberoEnv._kept[key]
                return scene, milestones, observation
        while LiberoEnv._kept:  # none continues: the scene this call builds is the process's only one
            _, (_, _, scene, _, _) = LiberoEnv._kept.popitem()
            scene.close()

        return None

    def _keep(self, ran: np.ndarray, observation: dict[str, np.ndarray]) -> None:
        """Keeps the scene (which executed ``ran`` and reached ``observation``) for a call that continues it, and closes
        the least recently kept beyond KEPT_SCENE_N."""
        if self.KEPT_SCENE_N == 0:
            return
        LiberoEnv._kept[id(self.scene)] = (self._env_key(), ran, self.scene, self.milestones, observation)
        self.scene = self.milestones = None
        while len(LiberoEnv._kept) > self.KEPT_SCENE_N:
            _, (_, _, scene, _, _) = LiberoEnv._kept.popitem(last=False)
            scene.close()

    def _env_key(self) -> tuple:
        return self.suite, self.task_id, self.trial_id

    def _bind_rendering(self):
        """Binds this process's GL backend (Mesa's EGL software device), then imports the simulator packages."""
        # EGL is only the headless way to get a GL context; the device behind it is Mesa's software device (llvmpipe,
        # CPU): setup_env points EGL at the Mesa prefix and hides every GPU. MuJoCo binds its EGL display and robosuite
        # its GL binding at import time, so the device is chosen first.
        os.environ["MUJOCO_GL"] = "egl"
        os.environ["EGL_PLATFORM"] = "device"
        os.environ["PYOPENGL_PLATFORM"] = "egl"
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        # setup_env names the directory: Mesa creates its anonymous memory files there
        os.makedirs(os.environ["XDG_RUNTIME_DIR"], exist_ok=True)
        # with Mesa's vendor file the EGL device list holds only its software device
        os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"

        import mujoco  # noqa: F401  (initializes the EGL display on the software device)
        import robosuite.utils.binding_utils  # noqa: F401  (binds robosuite's renderer to that display)
        from libero.libero.envs import OffScreenRenderEnv

        return OffScreenRenderEnv

    @contextmanager
    def _skip_setup_rendering(self):
        """Skip discarded setup frames and allocate the final framebuffer size only once.

        A simulator process executes one call at a time. Restore both bindings before
        rendering the observation that reaches the model, including on setup failure.
        """
        import robosuite.environments.base as base
        from robosuite.utils.binding_utils import MjSim

        render, context = MjSim.render, base.MjRenderContextOffscreen

        def render_stub(sim, *args, **kwargs):
            return self._noop_render(*args, **kwargs)

        def sized_context(sim, *args, **kwargs):
            sim.model.vis.global_.offwidth = max(sim.model.vis.global_.offwidth, self.FRAME_SIZE)
            sim.model.vis.global_.offheight = max(sim.model.vis.global_.offheight, self.FRAME_SIZE)
            return context(sim, *args, **kwargs)

        MjSim.render, base.MjRenderContextOffscreen = render_stub, sized_context
        try:
            yield
        finally:
            MjSim.render, base.MjRenderContextOffscreen = render, context

    def _open_scene(self, render_initial: bool = True) -> dict[str, np.ndarray]:
        """Reset a fresh scene to the trial and stabilize it. Render the last frame only when it is the requested
        observation; replay/action calls render their final observation in ``rollout`` instead."""
        self._close_scene()

        bddl_file = self._benchmark().get_task_bddl_file_path(self.task_id)
        stabilization_action = self.STABILIZATION_ACTION.copy()
        with self._permissive_torch_load():  # LIBERO's init-state files predate torch.load's weights_only default
            init_state = self._benchmark().get_task_init_states(self.task_id)[self.trial_id]

        # LIBERO renders every camera at one resolution (OffScreenRenderEnv takes a single camera_heights/widths)
        with self._skip_setup_rendering():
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
                self.scene.step(stabilization_action)
            # the trial's initial state, settled
            self.milestones = Milestones(self.scene.env)
            if not render_initial:
                # A replay/action will replace this frame, or finish without an image.
                observation, _, _, _ = self.scene.step(stabilization_action)
                return observation

        # Only an initial observation exposes the last stabilization frame.
        observation, _, _, _ = self.scene.step(stabilization_action)

        return observation

    @staticmethod
    @contextmanager
    def _permissive_torch_load():
        """Lets ``torch.load`` deserialize numpy arrays inside (LIBERO's init-state files predate ``weights_only``)."""
        torch_load = torch.load

        @functools.wraps(torch_load)
        def permissive_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return torch_load(*args, **kwargs)

        torch.load = permissive_load

        try:
            yield
        finally:
            torch.load = torch_load

    def _step(self, native_action: np.ndarray) -> dict[str, np.ndarray]:
        """One native action without rendering; the observation's proprioception is current, its frames are not."""
        with self._no_render():
            observation, _, _, _ = self.scene.step(native_action)

        return observation

    def _close_scene(self) -> None:
        if self.scene is not None:
            self.scene.close()
            self.scene = None
            self.milestones = None

    @contextmanager
    def _no_render(self):
        """The scene's steps inside skip the camera renders: their observations carry stale frames."""
        sim = self.scene.sim
        render = sim.render
        sim.render = self._noop_render

        try:
            yield
        finally:
            sim.render = render

    def _benchmark(self):
        benchmark = self._benchmark_by_suite.get(self.suite)
        if benchmark is None:
            from libero.libero.benchmark import get_benchmark_dict

            benchmark = self._benchmark_by_suite[self.suite] = get_benchmark_dict()[self.suite]()
            logger.info("LiberoEnv: suite %s, %d tasks", self.suite, benchmark.n_tasks)

        return benchmark

    def _noop_render(
        self,
        width: int | None = None,
        height: int | None = None,
        *,
        camera_name: str | None = None,
        depth: bool = False,
        mode: str = "offscreen",
        device_id: int = -1,
        segmentation: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Cached render stub that skips actual rendering."""
        h, w = height or 1, width or 1
        key = (h, w, depth)

        result = self._render_cache.get(key)
        if result is None:
            frame = np.zeros((h, w, 3), dtype=np.uint8)  # RGB
            result = (frame, np.zeros((h, w), dtype=np.float32)) if depth else frame
            self._render_cache[key] = result

        return result
