from __future__ import annotations

import functools
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# mujoco exists only in the simulator's Python: _reached imports it


@dataclass(eq=False)
class Chain:
    """The milestones of one goal predicate, in the order a correct execution meets them."""

    name: str
    kind: str  # place | push | joint
    predicate: tuple[str, ...]  # the goal predicate (or a prerequisite's), LIBERO's (name, args...)
    stages: tuple[str, ...]  # the milestones' names, the first being stage 1
    gates: tuple[Chain, ...] = ()  # chains whose predicate must hold before this one counts: closing what holds them
    serves: tuple[Chain, ...] = ()  # chains a prerequisite serves: it is complete once they are
    start: float = 0.0  # where it started: a place's object height, a push's distance, a joint's position
    goal: float = 0.0  # a joint's goal: the edge of its goal range nearest the start
    bodies: set[int] = field(default_factory=set)  # a joint chain's moving part


class Milestones:
    """The milestones of a LIBERO task's goal, judged on the privileged simulator state: per goal predicate a chain of
    stages that a correct execution meets in order, built from the BDDL goal alone.

    - On/In(object, target): reach the object (2 cm), grasp it (both fingers), lift it (1 cm up in both fingers or
      3 cm up on the gripper alone), get it over the target (inside a drawer's or microwave's box), and leave it
      there (the native predicate, released and at rest). Lifted and over count only with the gripper facing the
      table: an object carried in an upturned gripper cannot be put down.
    - On(object, region) of a push task: reach the object, push it (gripper contact), halve its distance to the
      region's center, and leave it there.
    - Open/Close/Turnon/Turnoff: touch the moving part (with any part of the robot), move its joint a quarter of the
      way to the goal range, and meet the native predicate.

    A container's closing counts only once what goes in it is in (its In holds); a container that must be filled but
    starts closed gets an Open chain first (the goal's own Open if it has one), and the In counts only while the
    container is open or once its object is in it. A stage depends on the current state alone, except the chains'
    starting height, distance and position, read when the instance is made: make it at the episode's initial state. An
    episode of TurboRUA ends at the native goal, where progress() is 1.0 whatever the last milestones say.
    """

    PLACE = ("reach", "grasp", "lift", "over", "place")
    PUSH = ("reach", "contact", "halfway", "place")
    JOINT = ("touch", "move", "done")
    REACH_M = 0.02  # reach: a gripper geom this close to one of the object's
    REST_MPS = 0.05  # at rest: the object slower than this
    LIFT_M = 0.01  # lift: the object this much above its starting height, in both fingers
    CARRY_M = 0.03  # lift: the object this much above its starting height, as the fingers' contacts flicker
    FACING_DEG = 90.0  # lifted and over: the gripper's approach axis at most this far from straight down
    JOINT_STEP = 0.25  # move: this fraction of the way from the start to the goal
    PUSH_STEP = 0.5  # halfway: the distance to the region's center at most this fraction of its start
    RANGE_BY_PREDICATE = {
        "open": "default_open_ranges",
        "close": "default_close_ranges",
        "turnon": "default_turnon_ranges",
        "turnoff": "default_turnoff_ranges",
    }

    def __init__(self, env: Any) -> None:
        """``env``: the LIBERO problem env (``OffScreenRenderEnv.env``) at the episode's initial state."""
        # the lookups' caches per instance: a class's cache would keep every instance, and its scene, alive
        for name in ("_radius", "_bodies_of", "_object_geoms", "_subtree"):
            setattr(self, name, functools.cache(getattr(self, name)))
        self.env = env
        self.sim = env.sim
        self.gripper = env.robots[0].gripper
        self.eef_site = self.sim.model.site_name2id(env.robots[0].controller.eef_name)
        self.gripper_geoms = {self.sim.model.geom_name2id(name) for name in self.gripper.contact_geoms}
        self.gripper_bodies = {int(self.sim.model.geom_bodyid[g]) for g in self.gripper_geoms}
        # the whole robot, which may push a drawer or a door with its arm
        robot_geoms = {self.sim.model.geom_name2id(name) for name in env.robots[0].robot_model.contact_geoms}
        self.robot_geoms = self.gripper_geoms | robot_geoms

        goal = [tuple(predicate) for predicate in env.parsed_problem["goal_state"]]
        push = "push" in (word.lower() for word in env.parsed_problem["language_instruction"])
        places = []
        for predicate in goal:
            relation = predicate[0].lower()
            if relation in ("on", "in"):
                name = f"{relation}({predicate[1]},{predicate[2]})"
                if push and relation == "on":
                    chain = Chain(name, "push", predicate, self.PUSH)
                    chain.start = self._target_distance(predicate[1], predicate[2])
                else:
                    chain = Chain(name, "place", predicate, self.PLACE)
                    chain.start = float(self._pos(predicate[1])[2])
                places.append(chain)
        self.chains: list[Chain] = list(places)

        for predicate in goal:
            if predicate[0].lower() in self.RANGE_BY_PREDICATE:
                closing = predicate[0].lower() == "close"
                gates = tuple(c for c in places if closing and self._shuts(predicate[1], c.predicate[2]))
                self.chains.append(self._joint_chain(predicate, gates=gates))

        # a container that must be filled but starts closed: open it first (the goal's Open, or a chain of its own), and
        # what goes in it counts only while it is open: taking the object first leads nowhere
        for chain in places:
            container = chain.predicate[2]
            if chain.predicate[0].lower() == "in" and self._articulated(container):
                open_target = self._owner(container)
                if not self._native(("open", open_target)):
                    opening = next(
                        (c for c in self.chains if c.predicate[0].lower() == "open" and c.predicate[1] == open_target),
                        None,
                    )
                    if opening is None:
                        opening = self._joint_chain(("open", open_target), serves=(chain,))
                        self.chains.insert(0, opening)
                    chain.gates = (opening,)

    def progress(self) -> float:
        """The share of the milestones met, averaged over the chains; 1.0 whenever the native goal holds."""
        if self.env._check_success():
            return 1.0

        return float(np.mean([self.stage(c) / len(c.stages) for c in self.chains]))

    def stages(self) -> dict[str, str]:
        """Each chain's last milestone met ("none" before the first), by chain."""
        return {c.name: c.stages[self.stage(c) - 1] if self.stage(c) else "none" for c in self.chains}

    def stage(self, chain: Chain) -> int:
        """The chain's last milestone met (0: none)."""
        # an In stays met once its object is in: closing the container after it shuts the gate, not the In (nor the
        # Open that serves it)
        inside = chain.kind == "place" and self._native(chain.predicate)
        if not inside and not all(self._native(gate.predicate) for gate in chain.gates):
            return 0
        if chain.serves and all(self.stage(c) == len(c.stages) for c in chain.serves):
            return len(chain.stages)

        return {"place": self._place_stage, "push": self._push_stage, "joint": self._joint_stage}[chain.kind](chain)

    # the stages of each kind of chain

    def _place_stage(self, chain: Chain) -> int:
        relation, obj, target = chain.predicate[0].lower(), chain.predicate[1], chain.predicate[2]
        grasped = self._grasped(obj)
        touched = self._contacts(self._object_geoms(obj))
        supports = touched - self.gripper_bodies  # what carries the object besides the gripper
        native = self._native(chain.predicate)
        if native and not grasped and self._speed(obj) < self.REST_MPS:  # there, let go and at rest
            return 5
        facing = self._gripper_tilt() <= self.FACING_DEG
        # over the target with nothing but the target under it: held there, dropped into it, or settling on it
        if facing and (native or self._over(relation, obj, target) and supports <= self._bodies_of(target)):
            return 4
        # up in the air on the gripper alone (a held object's finger contacts flicker: within reach of them counts);
        # without both fingers on it, only higher up: a nudge can flick an object a centimeter off its support
        rise = self._pos(obj)[2] - chain.start
        lifted = rise >= (self.LIFT_M if grasped else self.CARRY_M)
        if facing and lifted and not supports and (touched & self.gripper_bodies or self._reached(obj)):
            return 3
        if grasped:
            return 2

        return 1 if self._reached(obj) else 0

    def _push_stage(self, chain: Chain) -> int:
        obj, target = chain.predicate[1], chain.predicate[2]
        touching = bool(self._contacts(self._object_geoms(obj)) & self.gripper_bodies)
        if self._native(chain.predicate) and not touching and self._speed(obj) < self.REST_MPS:
            return 4
        if self._target_distance(obj, target) <= self.PUSH_STEP * chain.start:
            return 3
        if touching:
            return 2

        return 1 if self._reached(obj) else 0

    def _joint_stage(self, chain: Chain) -> int:
        if self._native(chain.predicate):
            return 3
        if (self._qpos(chain.predicate[1]) - chain.start) / (chain.goal - chain.start) >= self.JOINT_STEP:
            return 2

        return 1 if self._contacts(self.robot_geoms) & chain.bodies else 0

    # the facts

    def _native(self, predicate: tuple[str, ...]) -> bool:
        return bool(self.env._eval_predicate(list(predicate)))

    def _gripper_tilt(self) -> float:
        """The angle in degrees between the gripper's approach axis and straight down."""
        approach_z = float(self.sim.data.site_xmat[self.eef_site].reshape(3, 3)[2, 2])

        return float(np.degrees(np.arccos(np.clip(-approach_z, -1.0, 1.0))))

    def _grasped(self, obj: str) -> bool:
        """Both fingers touch the object, anywhere on them: robosuite's own check wants the pads, which the demos'
        grasps of a bowl's rim or a bottle's neck often leave untouched."""
        fingers = [self.gripper.important_geoms["left_finger"], self.gripper.important_geoms["right_finger"]]

        return bool(self.env._check_grasp(fingers, self.env.get_object(obj)))

    def _reached(self, obj: str) -> bool:
        import mujoco

        model, data, fromto = self.sim.model._model, self.sim.data._data, np.zeros(6)

        return any(
            mujoco.mj_geomDistance(model, data, mine, theirs, self.REACH_M, fromto) < self.REACH_M
            for mine in self.gripper_geoms
            for theirs in self._object_geoms(obj)
        )

    def _contacts(self, geoms: set[int]) -> set[int]:
        """The bodies whose geoms touch any of ``geoms``, other than ``geoms`` themselves."""
        bodies = set()
        for contact in self.sim.data.contact[: self.sim.data.ncon]:
            for mine, other in ((contact.geom1, contact.geom2), (contact.geom2, contact.geom1)):
                if mine in geoms and other not in geoms:
                    bodies.add(int(self.sim.model.geom_bodyid[other]))

        return bodies

    def _speed(self, obj: str) -> float:
        return float(np.linalg.norm(self.sim.data.get_body_xvelp(self.env.get_object(obj).root_body)))

    def _over(self, relation: str, obj: str, target: str) -> bool:
        """The object's center over the target: within an object's footprint, or a region's box as the native
        predicate measures it, ignoring the height above it."""
        pos = self._pos(obj)
        if target not in self.env.object_sites_dict:
            target_pos = self._pos(target)
            return bool(np.linalg.norm(pos[:2] - target_pos[:2]) < self._radius(target) and pos[2] >= target_pos[2])
        site = self.env.object_sites_dict[target]
        site_pos, site_mat = self.sim.data.get_site_xpos(target), self.sim.data.get_site_xmat(target)
        if relation == "on":  # SiteObject.under, without its upper bound
            delta = site_mat @ (pos - site_pos)
            return bool(np.all(np.abs(delta[:2]) < site.size[:2]) and delta[2] > site.size[2] - 0.005)
        if self._articulated(target):  # a drawer or a microwave is entered from the side: inside its box
            return bool(site.in_box(site_pos, site_mat, pos))
        half = np.abs(site_mat @ np.asarray(site.size))  # an open container: SiteObject.in_box, without its top

        return bool(np.all(np.abs(pos[:2] - site_pos[:2]) < half[:2]) and pos[2] > site_pos[2] - half[2] - 0.01)

    def _radius(self, obj: str) -> float:
        """The object's horizontal reach from its center: its farthest collision geom's bounding sphere."""
        center = self._pos(obj)[:2]

        return max(
            float(np.linalg.norm(self.sim.data.geom_xpos[g][:2] - center) + self.sim.model.geom_rbound[g])
            for g in self._object_geoms(obj)
        )

    def _bodies_of(self, target: str) -> set[int]:
        """The bodies of the whole thing the target is or lies on (the plate, the basket, the cabinet, the table):
        resting on them while over the target is being placed."""
        if target in self.env.object_sites_dict:
            body = int(self.sim.model.site_bodyid[self.sim.model.site_name2id(target)])
        else:
            body = self.sim.model.body_name2id(self.env.get_object(target).root_body)
        while int(self.sim.model.body_parentid[body]) != 0:
            body = int(self.sim.model.body_parentid[body])

        return self._subtree(body)

    def _target_distance(self, obj: str, target: str) -> float:
        center = self.sim.data.get_site_xpos(target) if target in self.env.object_sites_dict else self._pos(target)

        return float(np.linalg.norm(self._pos(obj)[:2] - center[:2]))

    # the joints

    def _joint_chain(self, predicate: tuple[str, ...], gates=(), serves=()) -> Chain:
        relation, target = predicate[0].lower(), predicate[1]
        chain = Chain(f"{relation}({target})", "joint", predicate, self.JOINT, gates=gates, serves=serves)
        joint = self._joint(target)
        chain.start = self._qpos(target)
        goal_range = self._articulation(target)[self.RANGE_BY_PREDICATE[relation]]
        chain.goal = min(goal_range, key=lambda edge: abs(edge - chain.start))
        chain.bodies = self._subtree(int(self.sim.model.jnt_bodyid[joint]))

        return chain

    def _owner(self, name: str) -> str:
        """The articulated fixture of a region, or the name itself."""
        site = self.env.object_sites_dict.get(name)

        return site.parent_name if site is not None and not site.joints else name

    def _joint(self, name: str) -> int:
        site = self.env.object_sites_dict.get(name)
        joints = site.joints if site is not None and site.joints else self.env.get_object(self._owner(name)).joints

        return self.sim.model.joint_name2id(joints[0])

    def _articulation(self, name: str) -> dict[str, list[float]]:
        site = self.env.object_sites_dict.get(name)
        owner = site.parent_name if site is not None else name

        return self.env.get_object(owner).object_properties["articulation"]

    def _articulated(self, container: str) -> bool:
        site = self.env.object_sites_dict.get(container)
        owner = self.env.get_object(site.parent_name if site is not None else container)
        articulation = getattr(owner, "object_properties", {}).get("articulation", {})

        return bool(articulation.get("default_open_ranges"))

    def _shuts(self, closed: str, container: str) -> bool:
        """Whether closing ``closed`` shuts ``container``: the same region, or the fixture it belongs to."""
        site = self.env.object_sites_dict.get(container)

        return closed in (container, site.parent_name if site is not None else None)

    def _qpos(self, name: str) -> float:
        return float(self.sim.data.qpos[self.sim.model.jnt_qposadr[self._joint(name)]])

    # the model

    def _pos(self, obj: str) -> np.ndarray:
        return np.array(self.sim.data.body_xpos[self.env.obj_body_id[obj]])

    def _object_geoms(self, obj: str) -> set[int]:
        return {self.sim.model.geom_name2id(name) for name in self.env.get_object(obj).contact_geoms}

    def _subtree(self, root: int) -> set[int]:
        bodies = {root}
        for body in range(self.sim.model.nbody):
            ancestor = body
            while ancestor not in (root, 0):
                ancestor = int(self.sim.model.body_parentid[ancestor])
            if ancestor == root:
                bodies.add(body)

        return bodies
