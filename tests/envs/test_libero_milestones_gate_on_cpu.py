# The gate of LIBERO's milestones (turborua/envs/libero/milestones.py): an In into a container that starts closed counts
# only while the container is open, until its object is in; closing the container then keeps the In and the Open that
# serves it.
import pytest

from turborua.envs.libero.milestones import Chain, Milestones

OPEN = ("open", "drawer_region")
IN = ("in", "bowl", "drawer_region")


def milestones(facts: dict, place_stage: int) -> tuple[Milestones, Chain, Chain]:
    """A drawer's Open chain (a prerequisite) gating the bowl's In, with the native predicates in facts and the In's
    place stage from the state."""
    m = object.__new__(Milestones)
    placing = Chain("in(bowl,drawer_region)", "place", IN, Milestones.PLACE)
    opening = Chain("open(drawer_region)", "joint", OPEN, Milestones.JOINT, serves=(placing,))
    placing.gates = (opening,)
    m._native = lambda predicate: facts[tuple(predicate)]
    m._place_stage = lambda chain: place_stage
    m._joint_stage = lambda chain: 3 if facts[OPEN] else 0
    return m, placing, opening


@pytest.mark.parametrize(
    ("is_open", "inside", "place_stage", "expected"),
    [
        (False, False, 3, (0, 0)),  # the bowl lifted with the drawer shut: nothing
        (True, False, 3, (3, 3)),  # the drawer open, the bowl lifted
        (True, True, 5, (5, 3)),  # the bowl in the open drawer
        (False, True, 5, (5, 3)),  # the drawer shut after it: both kept
    ],
)
def test_an_in_gated_on_its_container_counts_once_its_object_is_in(is_open, inside, place_stage, expected):
    m, placing, opening = milestones({OPEN: is_open, IN: inside}, place_stage)

    assert (m.stage(placing), m.stage(opening)) == expected
