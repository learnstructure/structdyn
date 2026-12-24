"""The stability test of a stiffness matrix (structdyn.utils.stiffness): the diagonal decay test of Cook et al., 4th ed., 9.4."""

import copy
import pickle

import numpy as np
import pytest
import scipy.sparse as sp

from structdyn import MDF, FactorizedStiffness, UnstableModelError, UnstableStiffnessError
from structdyn.utils.stiffness import PIVOT_RATIO_LIMIT


def _chain(springs):
    """Masses in a row, joined by ``springs``; a first spring to the ground where there is one more spring than joints."""
    n = len(springs)
    K = np.zeros((n + 1, n + 1))
    for i, k in enumerate(springs):
        K[i:i + 2, i:i + 2] += k * np.array([[1.0, -1.0], [-1.0, 1.0]])
    return K


@pytest.mark.parametrize("as_matrix", [np.asarray, sp.csr_matrix, sp.csc_matrix])
def test_a_free_chain_moves_as_a_whole(as_matrix):
    with pytest.raises(UnstableStiffnessError) as error:
        FactorizedStiffness(as_matrix(_chain([3.0, 0.7, 11.0, 0.1])))
    movement = error.value.movement
    assert movement / movement[0] == pytest.approx(np.ones(5), rel=1e-9)


def test_a_grounded_chain_is_factorized():
    """Springs in series under a force at the end: u = sum(F / k)."""
    springs = [3.0, 0.7, 11.0, 0.1]
    factorized = FactorizedStiffness(_chain(springs)[1:, 1:])
    assert factorized.solve([0.0, 0.0, 0.0, 2.0]) == pytest.approx(np.cumsum(2.0 / np.array(springs)))
    assert factorized.solve(np.eye(4)).shape == (4, 4)
    for copied in (copy.deepcopy(factorized), pickle.loads(pickle.dumps(factorized))):
        assert np.array_equal(copied.solve([0.0, 0.0, 0.0, 2.0]), factorized.solve([0.0, 0.0, 0.0, 2.0]))


def test_the_test_does_not_depend_on_the_units():
    """Two free directions with units 1e8 apart: a stable matrix stays stable, and an unstable one unstable."""
    units = np.diag([1.0, 1e-8, 1.0, 1e-8])
    stable = _chain([5.0, 5.0, 5.0, 5.0])[1:, 1:]
    FactorizedStiffness(units @ stable @ units)
    with pytest.raises(UnstableStiffnessError):
        FactorizedStiffness(units @ _chain([5.0, 5.0, 5.0]) @ units)


@pytest.mark.parametrize("ratio, stable", [(10.0, True), (0.1, False)])
def test_the_limit_is_the_ratio_of_the_pivot_to_the_diagonal_term(ratio, stable):
    """k1 + k2 in the first row and k2 in the second: the pivot k1 k2 / (k1 + k2) or k1 is left of k2, so the ratio is k1 / k2."""
    k = ratio * PIVOT_RATIO_LIMIT
    K = _chain([k, 1.0])[1:, 1:]
    if stable:
        FactorizedStiffness(K)
    else:
        with pytest.raises(UnstableStiffnessError):
            FactorizedStiffness(K)


def test_a_direction_without_any_stiffness():
    K = np.diag([2.0, 0.0, 3.0])
    with pytest.raises(UnstableStiffnessError) as error:
        FactorizedStiffness(K)
    assert np.argmax(np.abs(error.value.movement)) == 1


def test_the_factorization_knows_its_matrix():
    K = _chain([3.0, 2.0])[1:, 1:]
    factorized = FactorizedStiffness(K)
    changed = K.copy()
    changed[0, 0] *= 1.0 + 1e-12
    assert factorized.is_of(sp.csr_matrix(K)) and not factorized.is_of(changed) and not factorized.is_of(np.eye(3))


def test_loads_that_are_not_finite_are_refused():
    with pytest.raises(np.linalg.LinAlgError, match="not finite"):
        FactorizedStiffness(np.eye(2)).solve([1.0, np.nan])


class _Node:
    def __init__(self, id, x, y, dofs):
        self.id, self.x, self.y, self.dofs = id, x, y, dofs


def test_the_message_names_a_rotation_only_where_no_joint_moves():
    nodes = [_Node("A", 0.0, 0.0, [0, 1, 2]), _Node("B", 4.0, 0.0, [3, 4, 5])]
    turned = UnstableModelError.from_movement(nodes, [0, 0, 1.0, 1e-9, 4.0, 1.0], ("ux", "uy", "rz"))
    assert (turned.joint, turned.direction) == ("B", "uy")
    assert str(turned) == ("The model is unstable: joint B can move in uy without resistance. "
                           "Add a support or a connection that resists this movement.")
    spins = UnstableModelError.from_movement(nodes, [0, 0, 0, 1e-12, 0, 1.0], ("ux", "uy", "rz"))
    assert (spins.joint, spins.direction) == ("B", "rz") and "can rotate in rz" in str(spins)
    copied = pickle.loads(pickle.dumps(turned))
    assert (copied.joint, copied.direction, str(copied)) == (turned.joint, turned.direction, str(turned))


def test_a_matrix_given_directly_keeps_its_mode_without_frequency():
    omega, _ = MDF(np.eye(3), _chain([4.0, 4.0])).modal.modal_analysis()
    assert omega == pytest.approx([0.0, 2.0, 2.0 * np.sqrt(3.0)], abs=1e-6)
