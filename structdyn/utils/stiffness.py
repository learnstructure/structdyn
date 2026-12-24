"""Factorization of a stiffness matrix with the test that the structure is stable.

The stiffness matrix K of a stable structure is positive definite: every pivot of a symmetric elimination is positive.
Where the structure can move without resistance, K is only positive semidefinite, and a zero pivot must occur (Bathe, Finite
Element Procedures, 2nd ed., 8.2.5). Round-off usually leaves a very small or negative number instead of the zero. The diagonal
decay test (Cook et al., Concepts and Applications of Finite Element Analysis, 4th ed., 9.4) finds it: it compares each pivot
with the original diagonal term of its row, and so does not depend on the units.
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

# Smallest ratio Pi / Kii of a pivot to its original diagonal term in a stable structure: the inverse of the diagonal decay ratio of
# Cook et al., Eq. (9.4-1). In double precision a ratio of 1e-11 leaves about five correct digits. Measured: the models of
# the test suites give at least 1.6e-8 and a stable cantilever of 1000 elements 1e-9, while unstable frames and lines of up to
# 1000 elements give at most 4e-14, a negative value, or a zero pivot.
PIVOT_RATIO_LIMIT = 1e-11

# Inverse iteration for the movement without resistance: the shift, relative to the diagonal of K, and the number of steps
_SHIFT = 1e-13
_STEPS = 8
# A joint moves where its translation exceeds this part of the largest rotation times the size of the model
_TRANSLATION_TOLERANCE = 1e-6


class UnstableStiffnessError(np.linalg.LinAlgError):
    """The stiffness matrix is singular. ``movement`` is a displacement vector that it does not resist."""

    def __init__(self, movement):
        super().__init__("The stiffness matrix is singular: the structure can move without resistance.")
        self.movement = movement


class UnstableModelError(np.linalg.LinAlgError):
    """A finite element model can move without resistance.

    Attributes
    ----------
    joint : int or str
        ID of the joint with the largest movement.
    direction : str
        "ux", "uy" or "uz", or "rx", "ry" or "rz" where no joint of the model moves.
    """

    def __init__(self, joint, direction):
        verb, noun = ("move", "movement") if direction.startswith("u") else ("rotate", "rotation")
        super().__init__(
            f"The model is unstable: joint {joint} can {verb} in {direction} without resistance. "
            f"Add a support or a connection that resists this {noun}."
        )
        self.joint = joint
        self.direction = direction

    def __reduce__(self):
        return type(self), (self.joint, self.direction)

    @classmethod
    def from_movement(cls, nodes, displacement, directions):
        """The error for a movement without resistance.

        Parameters
        ----------
        nodes : iterable
            Nodes with ``id``, ``dofs`` (in the order of ``directions``) and coordinates ``x``, ``y`` (and ``z``).
        displacement : ndarray
            The movement of all degrees of freedom of the model.
        directions : sequence of str
            Names of the degrees of freedom of a node, such as ("ux", "uy", "rz").
        """
        nodes = list(nodes)
        moves = np.abs(np.asarray(displacement)[np.array([node.dofs for node in nodes])])
        xyz = np.array([[node.x, node.y, getattr(node, "z", 0.0)] for node in nodes], dtype=float)
        size = float(np.linalg.norm(np.ptp(xyz, axis=0)))
        translations = [i for i, name in enumerate(directions) if name.startswith("u")]
        rotations = [i for i, name in enumerate(directions) if name.startswith("r")]
        moved = moves[:, translations].max() > _TRANSLATION_TOLERANCE * size * moves[:, rotations].max()
        columns = translations if moved else rotations
        # The first of equal movements, so that round-off does not decide between symmetric joints
        shown = moves[:, columns]
        row, column = np.argwhere(shown >= (1.0 - 1e-6) * shown.max())[0]
        return cls(nodes[row].id, directions[columns[column]])


class FactorizedStiffness:
    """A symmetric stiffness matrix, tested for stability and factorized once.

    Raises ``UnstableStiffnessError`` where the matrix is singular (``PIVOT_RATIO_LIMIT``).

    Parameters
    ----------
    K : (n, n) ndarray or scipy.sparse matrix
        The stiffness matrix of the free degrees of freedom.
    """

    def __init__(self, K):
        self.K = sp.csc_matrix(K, dtype=float)
        self._lu = None
        if self.K.shape[0] == 0:
            return
        diagonal = self.K.diagonal()
        try:
            lu = _symmetric_lu(self.K)
        except RuntimeError as error:  # SuperLU: "Factor is exactly singular"
            raise UnstableStiffnessError(_movement(self.K, diagonal)) from error
        # SuperLU leaves the diagonal only where the pivot on it is exactly zero
        on_diagonal = np.array_equal(lu.perm_r, lu.perm_c)
        if not on_diagonal or not np.all(lu.U.diagonal()[lu.perm_c] > PIVOT_RATIO_LIMIT * diagonal):
            raise UnstableStiffnessError(_movement(self.K, diagonal))
        self._lu = lu

    def __reduce__(self):  # the factors of SuperLU cannot be copied
        return type(self), (self.K,)

    def is_of(self, K):
        """Whether this is the factorization of ``K``."""
        K = sp.csc_matrix(K, dtype=float)
        return K.shape == self.K.shape and all(
            np.array_equal(getattr(K, part), getattr(self.K, part)) for part in ("indptr", "indices", "data"))

    def solve(self, loads):
        """Displacements under ``loads``, of shape (n,) or (n, k)."""
        loads = np.asarray(loads, dtype=float)
        if self._lu is None:
            return np.zeros_like(loads)
        displacements = self._lu.solve(loads)
        if not np.all(np.isfinite(displacements)):
            raise np.linalg.LinAlgError("The displacements are not finite. Check the loads for values that are not finite.")
        return displacements


def _symmetric_lu(K):
    """LU factors with every pivot on the diagonal, in an order that keeps them sparse."""
    return splu(K, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))


def _movement(K, diagonal):
    """A displacement vector without resistance: inverse iteration on K x = w D x, with D the diagonal of K, for w near zero."""
    scale = np.where(diagonal > 0.0, diagonal, 1.0)  # a direction without any stiffness has a zero diagonal term
    lu = _symmetric_lu((K + sp.diags(_SHIFT * scale)).tocsc())
    x = np.random.default_rng(0).uniform(0.5, 1.0, K.shape[0]) / np.sqrt(scale)
    for _ in range(_STEPS):
        x = lu.solve(scale * x)
        x /= np.sqrt(x @ (scale * x))
    return x
