from scipy.linalg import eigh
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh
import numpy as np
import pandas as pd
from structdyn.sdf.sdf import SDF
from structdyn.sdf.analytical_methods.analytical_response import AnalyticalResponse
from structdyn.utils.stiffness import UnstableStiffnessError


class ModalAnalysis:
    """
    Performs modal analysis of a multi-degree-of-freedom system.

    This class solves the eigenvalue problem to determine the natural frequencies and mode shapes of a system.
    It also provides methods for normalizing mode shapes, calculating modal coordinates, and determining the
    response of the system to free vibration.
    """

    def __init__(self, mdf):
        """
        Initializes the ModalAnalysis class.

        Parameters
        ----------
        mdf : MDF
            An instance of the MDF class representing the multi-degree-of-freedom system.
        """
        self.mdf = mdf
        self.omega = None
        self.phi = None

    def modal_analysis(self, n_modes=None, dof_normalize=None):
        """
        Solves the eigenvalue problem K φ = λ M φ to find the natural frequencies and mode shapes.

        The natural frequencies and mode shapes are stored in the instance variables `self.omega` and `self.phi`.

        Parameters
        ----------
        n_modes : int, optional
            The number of modes to compute. If None, all modes are computed. The default is None.
        dof_normalize : int, optional
            The degree of freedom to use for normalization. If None, the modes are not normalized. The default is None.

        Returns
        -------
        omega : ndarray
            Natural circular frequencies (rad/s)
        phi : ndarray
            Mode shape matrix (columns are modes)

        A sparse system (``mdf.is_sparse``, more than ``DENSE_DOF_LIMIT`` DOFs) is solved with
        ``scipy.sparse.linalg.eigsh`` in shift-invert mode at sigma = 0: the eigenvalues of K phi = lambda M phi
        nearest zero, from the tested sparse factorization of K (``structdyn.utils.stiffness``). DOFs without mass need no condensation in this mode: they
        give infinite eigenvalues, which shift-invert maps to zero. ``n_modes`` is then required.
        """
        if getattr(self.mdf, "is_sparse", False):
            return self._sparse_modal_analysis(n_modes, dof_normalize)

        M = self.mdf.M.copy()
        K = self.mdf.K.copy()

        diag_M = np.diag(M)
        max_m = np.max(diag_M) if len(diag_M) > 0 else 0.0
        if max_m <= 0.0:
            raise ValueError(
                "Cannot perform modal analysis: mass matrix has no degrees of freedom with positive mass."
            )

        tol = 1e-12 * max_m
        dyn_idx = np.where(diag_M > tol)[0]
        sta_idx = np.where(diag_M <= tol)[0]

        if len(sta_idx) == 0:
            # All DOFs have mass: direct generalized eigensolution
            try:
                eigenvals, eigenvecs = eigh(K, M)
            except np.linalg.LinAlgError as exc:
                raise ValueError(
                    "Cannot perform modal analysis: the mass matrix is not positive definite "
                    f"(scipy.linalg.eigh: {exc}). Check for negative or coupled zero masses."
                ) from exc
        else:
            # Massless DOFs present: exact Guyan static condensation
            K_dd = K[np.ix_(dyn_idx, dyn_idx)]
            K_ds = K[np.ix_(dyn_idx, sta_idx)]
            K_sd = K[np.ix_(sta_idx, dyn_idx)]
            K_ss = K[np.ix_(sta_idx, sta_idx)]
            M_dd = M[np.ix_(dyn_idx, dyn_idx)]

            # Exact static condensation since M_ss = 0, M_ds = 0
            if np.linalg.matrix_rank(K_ss) < K_ss.shape[0]:
                raise ValueError(
                    "Cannot perform modal analysis: the stiffness matrix of the massless DOFs is singular, so "
                    "the static condensation has no solution. The model has a mechanism among the "
                    f"{len(sta_idx)} DOFs without mass (e.g. an unrestrained rotation or a hinge chain)."
                )
            T_s = -np.linalg.solve(K_ss, K_sd)
            K_red = K_dd + K_ds @ T_s
            K_red = 0.5 * (K_red + K_red.T)
            try:
                eigenvals, phi_d = eigh(K_red, M_dd)
            except np.linalg.LinAlgError as exc:
                raise ValueError(
                    "Cannot perform modal analysis: the mass matrix of the DOFs with mass is not positive "
                    f"definite (scipy.linalg.eigh: {exc})."
                ) from exc
            phi_s = T_s @ phi_d
            eigenvecs = np.zeros((K.shape[0], len(eigenvals)), dtype=float)
            eigenvecs[dyn_idx, :] = phi_d
            eigenvecs[sta_idx, :] = phi_s

        # Negative eigenvalues: round-off of a zero eigenvalue (a rigid-body mode) is set to zero; a larger
        # one means the stiffness matrix is not positive semi-definite, i.e. an unstable model
        eigenvals = np.real(eigenvals)
        scale = np.max(np.abs(eigenvals)) if eigenvals.size else 0.0
        round_off = 1e-8 * scale
        if np.any(eigenvals < -round_off):
            worst = float(np.min(eigenvals))
            raise ValueError(
                f"Cannot perform modal analysis: negative eigenvalue omega^2 = {worst:.6g} (largest magnitude "
                f"{scale:.6g}). The stiffness matrix is not positive semi-definite: the model is unstable."
            )
        eigenvals[eigenvals < 0] = 0.0

        omega = np.sqrt(eigenvals)

        # Sort modes by ascending frequency
        idx = np.argsort(omega)
        omega = omega[idx]
        eigenvecs = eigenvecs[:, idx]

        if n_modes is not None:
            if n_modes < 1 or n_modes > self.mdf.ndof:
                raise ValueError("n_modes must be between 1 and ndof")

            n_modes = min(n_modes, len(omega))
            omega = omega[:n_modes]
            eigenvecs = eigenvecs[:, :n_modes]

        self.omega, self.phi = omega, eigenvecs
        if dof_normalize is not None:
            self.normalize_modes(dof=dof_normalize)

        return self.omega, self.phi

    def _sparse_modal_analysis(self, n_modes, dof_normalize):
        """Lowest modes of a sparse system by shift-invert Lanczos (ARPACK) at sigma = 0."""
        K = self.mdf.K.tocsc()
        M = self.mdf.M.tocsc()
        n = K.shape[0]
        if n_modes is None:
            raise ValueError(
                f"Modal analysis of a sparse system ({n} DOFs) needs n_modes: the sparse eigensolver computes the "
                f"lowest modes only."
            )
        if n_modes < 1 or n_modes >= n:
            raise ValueError(f"n_modes must be between 1 and ndof - 1 = {n - 1} for a sparse system")
        if M.diagonal().max(initial=0.0) <= 0.0:
            raise ValueError(
                "Cannot perform modal analysis: mass matrix has no degrees of freedom with positive mass."
            )
        try:
            factorized = self.mdf.factorized_stiffness()
        except UnstableStiffnessError as exc:
            raise ValueError(
                "Cannot perform modal analysis: the stiffness matrix is singular, so the shift-invert "
                "eigensolver cannot factor it. The model has a mechanism or an unrestrained rigid-body motion."
            ) from exc
        op_inv = LinearOperator((n, n), matvec=factorized.solve, dtype=float)
        eigenvals, eigenvecs = eigsh(K, k=n_modes, M=M, sigma=0.0, which="LM", OPinv=op_inv)
        if not np.all(np.isfinite(eigenvals)):
            raise ValueError("Cannot perform modal analysis: the sparse eigensolver returned non-finite values.")

        scale = np.max(np.abs(eigenvals)) if eigenvals.size else 0.0
        if np.any(eigenvals < -1e-8 * scale):
            raise ValueError(
                f"Cannot perform modal analysis: negative eigenvalue omega^2 = {float(np.min(eigenvals)):.6g}. The "
                f"stiffness matrix is not positive semi-definite: the model is unstable."
            )
        eigenvals[eigenvals < 0] = 0.0
        omega = np.sqrt(eigenvals)
        idx = np.argsort(omega)
        self.omega, self.phi = omega[idx], eigenvecs[:, idx]
        if dof_normalize is not None:
            self.normalize_modes(dof=dof_normalize)
        return self.omega, self.phi

    def normalize_modes(self, dof=-1):
        """
        Normalize the mode shapes with respect to a specific degree of freedom.

        Parameters
        ----------
        dof : int, optional
            The degree of freedom to normalize to. The default is -1 (the last dof).

        Returns
        -------
        phi : ndarray
            The normalized mode shape matrix.
        """
        if self.phi is None:
            self.modal_analysis()
        phi = self.phi / self.phi[dof]
        self.phi = phi
        return phi

    def mass_normalize_modes(self):
        """
        Mass-normalize mode shapes such that φᵀ M φ = I.

        Returns
        -------
        phi : ndarray
            The mass-normalized mode shape matrix.
        """
        if self.phi is None:
            self.modal_analysis()
        phi = self.phi.copy()
        n_modes = phi.shape[1]
        for i in range(n_modes):
            Mn = self.phi[:, i].T @ self.mdf.M @ self.phi[:, i]
            phi[:, i] /= np.sqrt(Mn)
        self.phi = phi
        return phi

    def modal_coordinates(self, u):
        """
        Calculates the modal coordinates for a given displacement vector.

        Parameters
        ----------
        u : ndarray
            The displacement vector.

        Returns
        -------
        qn : ndarray
            The modal coordinates.
        """
        if self.phi is None:
            self.modal_analysis()
        qn = []
        n_modes = self.phi.shape[1]
        for i in range(n_modes):
            phi_i = self.phi[:, i]
            Mn = phi_i.T @ self.mdf.M @ phi_i
            qn.append((phi_i.T @ self.mdf.M @ u) / Mn)
        self.qn = np.array(qn)
        return self.qn

    def get_Mn_Cn_Kn(self):
        """
        Calculates the generalized modal mass, damping, and stiffness matrices.

        The modal matrices are stored in the instance variables `self.Mn_full`, `self.Cn_full`, and `self.Kn_full`.
        """
        if self.phi is None:
            self.modal_analysis()
        # self.normalize_modes()
        Mn_full = self.phi.T @ self.mdf.M @ self.phi
        Cn_full = self.phi.T @ self.mdf.C @ self.phi
        Kn_full = self.phi.T @ self.mdf.K @ self.phi
        self.Mn_full, self.Cn_full, self.Kn_full = Mn_full, Cn_full, Kn_full

    def free_vibration_response(self, u0, v0, time=None, n_modes=None):
        """
        Calculates the free vibration response of the system.

        Parameters
        ----------
        u0 : array-like
            Initial displacement vector.
        v0 : array-like
            Initial velocity vector.
        time : array-like, optional
            Time vector. If None, a default time vector is used. The default is None.
        n_modes : int, optional
            The number of modes to use in the analysis. If None, all modes are used. The default is None.

        Returns
        -------
        df : DataFrame
            A pandas DataFrame containing the time history of the displacement of each degree of freedom.
        """
        if self.phi is None or (n_modes is not None and self.phi.shape[1] != n_modes):
            self.modal_analysis(n_modes=n_modes)

        u0 = np.asarray(u0, dtype=float)
        v0 = np.asarray(v0, dtype=float)

        if time is None:
            time = np.arange(0, 10, 0.01)
        time = np.asarray(time, dtype=float)

        nt = len(time)
        ndof = self.mdf.ndof
        n_modes = self.phi.shape[1]
        u = np.zeros((ndof, nt))

        for i in range(n_modes):
            phi_n = self.phi[:, i]
            Mn = phi_n.T @ self.mdf.M @ phi_n
            Cn = phi_n.T @ self.mdf.C @ phi_n
            Kn = phi_n.T @ self.mdf.K @ phi_n
            qn0 = phi_n.T @ self.mdf.M @ u0 / Mn
            qn0_dot = phi_n.T @ self.mdf.M @ v0 / Mn
            sdf = SDF(Mn, Kn, Cn)
            analytical = AnalyticalResponse(sdf)

            qn_t = (analytical.free_vibration(qn0, qn0_dot, time))[
                ["displacement"]
            ].values.flatten()  # shape (nt,)

            u += np.outer(phi_n, qn_t)

        u = u.T  # transpose to (nt, ndof)
        # build dataframe
        columns = ["time"] + [f"u{i+1}" for i in range(ndof)]
        data = np.column_stack((time, u))

        df = pd.DataFrame(data, columns=columns)

        return df
