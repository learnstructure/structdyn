"""Closed-form modal and Response Spectrum Analysis (RSA) tests in structdyn for directional nodal masses
and lateral_only=True forwarding (struct_core/DIRECTIONAL_MASS_PLAN.md, Milestone M2).

Error tolerances are IEEE-754 float64 round-off bounds derived from unit round-off
u = 2^-53 ~ 1.11e-16: for generalized eigenproblems and RSA projections of size n <= 6
with condition number kappa <= 1e3, relative errors are bounded by 4096 * u ~ 4.55e-13
(never fitted to numerical output).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

for _package in ("struct_core", "fem2d", "fem3d"):
    pytest.importorskip(_package, reason=f"optional integration with {_package}")

from struct_core import (
    BeamElement,
    Diaphragm,
    ElasticMaterial,
    GeneralSection,
    MassSource,
    NodalMass,
    Node,
    Project,
    RectangularSection,
    StructuralModel,
    Support,
)

from fem2d.adapters import model_from_core as fem2d_from_core
from fem3d.adapters import model_from_core as fem3d_from_core
from structdyn.mdf.analytical_methods.response_spectrum_analysis import ResponseSpectrumAnalysis
from structdyn.mdf.mdf import MDF

U = 2.0 ** -53
RTOL_ROUNDOFF = 4096.0 * U  # ~4.55e-13


def _solve_2x2_cantilever(EI: float, L: float, m: float, J_theta: float) -> tuple[float, float]:
    """Closed-form eigenvalues (lambda_1 < lambda_2) of the 2x2 sway-rocking cantilever."""
    a = 12.0 * EI / (m * L ** 3)
    b = 4.0 * EI / (J_theta * L)
    c2 = 36.0 * (EI ** 2) / (m * J_theta * L ** 4)
    det = 12.0 * (EI ** 2) / (m * J_theta * L ** 4)
    lam2 = 0.5 * (a + b + math.sqrt((a - b) ** 2 + 4.0 * c2))
    lam1 = det / lam2
    return lam1, lam2


def _solve_3x3_cubic_viete(K: np.ndarray, M_diag: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Viète's trigonometric closed-form cubic solver for the 3x3 asymmetric diaphragm floor (K_xy = 0)."""
    K_xx, K_yy, K_tt = float(K[0, 0]), float(K[1, 1]), float(K[2, 2])
    K_xt, K_yt = float(K[0, 2]), float(K[1, 2])
    M_x, M_y, I_t = float(M_diag[0]), float(M_diag[1]), float(M_diag[2])
    kx, ky, kt = K_xx / M_x, K_yy / M_y, K_tt / I_t
    cx2, cy2 = (K_xt ** 2) / (M_x * I_t), (K_yt ** 2) / (M_y * I_t)
    a2 = -(kx + ky + kt)
    a1 = kx * ky + ky * kt + kt * kx - cx2 - cy2
    a0 = -kx * ky * kt + cx2 * ky + cy2 * kx
    p = a1 - (a2 ** 2) / 3.0
    q = (2.0 * a2 ** 3) / 27.0 - (a1 * a2) / 3.0 + a0
    r = 2.0 * math.sqrt(-p / 3.0)
    cos_arg = max(-1.0, min(1.0, (3.0 * q) / (p * r)))
    phi = math.acos(cos_arg) / 3.0
    lams = sorted(r * math.cos(phi - 2.0 * math.pi * k / 3.0) - a2 / 3.0 for k in range(3))
    vecs = np.zeros((3, 3), dtype=float)
    for m_idx, lam in enumerate(lams):
        vecs[0, m_idx] = -K_xt / (K_xx - lam * M_x)
        vecs[1, m_idx] = -K_yt / (K_yy - lam * M_y)
        vecs[2, m_idx] = 1.0
    return np.asarray(lams, dtype=float), vecs


def test_structdyn_3d_cantilever_modal_and_rsa_all_three_directions():
    """Massless 3D cantilever with ux != uy != uz and rx != ry != rz in structdyn:

    For an uncoupled vertical axial mode at DOF u_z:
        omega_z = sqrt(E A / (m_z L)),   Gamma_z = 1 (when phi_z = 1),
        M_z^* = m_z,   u_z = S_a(T_z) / omega_z^2,   V_{b,z} = m_z S_a(T_z).
    For the coupled (u_x, r_y) and (u_y, r_x) planes, the two modes in each plane satisfy
    sum(M_k^*) = m_dir and sum(M_k^* / M_dir) = 1.0.
    """
    E, nu, L, A, I2, I3, J = 30.0e6, 0.25, 4.0, 0.20, 0.0030, 0.0050, 0.0040
    G = E / (2.0 * (1.0 + nu))
    mx, my, mz = 9.0, 4.0, 16.0
    Irx, Iry, Irz = 3.2, 1.8, 2.5

    model = StructuralModel(
        dimension="3D",
        vertical_axis="z",

        nodes=[
            Node(id="1", x=0.0, y=0.0, z=0.0),
            Node(
                id="2",
                x=0.0,
                y=0.0,
                z=L,
                added_mass=NodalMass(
                    ux=mx * 1000.0,
                    uy=my * 1000.0,
                    uz=mz * 1000.0,
                    rx=Irx * 1000.0,
                    ry=Iry * 1000.0,
                    rz=Irz * 1000.0,
                ),
            ),
        ],
        supports=[Support.fixed_3d("1")],
        materials=[ElasticMaterial(id="M", E=E, nu=nu, rho=0.0)],
        sections=[GeneralSection(id="S", material_id="M", A=A, I2=I2, I3=I3, J=J)],
        elements=[BeamElement(id="E1", start_node="1", end_node="2", section_id="S")],
    )
    st = fem3d_from_core(Project(model=model, units="kN, m"),
        mass_source=MassSource(id="DIRECT", include_element_mass=False, include_added_mass=True))
    mdf = MDF.from_fem3d(st, lumped=True)

    lam_x1, lam_x2 = _solve_2x2_cantilever(E * I2, L, mx, Iry)
    lam_y1, lam_y2 = _solve_2x2_cantilever(E * I3, L, my, Irx)
    lam_z = (E * A / L) / mz
    lam_rz = (G * J / L) / Irz
    omega_exact = np.sqrt(sorted([lam_x1, lam_x2, lam_y1, lam_y2, lam_z, lam_rz]))

    omega, _ = mdf.modal.modal_analysis()
    np.testing.assert_allclose(omega, omega_exact, rtol=RTOL_ROUNDOFF)

    # Constant spectrum Sa(T) = sa0 in each direction
    sa0 = 2.5
    rsa_x = ResponseSpectrumAnalysis(mdf, ji=0.05, spectrum_curve=lambda t: sa0, direction="x")
    rsa_y = ResponseSpectrumAnalysis(mdf, ji=0.05, spectrum_curve=lambda t: sa0, direction="y")
    rsa_z = ResponseSpectrumAnalysis(mdf, ji=0.05, spectrum_curve=lambda t: sa0, direction="z")

    assert float(np.sum(rsa_x.effective_mass)) == pytest.approx(mx, rel=RTOL_ROUNDOFF)
    assert float(np.sum(rsa_x.mass_participation_ratio)) == pytest.approx(1.0, rel=RTOL_ROUNDOFF)
    assert float(np.sum(rsa_y.effective_mass)) == pytest.approx(my, rel=RTOL_ROUNDOFF)
    assert float(np.sum(rsa_y.mass_participation_ratio)) == pytest.approx(1.0, rel=RTOL_ROUNDOFF)

    # Vertical RSA: 100% mass participation in the single axial mode
    assert float(np.sum(rsa_z.effective_mass)) == pytest.approx(mz, rel=RTOL_ROUNDOFF)
    assert float(np.max(rsa_z.mass_participation_ratio)) == pytest.approx(1.0, rel=RTOL_ROUNDOFF)
    z_mode = int(np.argmax(rsa_z.effective_mass))
    assert float(rsa_z.omega[z_mode]) == pytest.approx(math.sqrt(lam_z), rel=RTOL_ROUNDOFF)
    u_z_modal = rsa_z.modal_displacements()
    # Closed-form tip vertical displacement and base shear in axial mode
    assert abs(float(u_z_modal[2, z_mode])) == pytest.approx(sa0 / lam_z, rel=RTOL_ROUNDOFF)
    vb_z = rsa_z.modal_base_shear()
    assert float(vb_z[0, z_mode]) == pytest.approx(mz * sa0, rel=RTOL_ROUNDOFF)
    assert float(rsa_z.combine_modal_responses(vb_z, method="SRSS")[0]) == pytest.approx(mz * sa0, rel=RTOL_ROUNDOFF)


def test_structdyn_2d_cantilever_modal_and_rsa_x_and_vertical_y():
    """Massless 2D cantilever with ux != uy and rz > 0 via MDF.from_fem2d and ResponseSpectrumAnalysis."""
    E, nu, L, A, I3 = 30.0e6, 0.25, 4.0, 0.20, 0.0050
    mx, my, Irz = 9.0, 4.0, 2.5

    model = StructuralModel(
        dimension="2D",
        vertical_axis="y",

        nodes=[
            Node(id="1", x=0.0, y=0.0),
            Node(id="2", x=0.0, y=L, added_mass=NodalMass(ux=mx * 1000.0, uy=my * 1000.0, rz=Irz * 1000.0)),
        ],
        supports=[Support.fixed("1")],
        materials=[ElasticMaterial(id="M", E=E, nu=nu, rho=0.0)],
        sections=[GeneralSection(id="S", material_id="M", A=A, I3=I3, I2=I3, J=2.0 * I3)],
        elements=[BeamElement(id="E1", start_node="1", end_node="2", section_id="S")],
    )
    st = fem2d_from_core(Project(model=model, units="kN, m"),
        mass_source=MassSource(id="DIRECT", include_element_mass=False, include_added_mass=True))
    mdf = MDF.from_fem2d(st, lumped=True)

    lam_x1, lam_x2 = _solve_2x2_cantilever(E * I3, L, mx, Irz)
    lam_y = (E * A / L) / my
    omega_exact = np.sqrt(sorted([lam_x1, lam_x2, lam_y]))
    omega, _ = mdf.modal.modal_analysis()
    np.testing.assert_allclose(omega, omega_exact, rtol=RTOL_ROUNDOFF)

    sa0 = 3.0
    rsa_x = ResponseSpectrumAnalysis(mdf, ji=0.05, spectrum_curve=lambda t: sa0, direction="x")
    rsa_y = ResponseSpectrumAnalysis(mdf, ji=0.05, spectrum_curve=lambda t: sa0, direction="y")

    assert float(np.sum(rsa_x.effective_mass)) == pytest.approx(mx, rel=RTOL_ROUNDOFF)
    assert float(np.sum(rsa_x.mass_participation_ratio)) == pytest.approx(1.0, rel=RTOL_ROUNDOFF)
    assert float(np.sum(rsa_y.effective_mass)) == pytest.approx(my, rel=RTOL_ROUNDOFF)
    assert float(np.max(rsa_y.mass_participation_ratio)) == pytest.approx(1.0, rel=RTOL_ROUNDOFF)
    y_mode = int(np.argmax(rsa_y.effective_mass))
    assert float(rsa_y.omega[y_mode]) == pytest.approx(math.sqrt(lam_y), rel=RTOL_ROUNDOFF)
    assert abs(float(rsa_y.modal_displacements()[1, y_mode])) == pytest.approx(sa0 / lam_y, rel=RTOL_ROUNDOFF)
    vb_y = rsa_y.modal_base_shear()
    assert float(vb_y[0, y_mode]) == pytest.approx(my * sa0, rel=RTOL_ROUNDOFF)


def test_structdyn_3d_diaphragm_eccentric_unequal_mass_and_vertical_mode():
    """Asymmetric 1-story rigid-diaphragm floor with m_x != m_y and one free vertical nodal mass (uz > 0).

    The reduced system has 4 DOFs: 1 independent vertical DOF (uz at node 11, where rx = ry = 0)
    and 3 coupled diaphragm master DOFs (ux_m, uy_m, L_d * rz_m).
    Checks all 4 closed-form frequencies and RSA effective masses in X, Y, and Z.
    """
    E, nu, H, Lx, Ly, A = 2.5e7, 0.25, 4.0, 6.0, 5.0, 0.25
    G = E / (2.0 * (1.0 + nu))
    # (x, y, I2, I3, J, mx, my, mz, Iz)
    col_specs = [
        (0.0, 0.0, 3.0e-3, 2.0e-3, 8.0e-4, 24.0, 10.0, 12.0, 9.0),
        (Lx, 0.0, 1.2e-3, 1.6e-3, 4.0e-4, 14.0, 18.0, 0.0, 5.0),
        (Lx, Ly, 0.9e-3, 1.1e-3, 3.0e-4, 10.0, 6.0, 0.0, 4.0),
        (0.0, Ly, 2.0e-3, 2.8e-3, 6.0e-4, 32.0, 16.0, 0.0, 8.0),
    ]
    model = StructuralModel(
        dimension="3D",
        vertical_axis="z",

        materials=[ElasticMaterial(id="M", E=E, nu=nu, rho=0.0)],
        nodes=[],
        supports=[],
        sections=[],
        elements=[],
        diaphragms=[Diaphragm(id="D1", node_ids=[11, 12, 13, 14], axis="z")],
    )
    for idx, (x, y, I2, I3, J, mx, my, mz, Iz) in enumerate(col_specs, start=1):
        model.nodes.append(Node(id=idx, x=x, y=y, z=0.0))
        model.nodes.append(
            Node(
                id=10 + idx,
                x=x,
                y=y,
                z=H,
                added_mass=NodalMass(ux=mx * 1000.0, uy=my * 1000.0, uz=mz * 1000.0, rz=Iz * 1000.0),
            )
        )
        model.supports.append(Support.fixed_3d(idx))
        # Leave uz free at node 11 only; rest have uz fixed
        model.supports.append(Support(node_id=10 + idx, uz=(idx != 1), rx=True, ry=True))
        sec_id = f"S{idx}"
        model.sections.append(GeneralSection(id=sec_id, material_id="M", A=A, I2=I2, I3=I3, J=J))
        model.elements.append(BeamElement(id=f"C{idx}", start_node=idx, end_node=10 + idx, section_id=sec_id))

    st = fem3d_from_core(Project(model=model, units="kN, m"),
        mass_source=MassSource(id="DIRECT", include_element_mass=False, include_added_mass=True))
    mdf = MDF.from_fem3d(st, lumped=True)
    assert mdf.ndof == 4

    M_x = sum(sp[5] for sp in col_specs)
    M_y = sum(sp[6] for sp in col_specs)
    m_z11 = col_specs[0][7]
    x_m = sum(sp[6] * sp[0] for sp in col_specs) / M_y
    y_m = sum(sp[5] * sp[1] for sp in col_specs) / M_x
    I_t = sum(sp[8] + sp[5] * (sp[1] - y_m) ** 2 + sp[6] * (sp[0] - x_m) ** 2 for sp in col_specs)

    K_phys = np.zeros((3, 3), dtype=float)
    for x, y, I2, I3, J, *_ in col_specs:
        kx_i, ky_i, kt_i = 12.0 * E * I2 / (H ** 3), 12.0 * E * I3 / (H ** 3), G * J / H
        dx, dy = x - x_m, y - y_m
        K_phys[0, 0] += kx_i
        K_phys[1, 1] += ky_i
        K_phys[0, 2] -= kx_i * dy
        K_phys[2, 0] -= kx_i * dy
        K_phys[1, 2] += ky_i * dx
        K_phys[2, 1] += ky_i * dx
        K_phys[2, 2] += kt_i + kx_i * (dy ** 2) + ky_i * (dx ** 2)

    lams_diaph, _ = _solve_3x3_cubic_viete(K_phys, np.array([M_x, M_y, I_t]))
    lam_z = (E * A / H) / m_z11
    omega_exact = np.sqrt(sorted([*lams_diaph, lam_z]))

    omega, _ = mdf.modal.modal_analysis()
    np.testing.assert_allclose(omega, omega_exact, rtol=RTOL_ROUNDOFF)

    sa0 = 1.5
    rsa_x = ResponseSpectrumAnalysis(mdf, ji=0.05, spectrum_curve=lambda t: sa0, direction="x")
    rsa_y = ResponseSpectrumAnalysis(mdf, ji=0.05, spectrum_curve=lambda t: sa0, direction="y")
    rsa_z = ResponseSpectrumAnalysis(mdf, ji=0.05, spectrum_curve=lambda t: sa0, direction="z")

    assert float(np.sum(rsa_x.effective_mass)) == pytest.approx(M_x, rel=RTOL_ROUNDOFF)
    assert float(np.sum(rsa_y.effective_mass)) == pytest.approx(M_y, rel=RTOL_ROUNDOFF)
    assert M_x != pytest.approx(M_y, rel=1e-2)
    assert float(np.sum(rsa_z.effective_mass)) == pytest.approx(m_z11, rel=RTOL_ROUNDOFF)
    assert float(np.max(rsa_z.mass_participation_ratio)) == pytest.approx(1.0, rel=RTOL_ROUNDOFF)


def test_structdyn_mdf_forwards_lateral_only_for_2d_and_3d():
    """MDF.from_fem2d, MDF.from_fem3d, and MDF.from_fem forward lateral_only=True and refuse lumped=False."""
    # 3D portal frame with material density
    m3 = StructuralModel(
        dimension="3D",
        vertical_axis="z",

        nodes=[
            Node(id="1", x=0.0, y=0.0, z=0.0),
            Node(id="2", x=4.0, y=0.0, z=0.0),
            Node(id="3", x=0.0, y=0.0, z=3.0),
            Node(id="4", x=4.0, y=0.0, z=3.0),
        ],
        supports=[Support.fixed_3d("1"), Support.fixed_3d("2")],
        materials=[ElasticMaterial(id="C", E=30.0e6, nu=0.2, unit_weight=24.0)],
        sections=[RectangularSection(id="S", material_id="C", b=0.4, h=0.4)],
        elements=[
            BeamElement(id="C1", start_node="1", end_node="3", section_id="S"),
            BeamElement(id="C2", start_node="2", end_node="4", section_id="S"),
            BeamElement(id="B1", start_node="3", end_node="4", section_id="S"),
        ],
    )
    st3 = fem3d_from_core(Project(model=m3, units="kN, m"),
        mass_source=MassSource(id="DIRECT", include_element_mass=True, include_added_mass=True))
    mdf3 = MDF.from_fem3d(st3, lumped=True, lateral_only=True)
    rsa3_z = ResponseSpectrumAnalysis(mdf3, ji=0.05, spectrum_curve=lambda t: 1.0, direction="z")
    assert float(np.sum(rsa3_z.effective_mass)) == 0.0
    assert float(np.sum(rsa3_z.mass_participation_ratio)) == 0.0

    # MassSource(lateral_only=True) propagated via MDF.from_fem without explicit argument
    m3_ms = m3.model_copy(update={"mass_sources": [MassSource(id="MS", lateral_only=True, factors=[])]})
    st3_ms = fem3d_from_core(Project(model=m3_ms, units="kN, m"), mass_source="MS")
    mdf3_ms = MDF.from_fem(st3_ms, lumped=True)
    rsa3_ms_z = ResponseSpectrumAnalysis(mdf3_ms, ji=0.05, spectrum_curve=lambda t: 1.0, direction="z")
    assert float(np.sum(rsa3_ms_z.effective_mass)) == 0.0

    with pytest.raises(ValueError, match="lateral_only=True requires lumped=True"):
        MDF.from_fem3d(st3, lumped=False, lateral_only=True)

    # 2D portal frame with material density
    m2 = StructuralModel(
        dimension="2D",
        vertical_axis="y",

        nodes=[
            Node(id="1", x=0.0, y=0.0),
            Node(id="2", x=4.0, y=0.0),
            Node(id="3", x=0.0, y=3.0),
            Node(id="4", x=4.0, y=3.0),
        ],
        supports=[Support.fixed("1"), Support.fixed("2")],
        materials=[ElasticMaterial(id="C", E=30.0e6, nu=0.2, unit_weight=24.0)],
        sections=[RectangularSection(id="S", material_id="C", b=0.4, h=0.4)],
        elements=[
            BeamElement(id="C1", start_node="1", end_node="3", section_id="S"),
            BeamElement(id="C2", start_node="2", end_node="4", section_id="S"),
            BeamElement(id="B1", start_node="3", end_node="4", section_id="S"),
        ],
    )
    st2 = fem2d_from_core(Project(model=m2, units="kN, m"),
        mass_source=MassSource(id="DIRECT", include_element_mass=True, include_added_mass=True))
    mdf2 = MDF.from_fem2d(st2, lumped=True, lateral_only=True)
    rsa2_y = ResponseSpectrumAnalysis(mdf2, ji=0.05, spectrum_curve=lambda t: 1.0, direction="y")
    assert float(np.sum(rsa2_y.effective_mass)) == 0.0
    assert float(np.sum(rsa2_y.mass_participation_ratio)) == 0.0

    with pytest.raises(ValueError, match="lateral_only=True requires lumped=True"):
        MDF.from_fem(st2, lumped=False, lateral_only=True)
