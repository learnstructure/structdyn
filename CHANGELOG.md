# Changelog

All notable changes to `structdyn` are recorded in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/). Releases are published on
[PyPI](https://pypi.org/project/structdyn/) and archived on
[Zenodo](https://doi.org/10.5281/zenodo.18676816).

## [Unreleased]

### Changed — C40e (D26), 24 December 2026 (unstable models)

- **A model that can move without resistance is refused** (`UnstableModelError`), also where no load acts in that direction. The stiffness matrix is
  factorized symmetrically with pivots on the diagonal. The model is unstable where a pivot is at most `PIVOT_RATIO_LIMIT` = 1e-11 times its
  diagonal term. This is the inverse of the diagonal decay ratio of Cook et al., *Concepts and Applications of Finite Element Analysis*, 4th ed.,
  Eq. (9.4-1). Before, only an exactly singular matrix was refused, and round-off usually leaves a very small pivot.
- Added: `utils/stiffness.py` with `FactorizedStiffness`, `UnstableStiffnessError` (the movement without resistance), `UnstableModelError` (the message with
  `joint` and `direction`), and `MDF.factorized_stiffness()`. `fem2d` and `fem3d` use the same test.
- The sparse eigensolution uses this factorization. A dense K given directly to `MDF` is no model: its modes with zero frequency stay.
- Tests: `tests/test_stiffness.py`.

### Changed — C40b Part 0 (D26), 23 December 2026 (tests and examples only)

- S_1 is stated wherever S_DS and S_D1 are, because `struct_core` and `struct_load` require it.

## [0.8.1] - 2026-12-23

**Read before upgrading.** This release changes numerical results of existing scripts:

- From PyPI 0.8.0 (or older): the default `scale_factor` of `GroundMotion` is 1.0 instead of 9.81. Pass
  `scale_factor=9.81` to analyse a record in g with units of m/s². This change was already in the GitHub release
  v0.8.0; see its entry below.
- From any 0.8.0: Newmark integration of linear systems uses average acceleration by default (it was linear
  acceleration), and `Bilinear` has the documented post-yield stiffness.

### Added
- Rigid floor diaphragms: `MDF.from_fem`, `MDF.from_fem3d`, and `ResponseSpectrumAnalysis` work in the reduced
  coordinates of a `fem3d` model with diaphragms, in modal, response spectrum, and response history analysis.
- `lateral_only` parameter of `MDF.from_fem2d`, `MDF.from_fem3d`, and `MDF.from_fem`: removes the mass of the vertical
  and rocking degrees of freedom. It needs a lumped mass matrix; a consistent one is refused.
- Sparse systems: `MDF` accepts `scipy.sparse` K and M. Up to `DENSE_DOF_LIMIT` (2000) DOFs they are made
  dense, so every method works as before. Larger sparse systems stay sparse (`MDF.is_sparse`):
  `ModalAnalysis.modal_analysis` uses `scipy.sparse.linalg.eigsh` in shift-invert mode at sigma = 0 with a
  sparse LU of K, which needs no condensation of DOFs without mass, and requires `n_modes`. A singular K gives a
  clear error. Response spectrum analysis works on sparse systems; `from_fem`, `from_fem2d`, and `from_fem3d`
  store the damping ratios (`MDF.modal_damping_ratios`) instead of forming a dense damping matrix. The damping
  matrix (`set_modal_damping`) and time-history integration refuse sparse systems with a clear message. Tests:
  `tests/test_sparse_modal.py` (closed-form chain frequencies on both sides of the limit; agreement with the
  dense path with massless DOFs; the errors).
- `ecosystem` extra, which names the optional packages `struct_core` and `struct_load`. The core dependencies are
  unchanged.
- Closed-form tests of modal and response spectrum analysis with different masses in each direction.
- Continuous integration: the test suite runs on Linux, Windows, and macOS with Python 3.11–3.13 for every push to `main` and every pull request.
- This changelog, a support and governance section in `CONTRIBUTING.md`, and project links in `pyproject.toml`.
- `paper/verification/`: scripts that check `structdyn` against closed-form solutions, exact ODE solutions, textbook results, and OpenSeesPy (linear and nonlinear SDF and MDF response histories), with the results table and figure.
- `tests/test_examples.py`: every Python example of the README and of `examples/` runs in CI; examples that import `fem2d` or `struct_load` run in the integration job, which now also installs `fem2d`.
- `structdyn.loads` in the API documentation.

### Changed
- **Breaking:** Newmark integration of linear SDF and MDF systems (`NewmarkBeta`, `NewmarkBetaMDF`, `get_newmark_parameters`, and `method="newmark_beta"`) defaults to constant average acceleration (`acc_type="average"`, unconditionally stable), as the nonlinear MDF solver already did. The former default was linear acceleration, which is stable only for dt / Tn <= 0.551. Pass `acc_type="linear"` to reproduce earlier results; the examples and tests that follow Chopra's linear acceleration examples now do.
- `ResponseSpectrumAnalysis` shows its default modal damping, `ji=0.05`, in its signature. A damping ratio that
  conflicts with `params.damping_ratio`, or `ji=None`, raises a `ValueError`; `ji` was replaced silently before.
- `GroundMotion.to_core` and response spectrum analysis with `params` raise an `ImportError` that names the missing optional package (`struct_core` or `struct_load`) and how to install it.
- A frame model built from a `struct_core` project needs schema 3.0.0 of `struct_core`, with the project units and an
  explicit mass source. The code of `structdyn` did not change.
- The README states the purpose, the users, the optional packages, and the support channels, and its links work outside
  the repository.
- `examples/mdf/hw4.py` is now `examples/mdf/eg_rsa_design_spectrum.py`.
- The workflow that builds the JOSS paper draft moved to `.github/workflows/`, where GitHub runs it, and runs only when the paper changes.

### Fixed
- The tests ran only where all optional packages were installed. Tests that need `fem2d`, `fem3d`, `struct_core`, or
  `struct_load` are now skipped when the package is missing, `setuptools` is a test dependency, and a separate
  integration job installs the optional packages together from GitHub and fails if a test is skipped.
- The wheel installed the repository's `examples` folder as a top-level package; it now holds `structdyn` only.
- `ModalAnalysis.modal_analysis` no longer hides a failed eigensolution. Where the mass matrix is not positive definite, or the stiffness matrix of the massless DOFs is singular (a mechanism among them), it used to add 1e-8 of the largest mass to every diagonal term and solve again; it now raises a `ValueError` that names the cause. Negative eigenvalues beyond round-off (1e-8 of the largest magnitude), which mean an unstable model, raise a `ValueError` with the value instead of being set to zero; round-off of a zero eigenvalue is still set to zero.
- The nonlinear MDF Newmark solver computes the initial acceleration on the DOFs with mass only (the massless DOFs carry no inertia), instead of adding 1e-9 of the largest mass to the mass matrix.
- `MDF.find_response_ground_motion` raises a `ValueError` for an unrecognized `direction` instead of exciting the X direction.
- `Bilinear`: the post-yield stiffness is now `alpha * k0`, as documented. The kinematic hardening modulus was set to `alpha * k0`, which gave a post-yield stiffness of `alpha / (1 + alpha) * k0` (0.0476 `k0` instead of 0.05 `k0` for `alpha = 0.05`). Nonlinear responses computed with `Bilinear` and `alpha > 0` change; the top-floor displacement of Chopra's Example 16.4 at 2.0 s changes from 3.9986 cm to 4.0374 cm, against 4.0387 cm in the book, which the test now checks. Found by comparing with OpenSees `Steel01`. `alpha` outside `0 <= alpha < 1` now raises a `ValueError`.
- Documentation and examples brought in line with 0.8.0. The README examples and `docs/source/index.rst` built ground motions without `scale_factor`, so after the 0.8.0 default change they analysed records in g: the README printed a base shear of 29.7 kN for Example 13.8.2 instead of 291.2 kN. The same applied to `eg_el_centro.py`, `eg_res_spec_el_centro.py`, `eg_ground_motion.py`, `eg_rsa.py`, and `eg_viz.py`. The README also used the removed `sds`, `sd1`, and `tl` arguments of `ResponseSpectrumAnalysis`, the central difference method for a `fem2d` frame (not implemented), and `LoadHistory` without importing it; its `fem2d` example gave the mass density in kg/m³ (`rho=2400`) to a kN–m model, whose mass unit is the tonne, which made the frame 1,000 times too heavy. `eg_rsa.py` now runs without the optional `struct_load` and passes the required `system_type` when it is installed.
- The verification README named linear acceleration as the default of `acc_type`; it is average acceleration.

## [0.8.0] - 2026-11-03

The package uploaded to PyPI as 0.8.0 on 2026-09-07 was built before the changes marked (\*).
They are part of the GitHub release v0.8.0 and its Zenodo archive, and reach PyPI with the next release.

### Added
- `MDF.from_fem2d`, `MDF.from_fem3d`, and `MDF.from_fem`: build an MDF system from the stiffness and mass matrices of a `fem2d` or `fem3d` frame model, so that frame models can be analysed with the modal, response spectrum, and response-history methods of `structdyn` (\* for `fem3d`).
- Exact static (Guyan) condensation of massless degrees of freedom in modal analysis (\*).
- `LoadHistory`: force histories applied to selected degrees of freedom of an MDF system.
- `GroundMotion` scale factor for unit conversion and record scaling.
- `GroundMotion.from_csv`, `GroundMotion.from_file`, `GroundMotion.from_elcentro_chopra`, `GroundMotion.available_events`, and the `pga`, `pga_g`, and `duration` properties (\*).
- Response spectrum analysis with a spectrum given as a function or as points (`spectrum_curve`), the ASCE 7 design spectrum through the optional package `struct_load` (`params`), CQC, SRSS, and ABS modal combination, effective modal masses, and mass participation ratios (\*).

### Changed
- **Breaking**: `MDF.find_response` takes a `LoadHistory` instead of separate time and load arrays.
- **Breaking** (\*): the default `scale_factor` of `GroundMotion` is now 1.0, so accelerations stay in the units of the record unless a conversion factor is given. It was 9.81, which silently converted records in g to m/s².
- Invalid or unsupported inputs now raise an error instead of falling back silently: the central difference method for nonlinear and frame models, and a Ramberg–Osgood iteration that does not converge (\*).

## [0.7.6] - 2026-07-25

### Fixed
- The MDF numerical methods are exported from `structdyn.mdf`, so `MDF.find_response` no longer raises a missing-attribute error ([#2](https://github.com/learnstructure/structdyn/issues/2), reported by @Saharsha-Jamarkattel).

## [0.7.5] - 2026-04-19

### Changed
- The main classes (`SDF`, `MDF`, `GroundMotion`, `ResponseSpectrum`, and the material models) can be imported directly from `structdyn`.

## [0.7.4] - 2026-03-07

### Added
- Visualization of SDF and MDF systems: the structure, mode shapes, and animated responses.
- Takeda hysteretic model.
- Stability checks of the time step for the central difference and Newmark methods.

## [0.7.2] - 2026-03-02

### Added
- Ramberg–Osgood material model, and MDF systems whose stories use different material models.

### Changed
- Nonlinear MDF analysis follows the Newmark procedure with Newton–Raphson iteration of Chopra, *Dynamics of Structures*.

## [0.7.0] - 2026-03-01

### Added
- Material model interface with linear elastic, elastic–perfectly plastic, bilinear, and Bouc–Wen models for nonlinear SDF analysis.
- Nonlinear response-history analysis of MDF shear buildings.
- Response spectrum analysis of MDF systems.

## [0.5.1] - 2026-02-17

First release on PyPI; same code as 0.5.0 with updated citation metadata.

## [0.5.0] - 2026-02-17

### Added
- SDF systems: analytical response to harmonic loads; interpolation, central difference, and Newmark time stepping; elastic–perfectly plastic response.
- Ground motions: PEER NGA-West2 `.AT2` reader, bundled records, and the El Centro record of Chopra's *Dynamics of Structures*.
- Elastic response spectra.
- MDF systems: shear-building builder, modal analysis, free vibration, damping matrices from modal damping ratios, modal superposition, and central difference and Newmark time stepping.
- Test suite reproducing worked examples of Chopra's *Dynamics of Structures*, and documentation on Read the Docs.

[Unreleased]: https://github.com/learnstructure/structdyn/compare/v0.8.1...HEAD
[0.8.1]: https://github.com/learnstructure/structdyn/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/learnstructure/structdyn/compare/v0.7.4...v0.8.0
[0.7.4]: https://github.com/learnstructure/structdyn/compare/v0.5.1...v0.7.4
[0.5.1]: https://github.com/learnstructure/structdyn/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/learnstructure/structdyn/releases/tag/v0.5.0
