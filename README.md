# Structural Dynamics Library (`structdyn`)

**Project schema 3.0.0**

When using a core model, supply its project units and explicitly select the mass source before solving. This applies to `MDF.from_fem` and both dimensional variants. Earlier project files are refused without conversion.

[![Tests](https://github.com/learnstructure/structdyn/actions/workflows/tests.yml/badge.svg)](https://github.com/learnstructure/structdyn/actions/workflows/tests.yml)
[![PyPI version](https://img.shields.io/pypi/v/structdyn)](https://pypi.org/project/structdyn)
[![Downloads](https://static.pepy.tech/badge/structdyn)](https://pepy.tech/project/structdyn)
[![GitHub repo](https://img.shields.io/badge/GitHub-structdyn-blue?logo=github)](https://github.com/learnstructure/structdyn)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An open-source Python library for structural dynamics analysis

**structdyn** is a Python package for performing structural dynamics and earthquake engineering analysis of Single-Degree-of-Freedom (SDF) and Multi-Degree-of-Freedom (MDF) systems. It provides a suite of tools for analyzing both linear and non-linear behavior, making it a versatile library for students, faculties and researchers.

See the documentation here: [![Documentation Status](https://readthedocs.org/projects/structdyn/badge/?version=latest)](https://structdyn.readthedocs.io/en/latest/)


## Features

**Single-Degree-of-Freedom (SDF) Systems:**

*   **Analytical Solutions:** Compute the response of SDF systems to harmonic loads.
*   **Numerical Integration:** Solve the equation of motion using robust numerical methods, including Newmark-Beta and Central Difference.
*   **Response Spectra:** Generate earthquake response spectra for displacement, velocity, and acceleration.

**Multi-Degree-of-Freedom (MDF) Systems:**

*   **Direct FEM Bridges:** Convert 2D (`fem2d`) and 3D (`fem3d`) structural models directly into MDF dynamic systems (`MDF.from_fem2d`, `MDF.from_fem3d`, `MDF.from_fem`) with automated mass and stiffness matrix condensation.
*   **Multi-Directional Ground Motions:** Apply earthquake accelerations in primary translational directions ($X, Y, Z$) with automatic DOF influence vector mapping (`find_response_ground_motion(gm, direction="x")`).
*   **Shear Building Models:** Quickly create MDF systems for typical shear buildings from floor masses and story stiffnesses.
*   **Modal Analysis:** Compute natural frequencies, mode shapes, periods, and modal participation factors.
*   **Response History Analysis:** Perform linear and non-linear time history analysis using direct integration (Central Difference, Newmark-Beta) or modal superposition.
*   **Response Spectrum Analysis (RSA):** Estimate peak responses using modal combination methods (SRSS, CQC).
*   **Dynamic Force Enveloping:** Extract peak dynamic internal member forces ($\pm P, \pm V, \pm M$) for downstream code design in `aci318`.

**Visualization:**

*   **Animated Responses:** Animate the dynamic response of both SDF and MDF systems to visualize structural behavior over time.
*   **Mode Shapes:** Plot the mode shapes of MDF systems to understand their vibrational characteristics.

**Non-Linear Analysis:**

*   **Material Models:** A library of hysteretic material models, including elastic perfectly plastic, bilinear, Bouc-Wen & Ramberg-Osgood model.
*   **Element Formulations:** Define non-linear behavior at the element level for MDF systems.
*   **Robust Solvers:** Utilizes iterative Newton-Raphson schemes within the Newmark-Beta solver for accurate non-linear solutions.

**Ground Motion Tools:**

*   **Record Processing:** Easily load, process, and manipulate earthquake ground motion records.
*   **Standard Formats:** Includes helper functions for common ground motion data, such as the El Centro record from Chopra's book.


## Installation

The recommended way to install `structdyn` is from the Python Package Index (PyPI) using `pip`:

```bash
pip install structdyn
```

This will install the latest stable, officially released version.

**Developer Installation**

If you want to install the very latest development version directly from the source, you can install it from the GitHub repository:

```bash
pip install git+https://github.com/learnstructure/structdyn.git
```

The adapters to the Structural Engineering Ecosystem (`GroundMotion`'s conversion to `struct_core`, and the ASCE 7
design spectrum of `ResponseSpectrumAnalysis`) also need `struct_core` and `struct_load`, which the `ecosystem` extra
names. Install them from the ecosystem's repositories.

## Quick Example: Response Spectrum Analysis (MDF system)

Here's an example of how to perform a Response Spectrum Analysis for a 5-story shear building, based on **Example 13.8.2 from Chopra, "Dynamics of Structures", 5th Ed**.

```python
import numpy as np
from structdyn.mdf.mdf import MDF
from structdyn.ground_motions.ground_motion import GroundMotion
from structdyn.mdf.analytical_methods.response_spectrum_analysis import ResponseSpectrumAnalysis

# 1. Define the ground motion (El Centro, from Chopra's book); the record is in g, the analysis in m/s^2
gm = GroundMotion.from_elcentro_chopra(scale_factor=9.81)

# 2. Define the 5-story shear building
masses = np.ones(5) * 45000      # kg
stiffness = np.ones(5) * 54.82e5 # N/m
mdf = MDF.from_shear_building(masses, stiffness)

# 3. Perform Response Spectrum Analysis
rsa = ResponseSpectrumAnalysis(mdf, ji=0.05, gm=gm)

# 4. Calculate modal base shear and combine using SRSS
modal_base_shear = rsa.modal_base_shear()
combined_base_shear = rsa.combine_modal_responses(modal_base_shear, method="SRSS")

# 5. Print the result
print(f"Combined base shear (SRSS): {combined_base_shear[0]:.2f} N")
# Expected result from Chopra, Example 13.8.2: 291221.90 N
```

## Direct FEM Dynamic Analysis (`fem2d` & `fem3d`)

`structdyn` bridges directly with [`fem2d`](../fem2d/) and [`fem3d`](../fem3d/) finite element models via `MDF.from_fem2d`, `MDF.from_fem3d`, and the unified `MDF.from_fem` constructors. This allows complete 2D plane frames and 3D space frames to be analyzed under earthquake ground motions with consistent mass and stiffness matrices:

```python
from fem2d import SimpleFrame
from structdyn import MDF, GroundMotion
from structdyn.utils.helpers import elcentro_chopra

# 1. Build a 2D portal frame in fem2d with mass density
frame = SimpleFrame(units="kN, m")
frame.add_node(1, 0, 0)
frame.add_node(2, 6, 0)
frame.add_node(3, 0, 3)
frame.add_node(4, 6, 3)

# Columns & Beam (E in kPa, A in m^2, I in m^4; rho in t/m^3, the mass unit of a kN-m model)
frame.add_frame(1, 1, 3, E=2.5e7, A=0.16, I=0.002133, rho=2.4)
frame.add_frame(2, 2, 4, E=2.5e7, A=0.16, I=0.002133, rho=2.4)
frame.add_frame(3, 3, 4, E=2.5e7, A=0.12, I=0.001600, rho=2.4)

frame.add_support(1, [True, True, True])
frame.add_support(2, [True, True, True])

# 2. Bridge directly into structdyn MDF system with 5% modal damping
mdf = MDF.from_fem2d(frame.structure, zeta=0.05, n_modes=2)

# 3. Load earthquake record (El Centro 1940); the record is in g, the analysis in m/s^2
elc = elcentro_chopra()
gm = GroundMotion.from_arrays(elc["acc (g)"], 0.02, scale_factor=9.81)

# 4. Compute time-history response to horizontal ground motion
res = mdf.find_response_ground_motion(gm, direction="x", method="newmark_beta")

# Columns u1, u2, ... follow the free DOFs of the model; u1 is the horizontal displacement of node 3
print(f"Period T1: {2 * 3.141592653589793 / mdf.modal.omega[0]:.3f} s")
print(f"Max lateral displacement: {res['u1'].abs().max() * 1000:.2f} mm")
```

For 3D space frames with 6 DOFs per node, use `MDF.from_fem3d(structure, zeta=0.05)` or the universal `MDF.from_fem(structure)`. Both constructors (and `MDF.from_fem2d`) also accept `lateral_only=True` to mask out-of-plane vertical and rocking DOFs (`UZ`, `RX`, `RY` in 3D; `UY`, `RZ` in 2D) on lumped mass matrices, refusing `lumped=False`.

`MDF` also accepts sparse (`scipy.sparse`) stiffness and mass matrices, as fem3d produces them. Systems with up to `DENSE_DOF_LIMIT` (2000) DOFs are made dense. Larger ones stay sparse: modal and response spectrum analysis use `scipy.sparse.linalg.eigsh` (shift-invert at zero, `n_modes` required), and the damping matrix and time-history integration are refused.

## Ecosystem Integration

`structdyn` forms the dynamic analysis engine of the [Structural Engineering Ecosystem](../README.md):

* **`fem2d` & `fem3d`**: Direct condensation of structural stiffness $\mathbf{K}$ and mass $\mathbf{M}$ matrices.
* **`struct_agent`**: Automated execution of time-history analysis (`run_time_history`) and dynamic results querying (`inspect_dynamic_results`).
* **`aci318`**: Dynamic force envelope synthesis converts peak earthquake internal forces ($\pm P, \pm V, \pm M$) into design demand cases for reinforced concrete member proportioning and rebar detailing.

<details>
<summary>Click for more examples (SDF Systems, Ground Motion, etc.)</summary>

### Harmonic Forcing

```python
from structdyn import SDF
from structdyn.sdf.analytical_methods.analytical_response import AnalyticalResponse

sdf = SDF(m=1.0, k=100.0, ji=0.05)

analytical = AnalyticalResponse(sdf)

# Harmonic sine forcing response
df_harm = analytical.harmonic_response(p0=10.0, w=5.0, excitation="sine")
print(df_harm)
```

### SDF Ground Motion Response

`structdyn` can be used to analyze the response of a structure to ground motion. The library includes several ground motion records, which can be loaded as follows:

```python
from structdyn.sdf.sdf import SDF
from structdyn.ground_motions.ground_motion import GroundMotion

# Load the El Centro ground motion record (bundled; in g, converted to m/s^2)
gm = GroundMotion.from_event("imperialValley_elCentro_1940", component="hor1", scale_factor=9.81)

# Define an SDF system
sdf = SDF(45594, 18 * 10**5, 0.05)

# Solve for the response of the SDF system to the ground motion
results = sdf.find_response_ground_motion(gm, method='central_difference')

# Print the results
print(results)
```

Records can also be loaded from files: `GroundMotion.from_at2(path)` reads a PEER NGA `.AT2` record,
`GroundMotion.from_csv(path)` reads a two-column CSV (time in s with a uniform step, acceleration in g), and
`GroundMotion.from_file(path)` dispatches on the extension. Records keep the units of the file (g) unless a
`scale_factor` is given: 9.81 for an analysis in m/s², 386.09 for in/s².

> **Bundled records.** `imperialValley_elCentro_1940` (RSN 6), `lomaPrieta_corralitos_1989` (RSN 753) and
> `sanFernando_pacoidaDam_1971` (RSN 77) are main-shock records. The `northridge_sylmar_1994` folder holds
> **RSN 1690 "Northridge-05"**, a 1994-01-18 aftershock recorded at Sylmar County Hospital (PGA ≈ 0.09 g), not the
> 1994-01-17 main shock (Sylmar Olive View, RSN 1086, PGA 0.6–0.8 g).

### Response Spectrum Generation (SDF)

`structdyn` can be used to compute the response spectrum of a ground motion.

```python
# Section 6.4 (& Figure 6.6.2); Chopra A. K., Dynamics of structure, 5th edn
import numpy as np
from structdyn.ground_motions.ground_motion import GroundMotion
from structdyn.sdf.response_spectrum import ResponseSpectrum
from structdyn.utils.helpers import elcentro_chopra

# Define el centro ground motion from Chopra's book- Appendix 6 (in g, converted to m/s^2)
elc = elcentro_chopra()
gm = GroundMotion.from_arrays(elc["acc (g)"], 0.02, scale_factor=9.81)

# Define the period range of interest
periods = np.arange(0, 5.01, 0.1)

# Create response spectrum object
rs = ResponseSpectrum(periods, 0.02, gm)

# Analysis
spectra = rs.compute()
print(spectra["Sd"][20])  # result is 0.1896749378231744
```

### Non-linear analysis SDF system
```python
# Example 5.5; Chopra A. K., Dynamics of structure, 5th edn
from structdyn import SDF, LoadHistory
import numpy as np
from structdyn.utils.material_models import ElasticPerfectlyPlastic

# Define external load
dt = 0.1
time_steps = np.arange(0, 1.01, dt)
load_values = 50 * np.sin(np.pi * time_steps / 0.6) * 1000
load_values[time_steps >= 0.6] = 0
load = LoadHistory(time_steps, load_values)

# Create SDF object
material_model = ElasticPerfectlyPlastic(uy=0.02, fy=36000)
sdf = SDF(45594, 18 * 10**5, 0.05, fd=material_model)

# Analysis
responses = sdf.find_response(
    load, method="newmark_beta", acc_type="average"
)

print(responses)
print(responses["displacement"][10])  # result is 0.03606328101158249

```

### Response Spectrum Analysis (MDF)

`structdyn` supports Response Spectrum Analysis (RSA) with a spectrum given as a function or as points (`spectrum_curve`), the spectrum of a ground motion record (`gm`), or spectral values at the modal periods (`Sd`, `Sa`), and the modal combination rules CQC, SRSS, and ABS. With the optional package [`struct_load`](https://github.com/learnstructure/struct_load), the ASCE 7 design spectrum can also be given by its parameters (`params`).

```python
import numpy as np
from structdyn import MDF, ResponseSpectrumAnalysis

# 5-story shear building
masses = np.ones(5) * 45000  # kg per floor
stiffness = np.ones(5) * 54.82e5  # N/m
mdf = MDF.from_shear_building(masses, stiffness)

# ASCE 7 design spectrum (in g) for SDS = 1.0 g and SD1 = 0.6 g, for periods below TL
sds, sd1 = 1.0, 0.6
t0, ts = 0.2 * sd1 / sds, sd1 / sds

def design_spectrum(T):
    if T < t0:
        return sds * (0.4 + 0.6 * T / t0)
    return sds if T <= ts else sd1 / T

# Perform RSA with the design spectrum, converted from g to m/s^2
rsa = ResponseSpectrumAnalysis(mdf, ji=0.05, spectrum_curve=design_spectrum, scale_factor=9.80665)

# Modal properties
print("Modal Periods (s):", rsa.T)
print("Modal Participation Factors:", rsa.gamma)
print("Mass Participation Ratios (%):", rsa.mass_participation_ratio * 100)

# Base shear and CQC combination
modal_vb = rsa.modal_base_shear()
cqc_vb = rsa.combine_modal_responses(modal_vb, method="CQC")
print(f"Combined Base Shear (CQC): {float(cqc_vb[0]):.2f} N")
```

</details>



## Validated Examples

For more detailed examples, including animations and advanced use cases, please see the `examples` directory in the repository.

[**Browse the examples folder**](./examples)

## Citing `structdyn`

If you use `structdyn` in your research or work, please cite it as follows:

> Mandal, A. (2026). StructDyn: An open-source Python library for structural dynamics analysis (Version 0.8.0) [Computer software]. https://doi.org/10.5281/zenodo.18676816

Here is the citation in BibTeX format: 

```bibtex
@software{Mandal_structdyn_2026,
  author = {Mandal, Abinash},
  title = {{StructDyn: An open-source Python library for structural dynamics analysis}},
  version = {0.8.0},
  year = {2026},
  publisher = {Zenodo},
  doi = {10.5281/zenodo.18676816},
  url = {https://doi.org/10.5281/zenodo.18676816}
}
```

## Running Tests

To run the tests, you will need to install `pytest`. You can then run the tests from the root directory of the project:

```bash
pip install pytest
pytest
```

## Contributing

Contributions are welcome! Please fork the repository, create a new branch for your feature or bug fix, and submit a pull request. See [CONTRIBUTING.md](CONTRIBUTING.md) for the development setup, how to get help, and how the project is maintained, and [CHANGELOG.md](CHANGELOG.md) for the changes in each release.