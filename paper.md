---
title: 'StructDyn: An open-source Python library for structural dynamics analysis'
tags:
  - Python
  - structural dynamics
  - earthquake engineering
  - response history analysis
  - response spectrum analysis
  - nonlinear analysis
authors:
  - name: Abinash Mandal
    orcid: 0009-0000-4234-0861
    affiliation: 1
affiliations:
  - name: Department of Civil and Environmental Engineering, University of Nevada, Reno, United States
    index: 1
    ror: 01keh0577
date: 23 December 2026
bibliography: paper.bib
---

# Summary

When the ground shakes during an earthquake, a building vibrates, and the forces in its beams and columns depend on
how it vibrates. Engineers estimate this response by describing the building as masses connected by springs and
dampers and by computing the motion of the masses step by step in time. One mass on one spring represents a simple
structure. A chain of masses, one for each floor, represents a multistory building. Under strong shaking the springs
yield, and the response then depends on the history of the loading.

`structdyn` is a Python library for these computations. It finds the natural periods and mode shapes of a structure,
computes its response to an earthquake record or to any other load in time, and estimates its peak response from a
response spectrum, which summarizes the effect of an earthquake on structures of different periods. It treats systems
with a single degree of freedom (SDF) and with multiple degrees of freedom (MDF), and both elastic and yielding
structures. The methods follow the textbook of @Chopra2017, and the test suite reproduces its worked examples.

# Statement of need

Many studies in earthquake engineering need the dynamic response of small systems. Response spectra and studies of
strength reduction use SDF systems, multistory buildings are often idealized as shear buildings, and frame models are
condensed to the degrees of freedom that carry mass. These analyses are now often run inside Python programs that
generate many cases, such as parametric studies and automated design tools, where no one checks each result by hand.
Such programs need solvers that are tested and that report a failure instead of returning a wrong number.

`structdyn` provides these solvers for researchers and students of structural and earthquake engineering and for
developers of Python tools that need dynamic analysis. A system is defined by its mass, stiffness, and damping
matrices or by the properties of its stories. Each method is written in plain Python that follows the textbook
procedure step by step, so that the code can be read alongside the derivation.

# State of the field

The reference open-source program for earthquake simulation is OpenSees [@McKenna2011], available in Python as
OpenSeesPy [@Zhu2018]. It has a large library of elements, materials, and solution algorithms, implemented in C++. The
commercial programs SAP2000 and ETABS analyze building models, but their source code is not available. Among Python
packages, `eqsig` [@eqsig] and `pyrotd` [@pyrotd] process earthquake records and compute their response spectra, but
they do not analyze multistory structures, and SDynPy [@sdynpy] is centered on test geometry and measured data. The
package closest to `structdyn` is `structural-dynamic-tools` [@sdt], first released on PyPI in April 2026, when the
main solvers of `structdyn` were already public. It offers more hysteretic models and integration methods, and also
random vibration and pushover analysis.

`structdyn` meets a narrower need: a lightweight library that solves the problems of a structural dynamics course and
of small research models, with algorithms that can be read and changed in Python. Contributing to OpenSees would not
meet it, because its algorithms are compiled C++ code and its input is a model of nodes and elements, even when only
matrices are available. OpenSeesPy serves instead as an independent reference for `structdyn`. Compared with
`structural-dynamic-tools`, `structdyn` covers fewer methods. Its emphasis is on traceability to one textbook, a
published verification against independent solutions, and a direct connection to finite element frame models.

# Software design

**Matrices as the interface.** An `MDF` system is defined by its matrices, and not by a model of nodes and elements.
This choice leaves model building to other programs and keeps the core small: it needs only NumPy [@numpy], SciPy
[@scipy], pandas [@pandas], and Matplotlib [@matplotlib]. Constructors for shear buildings and for the frame models of
the companion packages `fem2d` and `fem3d` produce the same object, so the same analysis code serves all of them.
Rotational degrees of freedom without mass are removed by static condensation [@Guyan1965] in modal analysis, which is
exact in this case. The price of this interface is that an analysis that needs information about the elements, such
as yielding of the stories, must receive these elements separately.

**Materials separate from solvers.** The hysteretic models (elastic–perfectly plastic, bilinear, Bouc–Wen [@Wen1976],
Ramberg–Osgood [@Ramberg1943], and Takeda [@Takeda1970]) follow a trial–commit protocol similar to that of the
uniaxial materials of OpenSees. During the Newton–Raphson iterations of Newmark's method [@Newmark1959], the solver
asks a model for its force and tangent stiffness at a trial deformation. The model updates its history only after the
step has converged. A new material therefore needs no change in the solvers.

**Errors instead of silent corrections.** In an automated study, a result that looks valid but is not is worse than a
failure. A step that does not converge, an unstable model, and a damping ratio that conflicts with that of the design
spectrum raise errors, and a time step beyond the stability limit raises a warning. For the same reason, a ground
motion now keeps the units of its record unless a scale factor is given. An earlier default factor of 9.81 assumed
that every record was in g and every analysis in m/s².

**Readability before speed.** The time-stepping loops are written in Python and use dense matrices. For the 1,560
steps of the El Centro record, a linear analysis with 500 degrees of freedom takes about 0.5 s on a desktop computer,
and a nonlinear analysis of a building with 50 bilinear stories about 0.4 s. Larger nonlinear models become slow,
because every iteration assembles the elements in Python and solves a dense system of equations. Modal analysis and
response spectrum analysis, with the complete quadratic combination [@DerKiureghian1981] among its rules, are also
needed for large frame models and use a sparse eigensolver above 2,000 degrees of freedom. The library is therefore not suited to large nonlinear finite element models.

**Independent verification.** The scripts in `paper/verification` compare `structdyn` with closed-form solutions,
accurate numerical solutions of the equation of motion, printed textbook results, and OpenSeesPy. In the two
nonlinear cases of \autoref{fig:verification}, the largest difference from OpenSeesPy is below $10^{-11}$ of the peak
response. The roof displacement of Chopra's Example 16.4 is 4.0374 cm, against 4.0387 cm in the book. The comparison
with OpenSeesPy also revealed an error in the bilinear model, whose post-yield stiffness was 4.76 % instead of 5 % of
the initial stiffness; the error is corrected.

![Nonlinear response histories computed by `structdyn` and by OpenSeesPy under the 1940 El Centro record, with the
same Newmark average-acceleration method, time step, and damping. (a) Force–deformation response of a bilinear SDF
system with a period of 0.5 s; the markers show every twelfth step of OpenSeesPy. (b) Roof displacement of the
five-story building of Chopra's Example 13.8.2 with bilinear stories. (c) Largest difference between the two programs
at each time step, divided by the peak response.\label{fig:verification}](paper/figure_verification.png)

# Research impact statement

`structdyn` is the dynamic analysis engine of a study by the author, available as a preprint [@Mandal2026agent], in
which large language model agents analyze and design reinforced concrete frames by calling engineering tools. Ten of
its 27 benchmark cases ask for a dynamic analysis: modal analysis in three, response spectrum analysis in five, and
response history analysis in two. `structdyn` computes these analyses both for the agents and for the reference
solutions that score them. For a three-dimensional frame imported from SAP2000 and ETABS, the preprint reports that
the first three periods agree with those of the two programs within 0.0001 %.

The cases, the tool logs of all 459 runs, and the source code used are archived on Zenodo [@Mandal2026archive], so
that this use can be checked. Each of the ten cases has eight runs in which an agent completed a dynamic analysis with
`structdyn`.

Four other open-source packages by the same author call `structdyn`. `fem2d` and `fem3d` use it for the modal and
response spectrum analysis of frames, `struct_link` for modal analysis in comparisons with SAP2000 and ETABS, and
`struct_agent` for modal, response spectrum, and response history analysis.

The library has been developed in a public repository since March 2025. It has releases on PyPI and Zenodo,
documentation, a changelog, contribution guidelines, and tests that run on Linux, Windows, and macOS. In July 2026, a
public issue reported that the MDF solvers could not be reached through the package namespace, and version 0.7.6 with
the correction appeared on PyPI on the same day.

# AI usage disclosure

Generative AI tools were used in the development of `structdyn` and in the preparation of this paper. Gemini 3.8 Flash
and, from December 2026, Gemini Neon (Google) provided most of the assistance with the code: code generation,
refactoring, tests, and docstrings. ChatGPT (OpenAI; used in mid-2026, version not recorded) assisted with code
cleaning and documentation. Claude Opus 5.5 (Anthropic), used through Claude Code, assisted with refactoring, tests,
documentation, the continuous integration, and the verification scripts, and drafted this paper. Claude Opus 5.6
revised the paper, corrected the tests, the continuous integration, and the documentation, and checked the statements
of the paper against the code and the archived results. The author defined the scope and architecture of the library,
made the core design decisions, reviewed and validated all AI-assisted code and text, and verified the results with
the test suite and the independent solutions described above.

# Acknowledgements

The bundled ground-motion records are from the PEER NGA-West2 database [@Ancheta2014], except the El Centro record
tabulated by @Chopra2017. This work received no specific funding.

# References
