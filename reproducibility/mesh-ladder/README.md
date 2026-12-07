# Local four-qubit electrostatic mesh screen

The same ideal chip was meshed at three resolutions on an Apple Silicon Mac
with 16 GiB of memory. Stock Palace v0.15.0 (`b676277`) ran all fourteen
ground-referenced terminal excitations on two Open MPI 5.0.9 ranks. The
coarsest mesh had 36,846 input tetrahedra. Palace bisected it to 36,876 during
boundary preprocessing. The medium and fine meshes had 59,999 and 121,184
tetrahedra, respectively.

The attached terminal-C tables are in farads and use the terminal order in
`results.json`. The study reduces them to a seven-mode differential
charging-energy matrix in GHz. Each adjacent comparison uses the finer result
as the denominator. The screen requires a relative Frobenius difference of
at most 2% for each matrix and a relative difference of at most 2% for each
charging-energy diagonal entry. Nearest-neighbor charging-energy changes are
also recorded in MHz.

First-order and second-order finite elements were compared on identical
tetrahedral meshes. The second-order run used full assembly. Both orders exceeded
the 2% threshold. On the medium-to-fine interval, the terminal-capacitance
and differential charging-energy differences fell from 13.02% and 10.98%
at first order to 5.59% and 5.29% at second order. The largest second-order
charging-energy diagonal change was 7.84% at `q1`. These tables support a
local numerical diagnostic. Palace v0.18.0 was used for the separate refined
study below.

To regenerate the inputs, use `python -m emulateqpu.fullwave.mesh_study prepare`
with `--order 1` for the first-order study or `--order 2 --full-assembly` for
the second-order study. The `mesh_study run` command accepts `--diagnostic` for
local development builds and `--mpi-ranks 2 --launcher mpirun` with a direct
Palace executable. Use `mesh_study analyze` to produce a fresh report. The
saved tables can also be checked without Palace by running the adjacent
`replay.py` script in the installed project environment with the `physical`
extra. The replay verifies the saved table hashes and recalculates the metrics.

## Pinned refined P2 study

The three levels used the original grounded-terminal geometry, Gmsh 4.15.2,
and Palace v0.18.0 at P2 with full assembly and two MPI ranks. All levels
completed. Both intervals exceeded the three 2% limits.
[Refined mesh qualification report](refined-p2/mesh-report.json)

Run `python reproducibility/mesh-ladder/replay.py` from the repository root.
It checks each native `terminal-C.csv` against the SHA-256 in the report and
recomputes the terminal-capacitance and charging-energy matrices, the
interval metrics, and the isolated frequency shifts. The saved evidence
supports replay of the numerical comparison. To rerun the field solves,
prepare the legacy geometry with `--legacy --ladder refined --full-assembly`
and use the pinned Palace executable and build manifest.
[Workstation instructions](../../docs/MESH_QUALIFICATION.md#run-on-a-workstation)

## Separate size changes

With the medium edge setting fixed at 5.8 µm, reducing the bulk target
from 0.285 to 0.23 mm produced a 252,558-tetrahedron mesh. Its native
Palace v0.18.0 solve completed all fourteen terminals. The next comparison
holds the finer bulk target fixed and changes the edge target to 4.2 µm,
using the retained 471,271-tetrahedron fine case.

| Step | Change in terminal capacitance | Change in differential charging energy | Fixed-`EJ` q1 shift |
| --- | ---: | ---: | ---: |
| Bulk target, with edge fixed at 5.8 µm | 11.35% | 10.83% | +218.6 MHz |
| Edge target, with bulk fixed at 0.23 mm | 2.29% | 2.33% | +56.8 MHz |
| Both targets, medium to fine | 13.86% | 12.89% | +275.4 MHz |

The bulk step contributed 79% of the q1 frequency change along this path,
and moved all seven modes by +196 to +251 MHz. The subsequent edge step
moved them by +35 to +57 MHz. These comparisons diagnose the studied
settings and leave the electrostatic mesh unqualified. The reverse-order
case at the medium bulk setting reached its 600 s wall limit, so the
four-case interaction estimate remains incomplete.
[Axis evidence](refined-axes/axis-evidence.json)

## Local island-box refinement

Both local cases completed all fourteen terminals with the same pinned
Palace v0.18.0 P2 solver. They retain the 0.285 mm far-bulk setting and
5.8 µm edge setting. The 85 µm box has 220,412 tetrahedra and the 60 µm
box has 257,174, compared with 471,271 for the globally refined fine case.

| Comparison | Terminal capacitance change | Differential charging energy change | Largest charging energy diagonal change | Fixed-`EJ` q1 shift |
| --- | ---: | ---: | ---: | ---: |
| Medium → 85 µm island box | 11.29% | 10.80% | 12.65% | +223.1 MHz |
| 85 → 60 µm island box | 1.16% | 1.23% | 1.33% | +26.0 MHz |
| 60 µm island box → globally refined fine | 1.20% | 1.16% | 1.41% | +26.2 MHz |

The two finer comparisons meet the historical 2% limits. They test these
local settings. A qualification ladder still needs to establish stability
against further changes in the box extent and far-field mesh.
The saved-capacitance replay verifies the native tables and recalculates
the comparisons. [Island-box evidence](refined-island-box/mesh-evidence.json)

## Three-level extrapolation

The extended studies vary the island-box and conductor-edge targets on
separate paths. They reuse the completed Palace v0.18.0 P2 runs and hold the
junction energies and idle biases fixed. The reported limits use
$y(h)=y_0+A h^p$ with the actual mesh-size ratios. A limit is reported only
when the three values support a positive order and a monotone trend.
[Workstation commands](../../docs/MESH_QUALIFICATION.md#three-level-extrapolation)

The 42 µm island-box mesh has 357,247 tetrahedra and completed all fourteen
terminals in 7.4 minutes. The 60→42 µm step changed terminal capacitance by
1.00% and differential charging energy by 1.05% in relative Frobenius norm.
The largest charging-energy diagonal change was 1.14%. `q1` moved up by
23.3 MHz to 4.634 GHz. Its fitted order is 0.38, which gives a conditional
estimate of another +159 MHz from the 42 µm mesh. Five of the six
nearest-neighbor charging terms reversed direction over the three levels.
The three-level circuit model also gives nonmonotonic `q1–q2` static ZZ.
Its `q2–q3` static ZZ decreases by 8.35 kHz on the last step, larger than
the preceding 6.51 kHz decrease, which rules out a positive-order fit.
[Island-box extrapolation](refined-extrapolation/island-box-evidence.json)

At the fixed 0.23 mm bulk target, a 3.0 µm edge target produced 1,284,547
tetrahedra and exceeded the 800,000-cell cap. The 3.8 µm target produced
678,129 tetrahedra and completed all fourteen terminals in 10.6 minutes.
The 4.2→3.8 µm step changed terminal capacitance by 0.85% and differential
charging energy by 0.91%, with a largest diagonal change of 1.42%. `q1`
rose by another 24.3 MHz to 4.661 GHz. The 56.8 and 24.3 MHz increments,
at the two unequal refinement ratios, rule out a positive order for
`q1`. All six nearest-neighbor charging terms reversed direction. The
adjacent-pair ZZ samples either reversed direction or failed the
positive-order condition, with a last-step change of −16.7 kHz for
`q2–q3`. [Edge extrapolation](refined-extrapolation/edge-evidence.json)

Both final intervals pass the 2% screen. The slow and nonmonotonic
changes leave the electrostatic mesh unqualified. Replay verifies the
native capacitance table hashes and recomputes the interval changes and
extrapolations for both axes.
