# Four-qubit electrostatic mesh qualification

Each study binds one four-qubit chip geometry across all three levels. New
studies default to the four-resonator, dedicated-feedline layout. Pass
`--readout-topology shared` to `prepare` for the shared-feedline layout, or
`--legacy` for the
original single-readout layout used in the published diagnostic. The PEC
enclosure, silicon substrate, terminal inventory, and junction capacitances
are fixed within each study. All layouts have fourteen island terminals. The
four-resonator layouts also solve for the drive pads, resonators, and feedlines
as electrostatic terminals. Gmsh
refines near the island edges, the junction sheets, the drive pads, and the
readout conductors. Each level uses its edge target inside a 6 µm band and
transitions toward its bulk target over 90 µm from the edges. The three meshes
are generated separately. [Gmsh size field reference](https://gmsh.info/doc/texinfo/gmsh.html#Mesh-size-fields)

| Level | Edge target | Bulk target | Dedicated-layout tetrahedra | Original layout tetrahedra |
| --- | ---: | ---: | ---: | ---: |
| `ladder-coarse` | 18 µm | 0.55 mm | 113,975 | 36,846 |
| `ladder-medium` | 12 µm | 0.44 mm | 193,128 | 59,999 |
| `ladder-fine` | 8 µm | 0.35 mm | 380,108 | 121,184 |

These are input mesh counts observed with Gmsh 4.15.2.

The refined ladder starts at the standard fine setting, then reduces the edge
targets to 5.8 and 4.2 µm and the bulk targets to 0.285 and 0.23 mm. Select it
with `--ladder refined` on `prepare` or `register` and use levels
`ladder-refined-coarse`, `ladder-refined-medium`, and `ladder-refined-fine`
when launching runs. This starts a new study with the same 2% gates and preserves
the standard ladder and its reports. Gmsh 4.15.2 generated 121,184, 188,517,
and 471,271 tetrahedra for the three refined meshes on the original layout.
The finer levels may require higher memory and wall-time limits.

## Run on a workstation

Install the optional physical dependencies. Use a new directory on each attempt so the mesh files, native logs, and failed runs remain available. Preparation records the exact mesh, geometry, and config hashes and the acceptance criteria before any solver runs.

```sh
uv sync --locked --extra physical
work=$(mktemp -d /tmp/qpu4-mesh.XXXXXX)
uv run --locked --extra physical python -m emulateqpu.fullwave.mesh_study \
  prepare "$work/study" --full-assembly
```

Use the direct Palace v0.18.0 CPU executable built from commit `b92aef83ecfe6d360c4b3d83e2122986297f6778`. Supply the build record as JSON with `source_commit` and `executable_sha256` for that executable. Preserve the source checkout/build record alongside the report. The direct executable can use one rank or a local MPI launcher. The `--full-assembly` setting freezes `Solver.PartialAssemblyOrder=3` at P2. Full assembly can trade higher memory use for lower solve time. Omit the flag at preparation for Palace's default assembly. [Pinned Palace configuration schema](https://github.com/awslabs/palace/blob/b92aef83ecfe6d360c4b3d83e2122986297f6778/scripts/schema/config-schema.json#L345-L350)

```sh
for level in ladder-coarse ladder-medium ladder-fine; do
  uv run --locked --extra physical python -m emulateqpu.fullwave.mesh_study \
    run "$work/study" "$level" \
    --executable /opt/palace/bin/palace-arch.bin \
    --build-manifest /opt/palace/build.json \
    --mpi-ranks 2 --launcher mpirun --memory-mb 8192 --wall-time-s 600
done
uv run --locked --extra physical python -m emulateqpu.fullwave.mesh_study \
  analyze "$work/study" "$work/report"
```

The launcher retains stdout, stderr, elapsed time, observed peak memory, and native output per level. The analyzer verifies the recorded build, rank/thread settings, inputs, outputs, terminal solve count, and zero solution-adaptive iterations. A wall-time or memory stop leaves that level incomplete. Palace may bisect elements at under-resolved interior boundaries during geometric preprocessing. Any change in effective tetrahedron count must match the exact adjustment Palace reports in its log, and the effective counts must increase across the ladder. [Palace preprocessing source](https://github.com/awslabs/palace/blob/b92aef83ecfe6d360c4b3d83e2122986297f6778/palace/utils/geodata.cpp#L3222-L3236)

For laptop diagnostics, prepare the same meshes with `--order 1` or use another local Palace build. Pass `--diagnostic` to each `run` under those conditions. `register` can also freeze pre-generated ladder cases, and `analyze --diagnostic-unbound` can read an earlier standard local launcher receipt. Use the same `--order` and `--full-assembly` choices with `register` that were used for preparation. For Palace wrappers that split paths at spaces, use a scratch path without spaces or a direct executable. Diagnostic results carry a separate status and cannot certify the P2 pinned configuration.

## Interpret the report

The analyzer compares the complete terminal capacitance matrix $C$. It uses
the 14 × 14 island block, fixed junction capacitances, and a linear solve to
evaluate the 7 × 7 differential charging-energy matrix $E_C/h$ in GHz. It
checks the terminal inventory, finite entries, reciprocity, the Maxwell
capacitance sign convention, and positive definiteness. It screens both
successive mesh intervals with the same registered limits.

| Quantity | Limit for each interval |
| --- | ---: |
| Frobenius norm of the terminal $C$ change, divided by the refined matrix norm | 2% |
| Frobenius norm of the differential $E_C/h$ change, divided by the refined matrix norm | 2% |
| Largest relative change among the seven diagonal $E_C/h$ entries | 2% |

The report also retains each matrix, the diagonal changes by mode, and signed off-diagonal $E_C/h$ changes in MHz for consecutive qubit–coupler pairs. Each interval includes `fixed_EJ_local_f01`, the isolated cosine-transmon transition computed at the design's junction energy on both meshes. This reports sensitivity to the charging energy alone. A failed or incomplete study writes `mesh-report.json` and exits with status `2`. Only a completed preregistered P2 study with verified source binding and both intervals below every limit sets `electrostatic_mesh_qualified` to `true`. Underlying modes, electromagnetic response, and measurements have separate acceptance criteria. [Electrodynamic workflow](FULLWAVE.md)

The 2% screen measures changes between sampled meshes. Estimating the error
remaining on the finest mesh requires additional convergence evidence.

## Local diagnostic result for the original layout

Gmsh 4.15.2 generated all three levels on an Apple M1. Palace v0.15.0 (`b676277`), at P1 with two MPI ranks, completed all fourteen terminal solves at each level. Palace added 30 tetrahedra to the coarse mesh during geometric preprocessing and reported zero solution-adaptive iterations on all levels. The diagnostic result was `DIAGNOSTIC_NOT_CONVERGED`.

| Interval | Terminal $C$ change | Differential $E_C/h$ change | Largest diagonal change | Largest nearest-neighbor change |
| --- | ---: | ---: | ---: | ---: |
| Coarse → medium | 20.16% | 17.03% | 20.84% | 1.541 MHz |
| Medium → fine | 13.02% | 10.98% | 16.33% | 0.958 MHz |

A full-assembly P2 run with the same local Palace build also completed. The
medium-to-fine changes were 5.59% for terminal capacitance, 5.29% for the
differential charging-energy matrix, and 7.84% for the largest diagonal
change. The three values exceeded the 2% limits. The laptop screen records
both solver configurations, mesh counts, and capacitance tables. [Mesh screen evidence](../reproducibility/mesh-ladder/README.md)

The largest P2 diagonal change was on `q1`. With the design's fixed
$E_J/h=14.2$ GHz, the isolated cosine-transmon transition changed from
4.041 to 4.202 GHz (+161 MHz) between those two meshes.

## Refined legacy pilot

Pinned Palace v0.18.0 completed all fourteen terminal solves at each level
with P2 full assembly and two MPI ranks. The 471,271-tetrahedron finest
level took 362 s with 3.86 GiB observed peak memory.

| Interval | Edge targets | Terminal $C$ change | Differential $E_C/h$ change | Largest diagonal change |
| --- | ---: | ---: | ---: | ---: |
| 121,184 → 188,517 tetrahedra | 8.0 → 5.8 µm | 5.93% | 6.00% | 7.50% (`q1`) |
| 188,517 → 471,271 tetrahedra | 5.8 → 4.2 µm | 13.86% | 12.89% | 14.51% (`c01`) |

On the second interval, `q1`'s diagonal charging energy changed by 12.06%.
Its fixed-junction-energy transition rose from 4.362 to 4.637 GHz
(+275 MHz). Both intervals exceeded all three 2% thresholds. The report
records `NOT_CONVERGED` and `electrostatic_mesh_qualified: false`.
[Report and terminal-capacitance replay](../reproducibility/mesh-ladder/README.md#pinned-refined-p2-study)

## Separate bulk and edge sensitivity

The legacy medium-to-fine interval changes both the edge target and the
volume target. The axis diagnostic retains those two endpoint cases and
generates two additional meshes. One uses a 5.8 µm edge target and 0.23 mm
bulk target. The other uses a 4.2 µm edge target and 0.285 mm bulk target.
Gmsh still generates an independent mesh for each pair of settings.

```sh
python -m emulateqpu.fullwave.mesh_axes prepare refined-legacy/study axis-study
for axis in bulk edge; do
  python -m emulateqpu.fullwave.mesh_axes run axis-study "ladder-axis-$axis" \
    --executable /opt/palace/bin/palace-arch.bin \
    --build-manifest /opt/palace/build.json --mpi-ranks 2 --launcher mpirun
done
python -m emulateqpu.fullwave.mesh_axes analyze axis-study axis-report
```

The report checks the same geometry, solver settings, build, execution
receipts, and terminal inventory across all four cases. It measures each
axis at both settings of the other axis, and reports the matrix interaction
`C(fine) - C(bulk-only) - C(edge-only) + C(medium)`. The comparison tests
sensitivity to the two size settings over this interval. It can establish
whether either setting dominates that comparison. Mesh qualification still
requires a subsequent passing ladder.

## Refine the volume around the islands

`mesh_axes prepare --island-box` adds two local volume-refinement cases.
Both retain the medium mesh's 5.8 µm edge target and 0.285 mm far-bulk
target. They combine the existing edge-size field with a Gmsh box around
the island footprints. The box extends 180 µm beyond the outer footprints
in the chip plane, 220 µm into the substrate, and 180 µm into the enclosure
above the chip. Its transition to the far-bulk size spans 80 µm. The two
island-box size limits are 85 and 60 µm.
[Gmsh mesh size fields](https://gmsh.info/doc/texinfo/gmsh.html#Mesh-size-fields)

```sh
python -m emulateqpu.fullwave.mesh_axes prepare refined-legacy/study island-study --island-box
for level in ladder-island-box ladder-island-box-fine; do
  python -m emulateqpu.fullwave.mesh_axes run island-study "$level" \
    --executable /opt/palace/bin/palace-arch.bin --build-manifest /opt/palace/build.json \
    --mpi-ranks 2 --launcher mpirun --wall-time-s 1200
done
python -m emulateqpu.fullwave.mesh_axes analyze island-study island-report
```

The report compares the two local meshes with each other and with the
historical medium and globally refined fine meshes. A small change between
the local sizes tests sensitivity within the chosen box. Convergence also
depends on the box extent and the retained far-field size.
[Native island-box comparison](../reproducibility/mesh-ladder/README.md#local-island-box-refinement)

### Three-level extrapolation

Extend each registered axis study with one finer mesh. The island-box ladder
uses 85, 60, and 42 µm targets at fixed edge, far-bulk, and box-extent settings.
The conductor-edge ladder uses 5.8, 4.2, and 3.8 µm targets at the fixed 0.23 mm
bulk setting. It reuses `ladder-axis-bulk` and `ladder-refined-fine`.
Use the same Palace executable and MPI settings as the source runs.

```sh
python -m emulateqpu.fullwave.mesh_axes extend island-study island-extension
python -m emulateqpu.fullwave.mesh_axes extend axis-study edge-extension
python -m emulateqpu.fullwave.mesh_axes run island-extension ladder-island-box-ultrafine \
  --executable /opt/palace/bin/palace-arch.bin --build-manifest /opt/palace/build.json \
  --mpi-ranks 2 --launcher mpirun --wall-time-s 1800
python -m emulateqpu.fullwave.mesh_axes run edge-extension ladder-axis-edge-fine-bulk \
  --executable /opt/palace/bin/palace-arch.bin --build-manifest /opt/palace/build.json \
  --mpi-ranks 2 --launcher mpirun --wall-time-s 3600
python -m emulateqpu.fullwave.mesh_axes analyze island-extension island-extrapolation
python -m emulateqpu.fullwave.mesh_axes analyze edge-extension edge-extrapolation
```

After verifying the three solve receipts and increasing tetrahedron counts,
the analyzer fits $y(h)=y_0+A h^p$ with $p>0$ using the actual size ratios.
For each fixed-$E_J$ local transition, charging-energy diagonal, and
nearest-neighbor charging term, the report gives the fitted order, the limit,
and the signed shift from the finest mesh to the limit. It also fits static
ZZ between adjacent data qubits from the dressed energy combination
$E_{11}-E_{10}-E_{01}+E_{00}$ with other data qubits in zero. This calculation
uses the design's fixed idle junction energies and biases, the extracted
charging matrix for each mesh, and the full $3^7$ tensor product of three
local levels per mode. The report records the minimum dressed-state overlap
with its assigned bare state for each mesh. A fit requires both
changes to have the same sign and a ratio consistent with a positive order.
When changes reverse direction or the ratio cannot support a positive order,
the report records the observed values and the fit status. Three points
determine the three fit parameters, so the extrapolation estimates the
remaining sensitivity along the chosen axis without validating the power-law
model or certifying mesh convergence. Sensitivity to the box extent, far-field
resolution, and combinations of refinement settings remains separate.
[Palace results and saved-table replay](../reproducibility/mesh-ladder/README.md#three-level-extrapolation)

### Measure order sensitivity on the same meshes

Use each extended axis study as the input to a fixed-mesh P3 diagnostic.
Preparation copies the registered mesh and checks its SHA-256 against P2.
It changes only `Solver.Order` from 2 to 3. With the retained
`PartialAssemblyOrder=3`, Palace uses full assembly for P2 and partial
assembly for P3. Use the source-pinned executable and the same MPI rank and
thread settings as the P2 run.

```sh
for axis in island edge; do
  python -m emulateqpu.fullwave.mesh_order prepare "$axis-extension" "$axis-p3"
  python -m emulateqpu.fullwave.mesh_order run "$axis-p3" \
    --executable /opt/palace/bin/palace-arch.bin --build-manifest /opt/palace/build.json \
    --mpi-ranks 2 --launcher mpirun --memory-mb 10240 --wall-time-s 5400
  python -m emulateqpu.fullwave.mesh_order analyze "$axis-p3" "$axis-p3-report"
done
```

`mesh-order-report.json` compares native terminal tables after validating both
receipts, the effective mesh preprocessing, and the terminal solve inventory.
It gives the changes in capacitance, charging energy, fixed-$E_J$ frequency,
and static ZZ at the design idle biases. Resource stops appear as `INCOMPLETE`.
The P2-to-P3 change measures order sensitivity on a fixed mesh. An error bound
requires additional mesh and order evidence.

### Extend a fixed mesh to P4

Use the same registered P2 axis extension and its completed P3 study. The
capacitance-only option skips the flux-error projection with adaptation
disabled by setting its separate relative tolerance to 2. The potential
solver keeps its original tolerance. Palace computes the terminal matrix
from the potential solutions. The resulting tables support capacitance
comparisons and exclude estimator-based conclusions. [Pinned Palace driver](https://github.com/awslabs/palace/blob/b92aef83ecfe6d360c4b3d83e2122986297f6778/palace/drivers/electrostaticsolver.cpp#L59-L118)

```sh
python -m emulateqpu.fullwave.mesh_order prepare island-extension island-p4 --order 4 --capacitance-only
python -m emulateqpu.fullwave.mesh_order run island-p4 \
  --executable /opt/palace/bin/palace-arch.bin --build-manifest /opt/palace/build.json \
  --mpi-ranks 4 --launcher mpirun --memory-mb 10240 --wall-time-s 7200
python -m emulateqpu.fullwave.mesh_order analyze island-p4 island-p4-report --p3 island-p3
```

The three-order report checks mesh preprocessing, solver build, and thread
counts, and records the MPI rank count for every order. For each observable
it reports the P2→P3 and P3→P4 increments. Resolved, same-sign increments
with a ratio below one support a conditional geometric decay fit in element
order. The report also tests a separate inverse-order power law. It reports
unresolved or noncontracting increments without a geometric estimate. The
1 Hz numerical floor applies to fit reporting. Three samples determine
each available fit exactly, so their agreement and limits remain conditional.
The report also includes the minimum eigenvalue of each coarse-to-fine
capacitance-matrix difference as a check on the Dirichlet-energy ordering.

### Adaptive q1 probe

A separate one-step Palace v0.18.0 probe drove the two q1 islands in
turn and grounded the other terminals. On the original 188,517-cell
medium mesh, 99.6% of the squared error indicator was inside the island
box, which contained 42.8% of tetrahedron centroids. The indicator
concentrates at the chip plane near q1, with 25.6% of its squared norm
in the substrate. Palace marked 823 tetrahedra for 55% of the indicator
and added 39,378 tetrahedra after conforming refinement. The indicator
norm fell from 0.550 to 0.407, and the two terminal self-capacitances
shifted from 168.92 and 167.71 fF to 158.75 and 158.85 fF.

This probe localizes the estimator for those two excitations. Palace
v0.20.0 changes the estimator near interfaces between materials, so
the distribution is specific to the source-pinned v0.18.0 probe.
[Palace v0.20.0 changes](https://github.com/awslabs/palace/releases/tag/v0.20.0)
