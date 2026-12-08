# EmulateQPU-4Q

[![CI](https://github.com/syedshubha/EmulateQPU-4Q/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/syedshubha/EmulateQPU-4Q/actions/workflows/ci.yml)

EmulateQPU-4Q simulates microwave control and readout for a superconducting chip
with four transmons and three tunable couplers. Run pulse experiments on a CPU,
export layouts as GDSII, or generate Gmsh meshes and Palace solver inputs for
electromagnetic studies.

![Top views of the four-qubit reference die with dedicated and shared readout feedlines](docs/figures/reference-die-layouts.svg)

The two CAD layouts use the same four transmons, three tunable couplers, and
four readout resonators. Dedicated readout uses 15 signal pads. Shared readout
uses nine. [Reference die and carrier](docs/REFERENCE_HARDWARE.md)

Circuit demos use assumed parameters. Mounted-device RF port convergence,
readout linewidths, and hardware calibration remain open.
[Qualification protocol](docs/FULLWAVE.md#qualify-predictions-for-the-mounted-assembly)

## At a glance

| Check | Result |
| --- | --- |
| Test suite | Unit, integration, and six physics reference checks on Linux, macOS, and Windows in CI |
| Transmon spectra against scqubits 4.3.1 | Largest level difference 9 × 10⁻¹⁴ GHz over three EC/EJ pairs |
| Pulse dynamics against QuTiP 5.3.1 | Largest state-amplitude difference 4 × 10⁻¹² for a driven three-mode model (27 states) |
| Four-channel pulse-to-IQ benchmark | All 5 checks pass in about 13 s on a 2-vCPU cloud VM; a 7 ns pulse raises q0's \|1⟩ population from 5 × 10⁻⁷ to 0.33 |
| Coupler tuning on the four-qubit chain | Detuning coupler c01 lowers q0–q1 static ZZ from 3.4 kHz to 0.45 Hz while q1–q2 stays at 0.13 kHz |

The physics rows use the assumed, uncalibrated circuit parameters noted above.

![Four-qubit chain with coupler c01 swept: mode frequencies and residual ZZ versus coupler flux](docs/figures/coupler-sweep.svg)

Regenerate the figure and its data with
`uv run --locked --with matplotlib python docs/figures/render_coupler_sweep.py`.

## Quickstart

Use Python 3.11 or later and `uv` from a source checkout. The four-channel
pulse-to-IQ benchmark runs on a CPU without an electromagnetic solver.
Use a fresh output directory for each run.

```sh
uv sync --locked
uv run --locked python -m emulateqpu.pulse_to_iq pulse-to-iq-run
```

Look for `PASS` and five check results. The benchmark writes
`pulse-to-iq-run/pulse-to-iq.json` with simulated IQ and classified probabilities.
In the bundled fixture, a microwave pulse on `q0` raises its simulated `|1⟩`
population by about 33 percentage points relative to matched idle.
The benchmark also checks that the same seed reproduces the IQ samples.

### Run an editable circuit experiment

```sh
uv run --locked emulateqpu init --example four-qubit --output experiment
uv run --locked emulateqpu plan experiment/request.json
uv run --locked emulateqpu run experiment/request.json --output run
uv run --locked emulateqpu inspect run
```

Look for `COMPLETE` in the inspection output. On a fresh run, state populations
and joint measurement probabilities are in
`run/tasks/task-0000/attempt_0001/output/result.json`. Edit
`experiment/request.json` to change the pulse amplitude, carrier frequency,
phase, or initial state and run again in a new directory. Add a `noise`
object for seeded T1, T2, thermal excitation, white flux noise, or weak-defect
loss. [Noise parameters and Slurm studies](docs/HPC.md#chain-noise-and-trajectory-studies)

### Replay a calibrated simulator gate

```sh
uv run --locked emulateqpu gates demo --gate cz --qubits q0 q1 --output cz-request.json
uv run --locked emulateqpu run cz-request.json --output cz-run
```

The gate demo uses an assumed circuit with above-qubit couplers and direct
qubit–qubit coupling. The bundled library also supplies X and SX pulses and can
compile a supported OpenQASM or IQM circuit into a pulse experiment.
[Gate calibrations and input formats](docs/GATES.md)

For a fixed-frequency pair, `emulateqpu gates demo --gate ecr --output ecr.json`
compiles a calibrated microwave echo for all four dressed inputs.
[ECR pulse model and replay](docs/ECR.md)

## Verification and limits

| Check | Evidence |
| --- | --- |
| Exact idle propagation | A 100 ns wait on the 2,187-state model with 16 inputs took 0.294 s on first use and 2.45 ms with the spectrum cached. The maximum state-amplitude difference from DOP853 was 3.54 × 10⁻¹¹ on one numerical thread. |
| Circuit simulation | CI runs on Linux, macOS, and Windows. `just reference` compares transmon spectra and ZZ against scqubits, and microwave and flux-pulse dynamics against QuTiP. [CI workflow](.github/workflows/ci.yml) |
| Electrostatic mesh convergence | The saved-data replay verifies capacitance table hashes and recomputes mesh differences without Palace. The original single-readout geometry exceeded its 2% convergence thresholds at both element orders. [Mesh study and replay](reproducibility/mesh-ladder/README.md) |
| Slurm execution | A single-node pilot matched five circuit results to serial execution and recovered a killed worker in a separate run. [Pilot and recovery](docs/HPC.md#circuit-study-arrays) |

## Export the reference chip layouts

```sh
uv sync --locked --extra physical
uv run --locked --extra physical python -m emulateqpu.fullwave layout ../4q-dedicated --hardware --readout-topology dedicated
uv run --locked --extra physical python -m emulateqpu.fullwave layout ../4q-shared --hardware --readout-topology shared
```

Each export includes `layout.gds` and `design.json` with geometry, connectivity,
and assumptions. The README figure comes from the same layouts. Regenerate it
with `uv run --locked --extra physical python docs/figures/render_reference_layout.py`.

The field workflow documents Gmsh and Palace input generation, matched
readout-isolation comparisons, mounted assemblies, and static SQUID flux
extraction. [Field workflow](docs/FULLWAVE.md) ·
[Layout controls and isolation comparison](docs/FULLWAVE.md#adjust-the-layout-and-compare-isolation) ·
[Mounted XY junction-voltage transfer](docs/DRIVE_TRANSFER.md) ·
[Slurm field jobs](docs/HPC.md) · [Hardware references](docs/HARDWARE_REFERENCES.md)

## Run an experiment from field extraction

```sh
uv run --locked python -m emulateqpu.fullwave from-extraction reduction extracted-experiment
uv run --locked emulateqpu run extracted-experiment/experiment.json --output extracted-run
```

The builder uses the field reduction to bind signed drive-line coefficients
and fit the idle junction energies. It can also use a matched static
flux-transfer matrix and field-identified readout modes.
[Extraction inputs and model scope](docs/FULLWAVE.md#connect-the-rf-model-to-the-pulse-engine)

Set `shots` in a chain request to sample mid-circuit measurements and return
counts, per-shot IQ and feedback histories. Persistent finite-Fock trajectories
also retain photons through later pulses and can monitor a shared loss port.
[Finite shots](docs/READOUT_MEMORY.md#run-finite-shots) ·
[Persistent feedline readout](docs/READOUT_MEMORY.md#acquire-a-persistent-feedline-signal) ·
[Public reference data](docs/READOUT_CALIBRATION.md)

## Measure electrostatic mesh convergence

```sh
uv run --locked --extra physical python -m emulateqpu.fullwave.mesh_study prepare mesh-ladder --full-assembly
```

This creates three meshes with identical geometry and terminal order. Use
`mesh_study run` to solve each level with Palace and `mesh_study analyze` to
compare terminal capacitances and differential charging energies. The published
local diagnostic uses the original one-readout layout and includes the matrices
and run conditions from that design.
[Mesh qualification](docs/MESH_QUALIFICATION.md) ·
[Local mesh results](reproducibility/mesh-ladder/README.md)

Recalculate the published mesh differences from the saved capacitance tables.

```sh
uv run --locked --extra physical python reproducibility/mesh-ladder/replay.py
```

## Architecture

```mermaid
flowchart TD
    C[Circuit request] --> P[Validate and plan resources]
    P --> T[Finite pulse engine]
    T --> R[State, population and measurement results]
    G[Chain CAD] --> M[Gmsh mesh and Palace inputs]
    M --> N[Palace on one local rank or Slurm]
    N --> Q[Field and mesh qualification]
    Q --> F[EPR spectrum and weak-drive response]
    N --> E[Electrostatic capacitance and line coefficients]
    E --> L[Electrostatic mesh convergence]
    Q --> B[Experiment from extraction]
    E --> B
    B --> C
```

## Development and provenance

Run `just test` for the core and field workflow tests.
[Contributing](CONTRIBUTING.md)

This standalone project adapts EmulateQPU's pulse engine, chip geometry, and field
workflow for the four-qubit designs above. Software uses Apache-2.0. Original
documentation and numerical benchmark data use CC BY 4.0.
[Notice](NOTICE) · [License](LICENSE.md) · [Dependency licenses](THIRD_PARTY.md)
