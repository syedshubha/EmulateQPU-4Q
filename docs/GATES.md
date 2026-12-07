# Calibrated gate demo

The gate demo is an assumed four-transmon circuit with three tunable couplers.
The data-mode bare targets are 4.81, 5.27, 4.91, and 5.42 GHz. The couplers idle
at 6.35, 6.48, and 6.61 GHz. Each adjacent data pair has a direct charging
coupling and a coupler-mediated path. The negative detuning of the data modes
from the coupler gives the mediated exchange the opposite sign to the direct
exchange at idle. The demonstration takes its circuit topology from this
principle. Its charging and junction parameters are assumed.
[Sung et al., Phys. Rev. X 11, 021058 (2021)](https://doi.org/10.1103/PhysRevX.11.021058).

The model retains three local levels for each of the seven modes and uses
all 2,187 product states. Bare qubit–coupler exchange is 125 MHz. Direct
exchange is about 12 MHz. The idle nearest-neighbor dressed ZZ magnitude
ranges from 37 to 57 kHz. Increasing the positive SQUID flux lowers the
coupler frequency, strengthening the conditional phase during the gate.

## Replay an isolated gate

```sh
uv run --locked emulateqpu gates demo --gate cz --qubits q0 q1 --output cz-request.json
uv run --locked emulateqpu run cz-request.json --output cz-run
```

Select `--gate x --qubits q0` or `--gate sx --qubits q0` to replay a DRAG
microwave gate. Each replay propagates all 16 dressed computational inputs
with the full carrier and reports unconditional average gate fidelity and
dressed-computational leakage. The bundled library records these metrics, the
pulse parameters, and the single-qubit output phases. CZ records also include
the conditional phase in each spectator configuration. The gate fits apply to
the coherent finite circuit. Mesh qualification, local-level convergence,
hardware calibration, and transfer of a waveform from another device require
their own evidence.

| Gate | Duration (ns) | Unconditional fidelity |
| --- | ---: | ---: |
| X on q0 through q3 | 24.00 | 99.9705–99.9872% |
| SX on q0 through q3 | 20.00 | 99.9968–99.9970% |
| CZ on q0–q1 | 80.00 | 99.9739% |
| CZ on q1–q2 | 85.99 | 99.9766% |
| CZ on q2–q3 | 76.29 | 99.9514% |

Across all three CZ fits and all four spectator configurations per fit, the
largest conditional-phase error from π is 0.0037 rad.

## Compile OpenQASM

Save the following as `bell.qasm`.

```qasm
OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
h q[0];
cx q[0], q[1];
c = measure q;
```

```sh
uv run --locked emulateqpu gates compile bell.qasm --output bell-request.json
uv run --locked emulateqpu run bell-request.json --output bell-run
```

The compiler supports a straight-line OpenQASM 2.0 and 3.0 subset. It maps
register indices to data labels in declaration order. It supports local
`id`, `x`, `y`, `z`, `h`, `s`, `sdg`, `t`, `tdg`, `sx`, `sxdg`,
`rx`, `ry`, `rz` and adjacent calibrated `cz` and `cx` gates. Terminal
measurements, barriers, and OpenQASM 3 global delays with explicit time units
are supported. External includes, custom definitions, and control flow are
outside this subset. A measurement uses the ideal dressed projectors if the
program measures all four qubits, and local-level projectors for a subset.
The key records the bit destinations in the same order as the reported
outcome, for example `bits:c[0],c[1]`. Programs containing a measurement
default to the all-zero dressed input. Coherent programs default to a process
test over all 16 inputs with the compiled ideal unitary as the target.
[OpenQASM 3.0 built-in instructions](https://openqasm.com/versions/3.0/language/insts.html).

## Other inputs and model binding

Use `--format gates` for an object with an `instructions` list, for example
`{"instructions": [{"gate": "sx", "qubits": ["q0"]}]}`.
Use `--format iqm --iqm-qubit QB1=q0` for a local IQM Circuit JSON file.
The IQM adapter recognizes PRX in radians or legacy turns, CZ, barriers and
terminal measurements.
[IQM Circuit integration guide](https://docs.iqm.tech/iqm-client/integration_guide.html).

Use `emulateqpu gates template` and `emulateqpu gates calibrations` to export the
template and library. Pass both with `--template` and `--calibrations` to use
a different bound pair. Changing the device or basis invalidates the library.
Changing a library entry's schedule or output frame invalidates that entry.
Run `emulateqpu gates calibrate --gate cz --qubits q0 q1 --output fresh-cz.json`
to fit a new single-entry library. The fit tunes the excursion on the
ground-spectator conditional phase and then characterizes all inputs. The
microwave fits use the dressed transition matrix element and pulse area, with
carrier and frame adjustments from the finite-model response.
The compiler shifts each carrier to the absolute start time and transports the
calibrated single-qubit phases through the program. Residual spectator
interactions and phase-dependent carrier effects remain in the simulation.
Metrics attached to the calibration list refer to individual gates. A run
computes the achieved fidelity of the entire compiled circuit.
