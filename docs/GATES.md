# Calibrated gate demo

The gate demo is an assumed four-transmon circuit with three tunable couplers.
The data-mode bare targets are 4.81, 5.27, 4.91, and 5.42 GHz. The couplers idle
at 6.35, 6.48, and 6.61 GHz. Each adjacent data pair has a direct charging
coupling and a coupler-mediated path. The negative detuning of the data modes
from the coupler gives the mediated exchange the opposite sign to the direct
exchange at idle. The demonstration takes its circuit topology from this
principle. Its charging and junction parameters are assumed.
[Sung et al., Phys. Rev. X 11, 021058 (2021)](https://doi.org/10.1103/PhysRevX.11.021058).

For an Eagle-style native ECR gate, the bundled reference uses two
directly coupled fixed-frequency transmons. It includes both the physical
echo and the output software frames. [ECR model and replay](ECR.md)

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
`rx`, `ry`, `rz` and the two-qubit gates `cz`, `cx` and directed `ecr` on calibrated pairs. Mid-circuit and terminal
measurements, barriers, and OpenQASM 3 global delays with explicit time units
are supported. The parser recognizes Qiskit's standard exported ECR declaration.
Other custom definitions, external includes, and control flow are
outside this subset. A measurement uses ideal dressed projectors for any
subset of the data qubits. Each outcome projects onto
the sum of the dressed states that agree on the measured bits. This preserves
coherence within that outcome, including between spectator states. The
`leakage` outcome projects onto the complement of the complete encoding.
The key records the bit destinations in the same order as the reported
outcome, for example `bits:c[0],c[1]`. Programs containing a measurement
default to the all-zero dressed input. Coherent programs default to a process
test over all 16 demo inputs with the compiled ideal unitary as the target.
The lowered operation cap is 4096, including virtual-frame updates and
measurement events.
[OpenQASM 3.0 built-in instructions](https://openqasm.com/versions/3.0/language/insts.html).

## Run independent circuits on the same clock

The `tenants` compiler format assigns disjoint data qubits to each named circuit.
Both circuits start at time zero. An explicit delay shifts subsequent gates on
that circuit. The scheduler sums controls during overlap and preserves the
carrier clock and pulse envelope across a measurement on another circuit.

```json
{"tenants": {
  "alice": {"qubits": ["q0"], "instructions": [
    {"gate": "sx", "qubits": ["q0"]},
    {"gate": "measure", "qubits": ["q0"], "destination": "m"},
    {"gate": "x", "qubits": ["q0"]},
    {"gate": "measure", "qubits": ["q0"], "destination": "m"}]},
  "bob": {"qubits": ["q1"], "instructions": [
    {"gate": "x", "qubits": ["q1"]},
    {"gate": "measure", "qubits": ["q1"], "destination": "m"}]}
}}
```

```sh
emulateqpu gates compile circuits.json --format tenants --output request.json
emulateqpu plan request.json
emulateqpu run request.json --output run
```

The file uses ordinary gate instructions on physical data labels. The compiled
program stores ownership under `program.tenant_registers`. Repeated writes
receive chronological event keys, such as `bits:m` and `bits:m#2`. The backend
retains joint records. Each tenant's marginal distribution is available in
`summary.tenant_measurements`. With `shots` set, the same field contains local
records, counts and acquired IQ in shot order. Default tenant measurements project onto local transmon levels.
A leakage outcome requires a measured qubit to occupy level two or above.
Leakage confined to another tenant or coupler stays outside that outcome.
The compiler takes isolated pulse calibrations as input. Use a simultaneous
process characterization when reporting the fidelity of overlapping gates.

The final `summary.tenant_states` reports the local populations, leakage and
complex coherence $\rho_{10}$ for each owned qubit, tracing out all other
retained levels. A tenant may supply `"reference_states":{"q0":{"theta_rad":1.5707963267948966,"phase_rad":0}}`
to request the fidelity to $\cos(\theta/2)|0\rangle+e^{i\phi}\sin(\theta/2)|1\rangle$
and the wrapped phase error. The reference uses the laboratory local basis at
the final shared clock. Fidelity includes leakage. An unresolved coherence or
a polar reference has no defined phase error and returns `null`.

### Schedule a receiver during a peer gate

In gate JSON, `measure` accepts the same `instrument` object as a program
operation. Its response duration advances the circuit clock. Subsequent pulse
carriers and software frames use that elapsed time. An optional `duration_ns` on
the instruction must agree with the declared response interval. Explicit
instruments produce individual events even for consecutive writes.

For example, save these two circuits as `acquire.json`. The first circuit begins a
2 ns acquisition during the second circuit's SX gate. The instrument values
are illustrative. The classifier below digitizes the real quadrature at zero.

```json
{"tenants": {
  "sensor": {"qubits": ["q0"], "instructions": [
    {"gate": "delay", "duration_ns": 1},
    {"gate": "measure", "qubits": ["q0"], "destination": "m",
     "instrument": {"model": "dispersive_qnd_heterodyne", "duration_ns": 2,
                    "classifier": {"0": {"angle_rad": 0, "threshold": 0}}}}]},
  "logic": {"qubits": ["q1"], "instructions": [{"gate": "sx", "qubits": ["q1"]}]}
}}
```

```sh
emulateqpu gates compile acquire.json --format tenants --shots 16 --output acquire-request.json
emulateqpu run acquire-request.json --output acquire-run
```

Each sensor shot has a point under `summary.tenant_measurements.sensor.iq`
and a bit under `records`, both keyed by `bits:m`. The logic circuit has an
empty register. A peer microwave that crosses an acquisition boundary keeps
its original envelope, quadratures and absolute carrier phase. A single
window can cover several successive peer microwave gates. Endpoint QND
applies its instrument after the circuit evolves through the concurrent
control schedule. For joint dynamics with residual photons, provide
`program.readout_memory` on a valid chain template, set its `initial.labels`
to one physical input and declare `shots`. Select `persistent_dispersive` and
its receiver on the gate instruction. [Finite-Fock receiver parameters](READOUT_MEMORY.md#acquire-a-persistent-feedline-signal)

Timed acquisitions use one instrument at a time. An instantaneous
measurement may fall at either endpoint. The compiler rejects overlapping
timed instruments, a measurement strictly inside another acquisition, and
a window that spans the end of a peer flux gate. These cases need separate
temporal instruments or a joint receiver model to preserve their semantics.

## Other inputs and model binding

Use `--format gates` for an object with an `instructions` list, for example
`{"instructions": [{"gate": "sx", "qubits": ["q0"]}]}`.
Use `--format iqm --iqm-qubit QB1=q0` for a local IQM Circuit JSON file.
The IQM adapter recognizes PRX in radians or legacy turns, CZ, barriers and
measurements.
[IQM Circuit integration guide](https://docs.iqm.tech/iqm-client/integration_guide.html).

Use `emulateqpu gates template` and `emulateqpu gates calibrations` to export the
template and library. Pass both with `--template` and `--calibrations` to use
a different bound pair. Changing the device or basis invalidates the library.
Changing a library entry's schedule or output frame invalidates that entry.
Run `emulateqpu gates calibrate --gate cz --qubits q1 q2 --output fresh-cz.json`
to recharacterize the exact bundled 85.987605427 ns waveform and output frame
with a new propagation of all 16 inputs. Use `--refit` to vary the pulse from
its bundled starting point. The CZ refit tunes the signed excursion for the
ground-spectator conditional phase at fixed duration. Use `--fit-duration`
to hold the amplitude fixed and vary the pulse length. Each refit then
characterizes all inputs and all fixed spectator configurations.

### Fit gates on a supplied circuit

```sh
uv run --locked emulateqpu gates template --cell electrostatic-cell.json --output chip-gates.json
uv run --locked emulateqpu gates calibrate --template chip-gates.json --gate sx --qubits q0 \
  --drive-line drive_q0 --output chip-sx.json
```

Use a valid experiment template with the complete dressed encoding, or pass
`--cell` directly to `gates calibrate` to generate that encoding for the
supplied chain cell. With `--cell`, use `--dimensions` or `--excitation-cap`
to choose the basis when its size needs an explicit limit. The retained
basis must include all computational inputs. Calibration binds to the exact
device and basis. Build the same template again for subsequent compilation.

For an experiment produced by the fullwave `from-extraction` command, promote
the experiment to a gate template. This keeps the reduced circuit, refitted
junction parameters, line transfers and source hashes together. It also keeps
the local dimensions and excitation cap when they admit every dressed input.
For four data modes the cap must admit at least four excitations, including
the `1111` input. Raise an insufficient cap explicitly as shown below and
check basis convergence when retaining driven states.

```sh
uv run --locked emulateqpu gates template --from-request extracted/experiment.json \
  --excitation-cap 4 --output fitted-chip-gates.json
uv run --locked emulateqpu gates calibrate --template fitted-chip-gates.json \
  --gate sx --qubits q0 --drive-line drive_q0 --output fitted-chip-sx.json
```

The microwave fitter uses the dressed target transition and its matrix
element for the declared drive, then numerically adjusts the amplitude at
the chosen duration. A physical `--drive-line` combines all signed voltage
transfers. The direct mode control uses a charge-operator coefficient in
GHz. A CZ refit on a supplied circuit takes `--amplitude` as the signed
initial command near a feasible conditional-phase crossing. Use
`--flux-line` with a current in mA, or `--coupler` with a flux excursion in
\(\Phi_0\). An unambiguous coupler in the declared topology can also supply
the direct flux control. The solver checks the delivered SQUID branch and the
achieved conditional phase. For flux lines this includes the applied flux
on every affected coupler. Inspect the achieved fidelity and leakage on the
target circuit before composing fitted gates.

The compiler shifts each carrier to the absolute start time and transports the
calibrated single-qubit phases through the program. Residual spectator
interactions and phase-dependent carrier effects remain in the simulation.
Metrics attached to the calibration list refer to individual gates. A run
computes the achieved fidelity of the entire compiled circuit.

## Reduced idle-ZZ baseline

```sh
uv run --locked emulateqpu gates template --low-zz --output low-zz-template.json
```

This assumed baseline sets the idle coupler frequencies to 9.15, 9.28 and
9.41 GHz and retunes the three direct data-to-data charging terms. The fit
used a three-level-per-mode circuit. The template uses the full four-level
basis of 16,384 states for idle and gate simulations. Its three-level
results underestimate the residual ZZ. At five levels the three adjacent ZZ
values change by 0.018–0.024 kHz from the four-level values. A sweep of the
direct couplings at the original idle frequencies left a residual, so the
separate baseline includes the increased detuning. Each CZ calibration binds
to the exact circuit and retained basis used for that pulse.

With five levels, changing the direct q0–q1 charging term by −20% or +20%
changes that pair's ZZ from −0.686 kHz to −16.310 kHz or −16.609 kHz,
respectively. The quiet point is a local maximum of signed ZZ near the
specified term. The nominal residual remains finite.

| Retained local levels | q0–q1 ZZ (kHz) | q1–q2 ZZ (kHz) | q2–q3 ZZ (kHz) |
| --- | ---: | ---: | ---: |
| Original demo, 3 | −57.166 | −57.117 | −36.521 |
| Reduced idle-ZZ, 3 | −0.086 | −0.093 | −0.108 |
| Reduced idle-ZZ, 4 | −0.662 | −0.615 | −0.588 |
| Reduced idle-ZZ, 5 | −0.686 | −0.635 | −0.606 |

Full-basis dense and parity-block sparse idle diagonalization agree within
0.000001 kHz for the three-level baseline. The higher-level rows use
overlap-tracked idle eigenstates. Each value fixes the spectator data modes
in their computational ground states and is a numerically evaluated model
parameter.

```sh
uv run --locked python - <<'PY'
from threadpoolctl import threadpool_limits
from emulateqpu._engine.model import build_model, static_zz_MHz
from emulateqpu.gate_demo import low_zz_demo_request

cell = low_zz_demo_request()['device']['cell']
with threadpool_limits(limits=1):
    for levels, method in ((3, 'dense'), (3, 'sparse'), (4, 'davidson'), (5, 'davidson')):
        zz = static_zz_MHz(build_model(cell, (levels,)*7, encoding_method=method))
        print(levels, method, [1000*zz[f'q{k}-q{k+1}'] for k in range(3)])
PY
```

### Replay the quiet q0–q1 CZ

Idle ZZ convergence only checks the parked circuit. A q0–q1 test pulse with
a 0.296 \(\Phi_0\) excursion and 115.226 ns duration achieved 99.976% in
the isolated three-mode model at four levels per mode. Raising the local
dimensions to (6, 8, 6) gave 57.22% on the same waveform. During this
excursion the coupler softens enough that its eigenstates spread into higher
levels of its idle basis. Check the active coupler's truncation separately
when fitting a CZ.

On the same three modes, reducing the excursion to 0.284 \(\Phi_0\) gave a
142.974474 ns CZ candidate. With levels ordered q0, c01 and q1, the modeled
fidelity was 99.98921% at (5, 12, 5) and 99.98921% at (6, 14, 6), with mean
leakage of \(1.08\times10^{-4}\). The conditional phase changed by
\(1.20\times10^{-4}\) rad between those truncations. These are isolated-pair
results. The seven-mode replay accounts for the two spectator qubits.

The supplied 145.67 ns waveform uses a 0.284 \(\Phi_0\) excursion on c01.
Its active template retains 12 levels on c01 and four on each other mode.
The six-excitation cap excludes c01 from its count, leaving 9,072 basis
states. The gate replay propagated all 16 computational inputs and achieved
99.99145% unconditional average fidelity. Mean and worst-input leakage
were \(4.79\times10^{-5}\) and \(1.34\times10^{-4}\). The largest conditional
phase error was 0.00828 rad across the four spectator configurations.

```sh
uv run --locked emulateqpu gates template --low-zz-cz --output quiet-cz-template.json
uv run --locked emulateqpu gates calibrations --low-zz-cz --output quiet-cz-library.json
printf '%s\n' '{"instructions":[{"gate":"cz","qubits":["q0","q1"]}]}' > quiet-cz.json
uv run --locked emulateqpu gates compile quiet-cz.json --format gates \
  --template quiet-cz-template.json --calibrations quiet-cz-library.json --output quiet-cz-request.json
uv run --locked emulateqpu run quiet-cz-request.json --output quiet-cz-run
```

The library contains this one CZ. Recharacterize its saved waveform and
frame with `gates calibrate --template quiet-cz-template.json --gate cz
--qubits q0 q1 --output quiet-cz-replay.json`. Full-input propagation took
about 10.5 minutes on one local CPU thread. All pulse metrics apply to the
declared mixed-level, capped simulation. In a separate instantaneous-basis
check at the plateau, removing the cap changed the spectator-conditioned
ZZ rates by at most 16 kHz.

#### Higher-cap CZ candidate

The revised 145.51 ns pulse retains the 0.284 \(\Phi_0\) excursion and
uses an eight-excitation cap that exempts c01. It has 21,096 basis states.
The table comes from full-space time propagation of the four q0–q1 inputs
for each of the two listed q2–q3 spectator settings.

| Excitation cap | Phase error from \(\pi\), spectators \(00\) | Phase error from \(\pi\), spectators \(11\) |
| --- | ---: | ---: |
| 7 | \(+2.10\times10^{-5}\) rad | \(-1.362\times10^{-2}\) rad |
| 8 | \(+2.73\times10^{-5}\) rad | \(-1.31\times10^{-5}\) rad |

The separate projected all-input replay estimates 99.99544% average
fidelity. It uses low-energy eigenvectors at four points along the flux
excursion plus the dressed inputs. For the two full-space spectator
settings, its phase agrees within \(3.13\times10^{-6}\) rad. In the
projected check of all four spectator settings, raising the cap from 8 to 9
changes each conditional phase by at most \(7.48\times10^{-6}\) rad.
The bundled record keeps these projected metrics and the full-space
endpoint results in separate fields.
[Candidate data](../src/emulateqpu/examples/low_zz_cz_cap8_calibration.json)

```sh
uv run --locked emulateqpu gates template --low-zz-cz --excitation-cap 8 --output quiet-cap8-template.json
uv run --locked emulateqpu gates calibrations --low-zz-cz --excitation-cap 8 --output quiet-cap8-library.json
uv run --locked emulateqpu gates compile quiet-cz.json --format gates \
  --template quiet-cap8-template.json --calibrations quiet-cap8-library.json --output quiet-cap8-request.json
```

Use the same template with `gates calibrate --template` for a fresh
all-input full-space recharacterization. The checked cap-8 endpoint replay
took about 23 minutes on one local CPU thread while other jobs were active.

#### Static check with the refined electrostatic meshes

The quiet-CZ fixture uses an assumed signed charging matrix. Its direct
`q0–q1` charging term is +0.6653 MHz, while the 42 µm box and 3.8 µm edge
P2 matrices give −0.2625 and −0.2512 MHz with their extracted signs. The
mesh study retains those matrices in full and computes static `q0–q1` ZZ
from the dressed energy combination for each fixed `q2q3` spectator state.
It checks five local levels with excitation cap 8, six with caps 9 and
10, and seven with cap 11 at the native static roots.

The native-bias sweep uses the legacy mesh design's junction energies and
keeps `c12` and `c23` parked. Only the `c01` flux varies. A separate
calculation substitutes each extracted charging matrix into the assumed
quiet circuit, then matches its seven local transition targets by fitting
the junction energies at the published park. The fit leaves all extracted
charging terms intact. The table gives ground-spectator ZZ in kHz at six
local levels and cap 10. The high-coupler re-park uses a grid and local
bounded refinement over the positive-flux interval that accommodates the
bundled +0.284 \(\Phi_0\) excursion. Both meshes favor \(\Phi=0\) within
that search.

| P2 mesh | Native park at \(0.2\,\Phi_0\) | Assumed junction energies at \(0.1\,\Phi_0\) | Matched local frequencies at \(0.1\,\Phi_0\) | Matched frequencies, re-parked at \(0\,\Phi_0\) |
| --- | ---: | ---: | ---: | ---: |
| 42 µm box | +103.07 | +1,391.30 | −345.86 | −337.43 |
| 3.8 µm edge | +92.54 | +1,465.55 | −321.20 | −313.35 |

The native model has two reproducible low-coupler static roots on each
mesh. The six-level, cap-9 ground-spectator bias fits give 0.260260 and
0.306726 \(\Phi_0\) on the box, and 0.261115 and 0.309285 \(\Phi_0\)
on the edge. At those unchanged biases, the seven-level, cap-11 check
gives \(|ZZ|\leq 0.011\) kHz across the four spectator states, with at
least 96.8% bare-state weight. Swapping the fitted biases between the
meshes leaves 0.43–1.13 kHz of ground-spectator ZZ in magnitude. Two
additional edge candidates near \(0.439\,\Phi_0\) are sensitive to the
basis. At their cap-9 fitted biases, ground-spectator ZZ rises to 51 and
200 kHz at cap 11.

The reproducible native roots park `c01` near 3.0–3.4 GHz. The original
quiet CZ parks it at 9.15 GHz, and the unchanged positive excursion from
the native roots exceeds the simulator's total-flux limit. The mesh study
establishes static bias sensitivity. The published sub-kHz result remains
specific to the assumed quiet fixture.

The conditional island-box fit raises `q1`'s charging energy by 15.64 MHz
from the 42 µm sample, 7.55% of that sample. Holding `q1`'s local
\(f_{01}\) at 4.634143 GHz by refitting \(E_J\) still changes its
anharmonicity from −232.21 MHz (42 µm box) and −235.48 MHz (3.8 µm
edge) to −252.28 MHz at the conditional box limit. Matching the quiet
fixture's 5.270 GHz target instead gives −228.63, −231.78 and −247.97 MHz
in the same order.

Repeating the frequency-matched calculation on the fixed-mesh P3 tables
gives −326.63 kHz on the box and −316.32 kHz on the edge at the published
park. At the best compatible park, zero flux on both meshes, the values
are −318.64 and −308.58 kHz. The cap-9 native low-coupler bias fits move
to 0.261269 and 0.308402 \(\Phi_0\) on the box and 0.261760 and 0.309583
\(\Phi_0\) on the edge. The cap-11 check at those biases has
\(|ZZ|\leq0.010\) kHz across the four spectator states. At the same
4.634143 GHz q1 transition, the P3 charging energies give anharmonicities
of −237.40 MHz and −239.70 MHz on the box and edge, respectively.
[P3 static evidence](../reproducibility/mesh-ladder/quiet-zz-p3-evidence.json)

Replay the static calculation with the optional physical dependencies
installed. [P2 static evidence](../reproducibility/mesh-ladder/quiet-zz-evidence.json)

```sh
uv run --locked --extra physical python reproducibility/mesh-ladder/quiet_zz.py
uv run --locked --extra physical python reproducibility/mesh-ladder/quiet_zz.py --order 3
```

#### Charging-sign controls at the high-coupler park

Reversing a mode's orientation flips every off-diagonal charging term
incident on it. This leaves the product of the three signed charging
terms around `q0–c01–q1` invariant. The assumed fixture has a positive
product with terms +10.97, +10.79, and +0.665 MHz in that order. The P2
box matrix has a negative product with terms −7.65, −7.74, and
−0.262 MHz. The P3 box and edge matrices also have negative products.
The P4 box retains a negative product with terms −7.630, −7.727, and
−0.251 MHz.
Reversing the entire `q1` row and column through a diagonal orientation
transformation preserves the diagonal and reproduces the original ZZ
to numerical precision on each mesh.

Changing the sign of only the direct `q0–q1` term makes the product
positive while preserving its magnitude and the remaining charging
matrix. In the 0–0.186 Φ₀ park scan compatible with the
bundled positive pulse excursion, all sampled ZZ values remain negative.
For the P2 box, they range from −21.19 to −13.25 kHz. Zero flux gives the
smallest magnitude in the cases below. The table uses ground-state
spectators, matched local frequencies, six local levels, and cap 10.
The compatible-park scan and direct-term fit use cap 9.

| Mesh | Extracted ZZ at 0.1 Φ₀ (kHz) | Flipped direct sign at 0.1 Φ₀ (kHz) | Flipped direct sign at zero flux (kHz) | Fitted direct term (MHz) | Fitted ZZ at 0.1 Φ₀ (kHz) |
| --- | ---: | ---: | ---: | ---: | ---: |
| P2 box | −345.856 | −14.999 | −13.248 | +0.39887 | −0.263 |
| P2 edge | −321.200 | −14.524 | −12.858 | +0.38533 | −0.244 |
| P3 box | −326.631 | −14.881 | −13.180 | +0.39019 | −0.248 |
| P3 edge | −316.325 | −14.725 | −13.057 | +0.38475 | −0.240 |

The fit varies only the direct charging term between zero and the assumed
fixture's magnitude at the published park. The fixture value of +0.665 MHz
gives a residual magnitude of 56–63 kHz when used with the extracted
qubit–coupler terms. A smaller positive term near +0.39 MHz gives the
sub-kHz values above in this controlled circuit perturbation and provides
a static target for layout studies.
At the fitted term, all four spectator states stay below 0.27 kHz in
magnitude in the cap-10 verification.
Using that target for a gate requires new layout extraction and pulse
calibration. The replay applies these controls to the saved mesh tables.
[P2 triangle controls](../reproducibility/mesh-ladder/quiet-zz-triangle-evidence.json)
· [P3 triangle controls](../reproducibility/mesh-ladder/quiet-zz-triangle-p3-evidence.json)

```sh
uv run --locked --extra physical python reproducibility/mesh-ladder/quiet_zz.py --triangle-controls
uv run --locked --extra physical python reproducibility/mesh-ladder/quiet_zz.py --order 3 --triangle-controls
```

## Calibrate simultaneous gates

`gates calibrate-layer` fits the combined action of disjoint X, SX and CZ gates.
The experiment propagates every dressed computational input of the declared
finite circuit, including all spectator configurations. Each constituent starts
at the layer origin and retains its original pulse duration, frequency, shape
and relative phase. The longest constituent sets the layer duration.

Save a layer as `layer.json`.

```json
{"instructions": [{"gate": "cz", "qubits": ["q0", "q1"]}, {"gate": "sx", "qubits": ["q2"]}]}
```

```sh
emulateqpu gates calibrate-layer layer.json --max-evaluations 40 --output fitted-layer.json
emulateqpu run fitted-layer.json --output layer-run
```

The defaults use the bundled gate-demo circuit and library. Supply
`--template` and `--calibrations` for another bound circuit and its seed
pulses. `emulateqpu.gate_calibration.calibrate_layer(template, library, instructions)`
returns the same runnable request in Python.

At each amplitude trial the fitter evaluates unconditional average fidelity
against the product of the ideal gates and fits one software output phase
per data qubit. One scale factor multiplies all pulse amplitudes in each
gate. The default bounds are 0.8 to 1.2 times the supplied amplitudes.
`--scale-range LOW HIGH` changes these bounds. The returned request records
the best evaluated layer, its input-resolved leakage, mean and worst leakage,
fitted phases, amplitude scales, seed fidelity, evaluation count and
optimizer termination under `calibration.achieved_metrics`. A run that exhausts
its evaluation budget reports `optimizer_converged: false` and preserves its
best measured fidelity. These figures characterize the coherent circuit
at the supplied basis truncation.

The fitter checks each propagated process against the run API's Gram and
trace tolerances. If it needs tighter integration tolerances, the emitted
request carries the values used to characterize the selected layer. The
fitted frame is part of the bound program as terminal virtual-Z operations.

## Multi-pole flux lines across operations and jobs

Each `cell.lines` or `cell.flux_lines` entry can add a `poles` array. Each pole solves a first-order filter driven by the same command. Its `weight` contributes to the DC gain, and the weights must sum to one. For example, `"poles": [{"tau_ns": 0.2, "weight": 0.9}, {"tau_ns": 2000, "weight": 0.1}]` gives a two-microsecond tail. The outer `tau_ns` and `settling_time_constants` retain the existing pulse-duration convention. A slow pole can remain excited after that interval. The signed current-to-flux matrix routes each line's filtered signal to its couplers.

The program advances these pole states through pulses, waits, measurement windows, conditional feedback and checkpoints. Each exact output branch with active pole memory has a `branch_metadata[i].flux_line_state` entry in `result.json`. Pass this object to the following job as `program.flux_line_state`. A wait at the beginning of the next job lets the residual decay through an inter-job gap. Exact branches can have different residuals after conditional flux. In finite-shot mode, select the corresponding `sampling.final_flux_line_states[i]`. Each shot starts from the declared job input. The state includes a hash of the line responses and signed transfer matrices.

## Rotating-wave propagation

Set `"frame": "rotating_wave"` on a microwave schedule to use a single positive carrier with static flux in a closed circuit. The solver works in the exact coupled idle eigensystem and assigns each eigenstate to the total-excitation sector carrying its largest weight. It retains the co-rotating charge couplings between adjacent sectors, preserves the full idle spectrum, and transforms every output back to the laboratory basis. Pulses with counter-rotating effects, broad bandwidth or strong multi-photon responses require a lab-frame comparison at the intended settings.

Square windows use a matrix exponential. Other envelopes use adaptive integration in the rotating frame. Adding `"cache_propagator": true` retains one spectral decomposition of a constant rotating Hamiltonian for reuse on different inputs, durations and absolute clock offsets. A different generator replaces that entry. The model also retains its idle eigensystem and the most recent set of projected controls. These caches last for the lifetime of one model instance, including repeat stages and shots. The planner estimates the additional dense workspace under `rotating_workspace_bytes`. Multi-carrier or time-dependent flux windows use the lab frame.

The replay below uses the seven-mode gate-demo circuit with 2,187 states, a 4.81 GHz square pulse on q0 with 0.005 GHz amplitude, one numerical thread, relative tolerance 1e−8 and absolute tolerance 1e−10. The table gives elapsed propagation time, excluding model construction. The first rotating-wave evolution builds the eigensystems. Later rows reuse them.

| Duration | Inputs | Lab frame | Rotating wave | Max state-vector L2 error | Max normalized overlap loss |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 ns | 1 | 2.19 s | 5.87 s cold | 1.78e-04 | 3.15e-08 |
| 50 ns | 1 | 10.3 s | 0.0676 s warm | 6.57e-04 | 3.04e-07 |
| 50 ns | 16 | 38.9 s | 0.0804 s warm | 9.64e-04 | 9.07e-07 |
| 1 µs | 16 | 812 s | 0.139 s warm | 5.34e-03 | 6.56e-07 |

Each comparison uses the two output vectors for one dressed computational input. The loss is $1-|\langle\psi_{\rm lab}|\psi_{\rm rot}\rangle|^2/(\|\psi_{\rm lab}\|^2\|\psi_{\rm rot}\|^2)$. The L2 error retains relative and global phase. At 50 ns, the dressed input `1010` had the largest normalized overlap loss and state-vector error. The separate 1 µs comparison warmed the cache with a 10 ns pulse. Input `1000` had the largest overlap loss, and `0111` had the largest L2 error. The rotating-wave Gram-matrix error at 1 µs was 5.25e-14. The records include all per-input errors, model identity and solver settings. [Short-window benchmark](../reproducibility/rotating-frame/comparison.json) · [1 µs lab-frame comparison](../reproducibility/rotating-frame/comparison-1us.json)

```sh
uv run --locked python reproducibility/rotating-frame/compare.py
uv run --locked python reproducibility/rotating-frame/compare.py --microsecond-reference
```

## Compare saved tenant states

```sh
emulateqpu compare-tenant-results baseline-run comparison-run
```

This command reads two complete, passing calibration results and prints JSON.
Each argument can name a single-task CLI run directory, an API result
directory, or its `result.json`. For a multi-task study, select an individual
completed task's output directory. Saved payload checksums, device and model,
local basis, input preparation, seed, shot count or exact mode, stage clocks,
readout configuration, tenant registers and realized drift histories must
agree. Pulse amplitudes and phases can differ.

For each owned qubit all differences are **comparison minus baseline**.
Positive `leakage_change` means more probability above local level one.
`coherence_phase_change_rad` is the wrapped change of the ensemble
lab-frame phase of `rho10`, in radians between −π and π. It is null when
either coherence magnitude is at most 10⁻¹². Positive
`fidelity_to_reference_change` means higher unconditional overlap with the
shared declared pure reference. Without a declared reference that field is
null. The comparison uses the saved final state averages. It does not report
per-shot confidence intervals.
