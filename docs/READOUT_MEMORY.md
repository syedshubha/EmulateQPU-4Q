# Persistent resonator readout

A chain program can retain the joint density matrix of its circuit and readout
resonators in the finite-Fock representation. The resonators start in vacuum
at program initialization. Every
readout window, wait, feedback delay, and concurrent circuit pulse then acts on
the joint state. An operation checkpoint carries that state, including
qubit–resonator correlations and the absolute clock.

For a pole with energy decay rate $\kappa$, the model uses the loss operator
$\sqrt{\kappa}a$. In its nominal resonance frame, each qubit level contributes
the declared dispersive shift to $a^\dagger a$. An incident tone contributes a
drive proportional to $\sqrt{\kappa_{\rm in}}\beta$, where $|\beta|^2$ is
incident photons per ns. With the drive off, a linear pole's photon number
decays as $n(t)=n(0)e^{-\kappa t}$. A residual field shifts the qubits and
continues to drive any declared photon-dependent transitions.

## Declare a persistent readout program

Set `program.readout_memory` once for the program. The following example
illustrates the units with assumed parameters.

```json
{
  "poles": [{
    "name": "r_q0",
    "frequency_GHz": 6.5,
    "energy_decay_per_ns": 0.04,
    "input_decay_per_ns": 0.02,
    "levels": 8,
    "dispersive_shifts_MHz": {"q0": [0, -2.4, -4.8]}
  }],
  "transitions": [{
    "qubit": "q0",
    "from_level": 0,
    "to_level": 2,
    "resonator": "r_q0",
    "rates_per_ns": [0, 0.00001, 0.00002, 0.00003, 0.00004, 0.00005, 0.00006, 0.00007],
    "photons_lost": 0
  }]
}
```

Use `measure` with `instrument.model = "persistent_dispersive"` to deliver
incident tones. Its default outcome is `unrecorded`.
A separate `ideal_projective` operation can read out final level populations
for a population experiment. A `wait` with the tone off lets the modes decay,
and an `observe` operation reports their populations at that clock time.

```json
{
  "op": "measure",
  "key": "pump",
  "qubits": ["q0"],
  "instrument": {
    "model": "persistent_dispersive",
    "duration_ns": 80,
    "drive_duration_ns": 60,
    "drives": [{
      "resonator": "r_q0",
      "frequency_GHz": 6.5,
      "amplitude_sqrt_photons_per_ns": 0.08,
      "phase_rad": 0
    }]
  }
}
```

The model preserves each tone's absolute phase over repeated windows. It can
carry up to four poles within a budget of 256 joint basis states. The product
of the circuit basis dimension and the retained pole dimensions must fit that
budget. Select one input state per request. The chain's ordinary T1, T2 and
other local jump operators contribute deterministically to the joint density
equation. Reported energy observables still use the reduced chain density.

## Coherent fields on the full chain

Set `program.readout_memory.representation` to `coherent_dressed`, omit
`levels` from the pole records, and select a dressed encoding. This represents
each linear pole by one complex amplitude for each selected dressed circuit
state. The circuit eigenstates and energies still come from the requested
chain basis, including the uncapped 2,187-state four-qubit chain. Select several
`initial.labels` to propagate one channel on those labelled inputs together.

For linear poles in independent Markov vacuum baths, the model follows
Gambetta et al.'s conditional coherent-field construction.
[Gambetta et al. (2008)](https://doi.org/10.1103/PhysRevA.77.012112)

The model uses the diagonal expectation of each local-level dispersive shift in each
dressed eigenstate. If $\chi_{sm}$ is that angular-frequency shift of pole $m$,
the reduced circuit coherence $\rho_{st}$ acquires a cumulative multiplier with
logarithmic derivative $-i\sum_m(\chi_{sm}-\chi_{tm})\alpha_{sm}\alpha_{tm}^*$.
This keeps the phase and the effect of entanglement with the fields through
waits and subsequent windows. The simulator retains the multiplier and the
current fields in checkpoints. With $L$ selected dressed states and $M$ poles,
the readout dynamics uses $L M$ amplitudes and an $L\times L$ multiplier.

To represent one source on a shared feedline, give each affected pole a tone
with the same source frequency and the amplitude and phase delivered to that
pole. For example, an assumed source at 6.5 GHz can drive both `r_q0` and
`r_q1` with the two entries below. Each pole uses its own declared input
coupling and linewidth.

```json
[
  {"resonator": "r_q0", "frequency_GHz": 6.5,
   "amplitude_sqrt_photons_per_ns": 0.08, "phase_rad": 0.0},
  {"resonator": "r_q1", "frequency_GHz": 6.5,
   "amplitude_sqrt_photons_per_ns": 0.016, "phase_rad": -0.3}
]
```

Use the same `persistent_dispersive` instrument for these tones. The output
stores starting and ending photon occupations, integrated occupation, and
emitted photon counts. An `observe` event and the final result include mean
photons per labelled input, in request order. `readout_states.npz` contains
`amplitudes` indexed by dressed state and pole, plus the common `log_kernel`.
The result lists those axes and the RMS shift operator residual omitted by the
dressed-diagonal approximation for each state and pole.

Apply unrestricted circuit pulses before the first persistent window. At that
window the solver checks each factor column for amplitude outside the selected
dressed subspace. `projection_amplitude_tolerance` defaults to $10^{-3}$ to admit
small leakage from a preparation pulse. The result records the removed
amplitude and discarded input trace. The projected branch stays
subnormalized. Select a tighter tolerance to enforce a smaller projection.
Subsequent operations support readout, idle, observation, virtual Z, and
dressed projective measurement. Dressed projectors require the complete
computational encoding. The coherent model represents shared-feedline drive
delivery with per-pole tones and uses independent pole loss baths.

### Spectator microwaves during readout

To enable weakly coupled spectator gates, add the following field inside
`program.readout_memory`:

```json
"spectator_gates": {"qubits": ["q1"], "max_omitted_action": 0.03}
```

Use the ordinary `concurrent` schedule on a persistent measure operation
to run microwaves during its tone, or an `evolve` schedule between
windows to run them while the poles decay. Each retained combination of
non-spectator bits needs all computational spectator bit combinations.
Within each such sector, the solver adds dressed states with each declared
spectator in levels 0, 1, or 2, including joint level-2 occupations when
there is more than one spectator. The excitation cap must admit the added
states. For four data qubits and one spectator, the readout basis grows
from 16 to 24 states. The input labels, computational measurement projectors,
and leakage metrics use the declared computational encoding. The readout
result lists the expanded `dressed_labels` in saved-state order and identifies
the `added_spectator_labels`.

The model groups dressed states by the fixed non-spectator bits. Each
group sees a pole at the midpoint of that group's projected dispersive
shifts. The field keeps its phase and history while a gate mixes
spectator states in that group. Each state also sees a classical Stark
term $\delta\chi_{s,p}|\alpha_{s,p}(t)|^2$, where $\delta\chi$ is the
difference between its own shift and the group's midpoint, in angular
frequency units. The absolute microwave carrier and program phase frame
are used throughout the gate.

Each operation reports an upper bound on the action of discarded microwave
couplings between groups with distinct pole shifts, plus discarded photon
fluctuations in the displaced vacuum. Groups with identical pole shifts
share the same fields and their couplings are retained. For photon
fluctuations, the instantaneous coupling magnitude is
bounded by $\sum_p \max_s |\delta\chi_{s,p}|\max_s |\alpha_{s,p}|$. A run
rejects a stage when their sum, `in_encoding_omitted_action_bound`,
exceeds `max_omitted_action`. This is a bound within the dressed-diagonal
dispersive model. The projected microwave also omits drive-induced
excursions outside the expanded readout basis. The separate diagnostic
`out_of_encoding_microwave_action_bound` integrates a conservative
operator-norm bound on coupling to those states. Off-resonant drives can
give a large bound even when little population leaves the encoding. Use
finite-Fock evolution to include those transitions, concurrent flux controls,
local-level projectors during readout, circuit noise, or measurement-induced
transitions.

For the bundled 24 ns DRAG X on `q1`, a check over all 16 computational
inputs drives two poles with zero dispersive shifts to isolate microwave
truncation. The 24-state calculation gives an average squared overlap of
0.9999863 between its computational output and the projected 2,187-state
circuit output. The `0000` to `0100` probability is 0.999912 and the mean
computational leakage is $6.81\times10^{-6}$. The full circuit gives 0.999914 and
$6.85\times10^{-6}$ for those last two quantities. The computational-only
projection gives 0.99582 overlap and 0.994466 flip probability. A separate
two-tone regression uses nonzero shifts to check the flip probability and
photon carryover during persistent readout.

## Interpret transitions and truncation

Each transition row defines a jump from one retained local qubit level to
another. The jump has squared magnitude equal to its rate at each photon
number. Vacuum has zero rate. `photons_lost` allows a jump to remove a
specified number of readout photons. For a reduced rate model without explicit
photon removal, use zero. A row's rates describe its own calibrated or assumed
operating range. Strong-drive ionization and more general non-Markovian
transition dynamics require additional physics.

The result records starting and ending photon populations, integrated photon
occupation, photons emitted into each vacuum bath, and expected transition
counts. `max_sampled_top_level_probability` reports population at each Fock
cutoff. `cap_excluded_transition_exposure` integrates the declared transition
rates on source states whose destinations the circuit excitation cap excludes.
Use those diagnostics when choosing a basis. The result saves the reduced
circuit in `states.npz` and the joint state in `readout_states.npz`.

The finite-Fock density solver also accepts the collective loss port described below.
Its emitted-photon diagnostic integrates the collective jump intensity, including interference.

## Run finite shots

Add a positive integer `shots` to a chain experiment with one selected input.
Each shot starts from the declared input and follows its own reported measurement
history, including conditional controls. Omit `shots` to enumerate exact branches.
For example, this runs six successive measurements of the four data modes.

```python
from emulateqpu import example, run_request

request = example("four-qubit")
measurement = request.pop("measurement")
del request["schedule"]
request["program"] = {"operations": [
    {"op": "measure", "key": f"m{i}", **measurement} for i in range(6)
]}
request.update(shots=256, seed=1729, observables=["measurement", "populations"])
result = run_request(request, "four-qubit-shots")
counts = result["sampling"]["counts"]["m5"]
```

`sampling.records` and `sampling.iq` share the same shot index.
`counts` gives marginal counts by measurement key and `joint_counts` preserves
correlations across registers. Unconditional windows have no counts. A continuous-only
acquisition contributes IQ without a classified bit. Ideal projectors draw Born outcomes. The
endpoint heterodyne model draws one complex IQ per channel, applies the
backaction of that record and uses the instrument's threshold for feedback.
IQ values have real and imaginary arrays in measurement channel order. A
projector has no IQ receiver. If `states` is requested, `shot_states.npz`
stores the circuit factors `shot_0_V`, `shot_0_W`, and software `shot_0_frame`
for shot 0, likewise for subsequent shots. The final density of a shot is
$V W V^\dagger$. If drift changes the model, each shot's factors refer to
its own local eigenbasis. The population summary averages labelled populations
and selected-encoding survival in each shot's own basis. Exact runs support
operation-boundary checkpoints. A sampled batch can be replayed with its seed.

## Acquire a persistent feedline signal

Use `program.readout_memory.representation = "fock_trajectory"` with `shots`
to evolve the circuit and retained photon levels jointly. This representation
carries a state vector through each pulse, measurement, and wait. Relaxation,
thermal noise, dephasing and declared photon-induced transitions act throughout
the window. The planner checks sparse joint storage against the worker budget.
The deterministic `fock_density` reference retains its 256-state joint limit.

For a common transmission line, set `shared_feedline` in the readout memory.
Each entry specifies the portion of a pole's energy decay emitted into that
line and its coupling phase. The collective collapse operator is
$L=\sum_p e^{i\phi_p}\sqrt{\kappa_{p,\rm shared}} a_p$. Each pole's
remaining decay enters an independent bath. Shared-loss poles evolve in a
common rotating frame with their nominal frequency differences retained.
An example with two assumed poles follows.

```json
{
  "representation": "fock_trajectory",
  "step_ns": 0.02,
  "poles": [
    {"name": "r0", "frequency_GHz": 6.5, "energy_decay_per_ns": 0.04,
     "input_decay_per_ns": 0.02, "levels": 4,
     "dispersive_shifts_MHz": {"q0": [0, -2.4, -4.8]}},
    {"name": "r1", "frequency_GHz": 6.55, "energy_decay_per_ns": 0.03,
     "input_decay_per_ns": 0.015, "levels": 4,
     "dispersive_shifts_MHz": {"q1": [0, -2, -4]}}
  ],
  "shared_feedline": {
    "r0": {"rate_per_ns": 0.02, "phase_rad": 0},
    "r1": {"rate_per_ns": 0.015, "phase_rad": 0.25}
  }
}
```

Declare one receiver per acquisition. The following operation integrates the
emitted field in a normalized rectangular temporal mode. The receiver adds
vacuum noise with variance 1/2 per quadrature and includes the efficiency
of the observed port. The classifier returns `1` when the measured IQ rotated
by minus `angle_rad` lies above `threshold` on its real axis. The reference
plane is the emitted field with the coherent incident baseline displaced.

```json
{
  "op": "measure", "key": "syndrome", "qubits": ["q0"],
  "instrument": {
    "model": "persistent_dispersive", "outcome": "classified",
    "duration_ns": 80, "drive_duration_ns": 60,
    "drives": [{"resonator": "r0", "frequency_GHz": 6.5,
                "amplitude_sqrt_photons_per_ns": 0.08}],
    "receiver": {"port": "shared", "efficiency": 0.6, "lo_frequency_GHz": 6.5,
                 "angle_rad": 0.25, "threshold": 0.1}
  }
}
```

A subsequent `evolve` with `condition = {"key":"syndrome","equals":"1"}`
can apply a reset pulse while the field rings down. The solver uses split
Hamiltonian exponential steps and normalized complex Itô diffusion for the
bath channels. Decrease `step_ns`, increase the retained resonator levels,
and compare held-out observables within sampling uncertainty to assess
numerical convergence. `sampling.readout_solver` reports the largest step
taken, total steps across shots, and largest sampled population at each
resonator cutoff. A PASS checks probability balance and propagation norms;
the stochastic state is explicitly normalized at each step.
`sampling.final_readout_photons` and each
`observe` report conditional photon occupations and population at the
highest retained photon level. When an integration has an appreciable
boundary population, increasing the cutoff changes the predicted response.
Calibrating the receiver phase, gain, efficiency, threshold and bath rates
requires independent measurements.

The bundled four-pole example acquires each qubit in succession on one
shared output. It uses the full 2,187-state gate-demo circuit and retains
two photon levels per resonator, giving 34,992 joint amplitudes. Twelve
shots produce 48 IQ points. Each recorded bit is the threshold decision
on the corresponding point. The intentionally short 0.5 ns windows and
assumed receiver parameters exercise recording and photon memory.

```sh
emulateqpu init --example four-pole-readout --output readout-example
emulateqpu run readout-example/request.json --output readout-run
```

## Use extracted or measured parameters

With field-identified pole IDs, `fullwave from-extraction --readout-modes`
accepts an additional `--persistent-readout-levels` JSON file such as
`{"q0": 5}`. For the coherent representation give
`--coherent-readout-qubits` a JSON list such as `["q0", "q1"]`. The
builder binds the selected poles, all their data-mode
cross-Kerr shifts, signed terminal loading, and the qualification identity.
To model one source at a time, retain its frequency across the selected
poles. Edit the generated program to insert waits and further readout windows.
This path uses port-to-mode loading for the coherent drive. The existing
endpoint IQ path uses scattering data for its receiver baseline.

The public-data replay includes a measured transmon readout reference and
a separately measured transition-rate reference. These apply to the
published devices and their reported operating conditions.
[Public readout calibration](READOUT_CALIBRATION.md)
