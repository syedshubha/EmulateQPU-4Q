# Slurm execution for Palace field jobs and circuit studies

Use a shared filesystem visible to the submission and compute nodes. The field
profile names the direct Linux Palace executable, its build manifest, an
installed EmulateQPU-4Q Python environment, and the site's allocation. Use a build
manifest that records the executable's SHA-256 under `executable_sha256`. Keep
the manifest with the solver version and build information for the run.

```json
{
  "schema": "emulateqpu.field_slurm_profile.v1",
  "shared_filesystem": true,
  "shared_root": "/shared/qpu4",
  "python": "/shared/qpu4/venv/bin/python",
  "palace_binary": "/shared/qpu4/solver/palace-x86_64.bin",
  "build_manifest": "/shared/qpu4/solver/build.json",
  "partition": "cpu",
  "account": "example-account",
  "nodes": 1,
  "mpi_ranks": 2,
  "memory_mb": 2048,
  "wall_time": "00:05:00"
}
```

Set `mpi_type` only if the site requires an explicit Slurm MPI plugin. The
field workflow uses one `srun` step with one CPU thread per rank. The
allocation sets memory per node. The batch worker runs from the controlling
shell, using the scheduler's wall limit. Slurm accounts for remote MPI ranks.
The job step's `MaxRSS` is a maximum task value. [Slurm srun](https://slurm.schedmd.com/srun.html) · [Slurm sacct](https://slurm.schedmd.com/sacct.html)

Stage a CPU Palace `Electrostatic`, `Eigenmode`, `Driven`, or `Magnetostatic`
case under the shared root. Planning
hashes the source config, mesh, direct executable, build record, and any
additional `--input` files. Additional paths resolve relative to the source
config. Rendering creates a fresh run directory, copies the config with an
absolute mesh path, and points `Problem.Output` into the run's `raw/` directory.

```sh
emulateqpu field plan case/eigenmode.json --profile field-site.json \
  --input field-inputs.json --require-table port-EPR.csv=2 --output field-plan.json
emulateqpu field render field-plan.json --output /shared/qpu4/case/eigenmode-slurm
emulateqpu field submit /shared/qpu4/case/eigenmode-slurm
emulateqpu field status /shared/qpu4/case/eigenmode-slurm
emulateqpu field collect /shared/qpu4/case/eigenmode-slurm
```

Set each `--require-table` count for the actual case. `terminal-C.csv` must have
at least one row and capacitance column per declared terminal. `eig.csv` must
have at least the configured mode count. `port-S.csv` is required for driven jobs. For
a driven sweep, also declare its expected frequency-row count, for example
`--require-table port-S.csv=21`. For current-sourced magnetostatic runs with
flux pickups, planning requires at least one row per source in both
`surface-F.csv` and `terminal-I.csv`. Render into the frozen case's
`magnetostatic-slurm` directory to use the
[static flux reducer](REFERENCE_HARDWARE.md#static-flux-transfer).
`status` combines verified outputs with
accounting for a successful job and one MPI step at the requested rank count.
Both `status` and `collect` also verify the solver's actual `Problem.MPISize`
from `raw/palace.json`. `collect` verifies output tables and hashes without
querying the scheduler. Use `raw/` at the original shared path for field-model
qualification, which includes mesh, port, and convergence checks.
For another attempt, confirm the previous job has stopped, render into a fresh
directory, and retain the previous records.

### Live acceptance pilot

1. With a site allocation, submit the same small eigenmode fixture twice on one
   node, changing only the rank count between one and two. Keep the same mesh,
   pinned solver build, and solver tolerances. Confirm both jobs through
   `field status` and `field collect`.
2. Compare frequencies of the same isolated modes across ranks. Use a fixed
   pilot tolerance of `1e-6 GHz` absolute and `1e-8` relative, and record the mode
   identities and residuals with the job receipts. Retain both elapsed times
   and the step accounting, including rank counts and available RSS.

## Circuit study arrays

### Chain noise and trajectory studies

A chain request can carry the following optional `noise` object.

```json
{
  "model": "dressed_markov_trajectories",
  "trajectories": 32,
  "modes": {
    "q0": {
      "T1_ns": 42000,
      "T2_ns": 56000,
      "thermal_excited_population": 0.012,
      "two_level_defects": [{"frequency_GHz": 5.12, "coupling_MHz": 0.2, "linewidth_MHz": 4.0}]
    }
  },
  "flux_noise_Phi0_sqrt_ns": {"c01": 0.00002}
}
```

`T1_ns` is the population time constant of the isolated 0–1 pair. Its upward and downward rates add to `1/T1_ns`, and their ratio gives the declared steady-state excited population. Every noise object names its `model`. The `dressed_markov_trajectories` model diagonalizes the idle coupled Hamiltonian. For each local adjacent-level dipole it keeps the matrix elements leading to lower energy, with an independent reverse jump at finite temperature. The flat bath has the isolated oscillator strength and the thermal rate ratio at each coupled transition frequency. A weak defect adds a Lorentzian downward rate at that frequency. Its linewidth is the full width at half maximum. Transitions from the same dipole contribute coherently to one jump in each direction. This broadband approximation leaves the zero-temperature T1 ground state stationary. During a pulse the bath basis remains fixed at the idle working point. The dressed eigensystem and matrix transforms contribute quadratic storage to the plan. Its jump and loss operators are dense within each parity sector, so each driven noisy step costs much more than with local jumps. The `local_markov_trajectories` model preserves the prior sparse local-level jumps for replay. [Dissipation in coupled circuit QED](https://arxiv.org/abs/1107.3990)

`T2_ns` sets the intrinsic 0–1 pure-dephasing rate to `1/T2_ns - 1/(2*T1_ns)` above the declared T1 contribution. For the dressed bath the level-number operator retains its zero-frequency part. White flux noise uses the instantaneous first derivative of the Hamiltonian. Thermal excitation, defects and flux noise contribute separately.

#### Slow drift across acquisitions

Add a top-level `drift` object to a request. This example defines an RMS qubit shift of 1 MHz and a coupler offset of 0.0001 flux quanta. The sampling interval is 10 ms. Each job holds its physical parameters fixed during the complete program.

```json
{
  "model": "band_limited_1_over_f",
  "scope": "job",
  "seed": 73,
  "frequency_band_Hz": [0.001, 10],
  "interval_s": 0.01,
  "start_index": 0,
  "rms": {
    "qubit_frequency_GHz": {"q0": 0.001},
    "coupler_flux_Phi0": {"c01": 0.0001},
    "drive_gain_fraction": {"q0": 0.004},
    "drive_phase_rad": {"q0": 0.01}
  }
}
```

Increase `start_index` across jobs and keep the drift seed fixed to sample one continuous process. A finite-shot request can set `scope` to `shot` to advance the index for each shot. Each source has independent Gaussian sine and cosine quadratures with equal power per logarithmic frequency bin. The finite series approximates 1/f within the declared band. `tones` defaults to 64, and the upper cutoff must respect the acquisition Nyquist limit. The declared RMS is an ensemble standard deviation.

The frequency offset shifts the isolated transmon's 0–1 frequency at fixed charging energy. The coupler retains its maximum Josephson energy as its flux bias changes. Gain and phase act on the transmitted waveforms. `readout_phase_rad` uses the QND channel name or persistent resonator name and rotates its incident tone. Supply a fixed classifier angle and threshold to emulate a classifier frozen at calibration. `defect_frequency_GHz` uses the mode label and zero-based position in its noise defect list, for example `{"q0:0": 0.0002}`. Job results expose `drift.offsets`; shot results expose `sampling.drift`. Each entry includes the physical acquisition time, seed, offsets and realized request hash. `emulateqpu.drift.realize_drift(request, index=i)` returns that concrete input and realization for independent replay.

The trajectories evolve through waits, pulses, feedback latency and the interval before the endpoint measurement. Each shot of a multi-input process shares its jumps across all input columns. A finite trajectory ensemble estimates the channel with sampling error and preserves its trace in expectation for each input. A checkpoint rebuilds the same noise stream from the request seed and compiled stage index. To use the Slurm array, create tasks with identical device, program, and bath parameters and a distinct top-level `seed` for each task. Pool unconditional populations and process metrics with weights proportional to each task's initial trajectory count. For a classified measurement, pool each record's probability and its unnormalized conditional state before renormalizing. Use variability across independent seeds to assess sampling error.

The coupled noise reference test compares 384 seeded circuit trajectories
with a QuTiP master equation built from independent scqubits transmon
operators and independently assembled bath collapse operators. It drives one
physical line with signed routing to both data qubits and their coupler and
checks populations and Ramsey quadratures at two times. The accelerated
T1, T2, and thermal parameters exercise the transitions over a short test
window. Run the check with `just reference`.

### Idle evolution on large chain bases

Large dressed encodings first use overlap-tracking Davidson. The automatic
assignment requires each encoded state to carry over half of its bare row's
weight and pass the orthogonality check. Ambiguous assignments use the
shift-invert search. Long idle segments can cache up to 128 low-energy modes
per parity, in addition to the encoded modes. The solver bounds the
spectral error using the full Hamiltonian's eigenvector residuals. If
defects in occupied dressed modes consume more than half the error budget,
the solver can refine the largest contributors in a cache dedicated to idle
evolution. When the remaining amplitude exceeds the available budget, the
solver tries a Krylov expansion of that remainder. It integrates the squared
residual of the proposed phase expansion to bound the error at every requested
sample. If the full-interval error bound exceeds its allowance, the solver
can restart the correction on shorter segments and allocate the allowance
in proportion to segment duration. Unitary propagation preserves the bound
on the error carried forward from earlier segments. Columns whose corrections
fail the bound use the full sparse exponential. For a long idle, the solver
logs the fallback before evaluating it, including the duration, state count,
number of affected columns, and tolerances.

For large noisy idle, the cached basis instead uses up to 64 complex-energy
modes per generator block. The contractive no-jump evolution gives a
similar residual bound. The reduced action must also certify the normalized
output and put the survival threshold below its lower bound. Possible jumps
use the full-space evolution to locate the event. A stricter solver tolerance,
stronger bath or substantial higher-energy component can trigger fallback.

On a full five-data chain of 19,683 states, four inputs mixed with a
`1e-3` low-energy amplitude propagated through a 100 ns idle in about 9 s
with a cold basis and 43 ms with the basis cached. The maximum state-column
error versus individually computed spectral phases was below `6e-14` on that
example. The one-trajectory noisy benchmark used four inputs, 25 µs T1,
35 µs T2, 2% thermal population and `rtol=1e-8`. Its no-event interval used
the reduced action and took about 18 s cold and 16 ms warm. Run time depends
on the input, tolerance and bath.

A resonant 24 ns Gaussian q0 pulse on the full 19,683-state chain left
`4.98e-4` amplitude outside the dressed subspace and `4.15e-8` outside
the low-energy cache. A 100 ns idle accepted the Krylov correction at both
tolerances with `atol=1e-12`. With the low-energy cache already built, it
took 1.56 s at `rtol=1e-10` and 0.21 s at `rtol=1e-8` on the test
machine. These timings include constructing the small residual spaces.
The idle took 17.5 s at `rtol=1e-10` with an empty cache. The results
agreed within `8.11e-14` and `1.75e-12` in state norm with a reference
using dressed eigenphases and a full sparse exponential for all undressed
amplitudes.

With the saved Gaussian post-pulse state and a warm low-energy cache, a
1 µs idle took 0.13 s at `rtol=1e-8` and 2.51 s at `rtol=1e-10` in a local
run with `atol=1e-12`. Both runs passed the residual test. At the tighter
tolerance, the idle refinement reduced the defect from the dominant dressed
modes enough to leave room for the Krylov correction.

### Configure the site profile

Use a circuit profile with the installed Python interpreter and a run directory
visible at the same path on all participating nodes. Set `max_array_size`
to the smaller of the site's `MaxArraySize` and any per-array task limit. The
default is 1001. Set `array_concurrency` to the number of independent circuit
workers the allocation permits. Allow time for Python startup, checkpointing,
and writing the result when setting the Slurm wall limit.
[Slurm array limits](https://slurm.schedmd.com/job_array.html)

```json
{
  "shared_filesystem": true,
  "shared_root": "/shared/qpu4",
  "python": "/shared/qpu4/venv/bin/python",
  "partition": "cpu",
  "memory_mb": 1024,
  "wall_time": "00:05:00",
  "array_concurrency": 2,
  "max_array_size": 1001,
  "max_retries": 1
}
```

```sh
emulateqpu hpc render study.json --profile circuit-site.json --output /shared/qpu4/circuit-run
emulateqpu hpc submit /shared/qpu4/circuit-run
emulateqpu hpc status /shared/qpu4/circuit-run
emulateqpu hpc collect /shared/qpu4/circuit-run
```

Large studies use successive arrays with local indices starting at zero and a
stable mapping to the original tasks. For an incomplete study,
`emulateqpu hpc submit /shared/qpu4/circuit-run --retry` checks queue and
accounting evidence before submitting the unfinished indices. After a worker
is killed, the retry archives its dispatch lock only if the request and task
match and Slurm confirms the exact owning cluster, array element, and job have
stopped. An indeterminate submission or a lock with ambiguous ownership
requires inspection. [Slurm job states](https://slurm.schedmd.com/job_state_codes.html)

A single-node Linux acceptance run with Slurm 24.11.5 and `MaxArraySize=2`
completed five four-qubit circuit tasks across three initial arrays. A retry
while tasks were active was refused. Cancelling one pending element led to a
retry of just that global task, and all five collected states and result
summaries matched serial execution exactly. In a separate run a running
element was killed. The retry archived its matching lock and completed the
task on the second attempt. These runs used a local container and Slurm
accounting. Production-site and multi-node acceptance remain open.

For site acceptance, run a small study that spans multiple arrays. Compare
collected circuit results with serial execution for the same task seeds.
Verify that an early retry is refused, cancel one pending test element, and
confirm that only its global task index is resubmitted. Retain the scripts,
task map, per-attempt receipts, and `sacct` records with the Slurm version,
node list, and site limits. Repeat on multiple allocated nodes before reporting
multi-node scaling. The Palace pilot above exercises MPI within a field solve.

Circuit arrays parallelize independent requests. Each worker reads the full
study and plan and evolves one request on one CPU process. Measure start-up
and total time as the study grows. For larger circuits or repeated measurements,
report the retained basis dimension, excitation cutoff, branch count, peak
memory, and numerical agreement as the cutoff increases. For example, the
uncapped three-level model with four data qubits and three couplers has 2,187
basis states. Two ideal full-register measurements with a reported leakage
outcome have up to 289 outcome sequences, above the current 256-branch limit.

### Numerical threads for a circuit task

Set `resources.numerical_threads` to an integer from 1 through 256. The worker initializes OpenMP, OpenBLAS, MKL, BLIS and Accelerate thread-count environment variables before importing NumPy or SciPy. The direct Python API also applies `threadpoolctl` to supported libraries already loaded in the process. Run through the CLI worker for libraries that read their limits only at startup. Threaded dense eigensolvers and matrix products can use these cores. SciPy's sparse matrix kernels and the DOP853 time steps retain their existing execution model.

A study can use different thread counts across tasks. The study plan records the largest per-worker request, and each task plan and receipt records its own count. When rendering a Slurm study, set `cpus_per_task` to at least the largest requested thread count.
