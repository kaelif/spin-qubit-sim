# spin-qubit-sim

A small, tested simulator for a single spin qubit losing information to its environment, plus the calibration experiments used to measure how fast that happens.

The core solver is written from scratch in NumPy/SciPy and checked against exact analytic results and against [QuTiP](https://qutip.org), the standard open-source library for this kind of simulation.

## What it does

| Experiment | What it measures | Output |
|---|---|---|
| **Rabi oscillations** | How fast a drive pulse flips the qubit (sets the length of a pi pulse) | `figures/rabi.png` |
| **T1 measurement** | Energy relaxation time: how long the excited state survives | `figures/t1_fit.png` |
| **Ramsey measurement** | Coherence time T2: how long the qubit keeps its phase | `figures/ramsey_fit.png` |

The T1 and Ramsey experiments add realistic shot noise (each point is estimated from a finite number of repeated measurements) and then **fit the noisy data to recover T1 and T2**, which is how these values are calibrated on real hardware.

![Ramsey fit](figures/ramsey_fit.png)

## The physics in brief

A qubit's state is described by a 2x2 density matrix ρ. Its evolution follows the **Lindblad master equation**:

dρ/dt = −i[H, ρ] + Σₖ ( Lₖ ρ Lₖ† − ½{Lₖ†Lₖ, ρ} )

- **H** (the Hamiltonian) is the coherent part: the qubit precessing, and drive pulses rotating it.
- **Lₖ** (collapse operators) model noise from the environment:
  - √(1/T1) σ₋ — energy relaxation (the qubit decays from excited to ground)
  - √(γφ/2) σz — pure dephasing (the qubit's phase gets scrambled), with γφ = 1/T2 − 1/(2T1)

Because the equation is linear in ρ, the solver flattens ρ into a vector, builds the equation as one 4x4 matrix (the *Liouvillian*), and evolves it exactly with a matrix exponential.

## How it's tested

`tests/test_physics.py` checks that:

- the state stays a valid quantum state (trace 1, Hermitian, no negative probabilities)
- unphysical inputs are rejected (T2 > 2·T1)
- Rabi, T1 and Ramsey results match their exact analytic formulas to 1e-10
- fitting noisy simulated data recovers the true T1 and T2
- results match QuTiP's `mesolve` (runs when QuTiP is installed)

Tests run automatically on every push via GitHub Actions.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
python scripts/run_demo.py
```

## Project structure

```
spinsim/
  operators.py    Pauli matrices, states, ideal pulses
  lindblad.py     Hamiltonian, collapse operators, Liouvillian solver
  experiments.py  Rabi, T1 and Ramsey experiments; shot noise
  fitting.py      Curve fits that recover T1 and T2
scripts/run_demo.py
tests/test_physics.py
```

## Roadmap

- [ ] **Hahn echo:** add a pi pulse halfway through the Ramsey sequence and show it cancels slow, random frequency noise (quasi-static noise), separating T2* from T2
- [ ] **Quasi-static noise model:** average Ramsey over random detunings to show Gaussian decay
- [ ] **Time-dependent pulses:** shaped drive pulses solved with an ODE integrator, validated against the exact solver
- [ ] **Relation to hardware:** parameters for spin qubits in silicon colour centres
