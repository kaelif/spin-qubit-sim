"""Simulated versions of the standard experiments used to characterize a qubit.

Each function returns the excited-state population P1 at each time point,
which is what a real experiment measures (averaged over many repetitions).
"""

import numpy as np

from .lindblad import qubit_hamiltonian, collapse_operators, evolve
from .operators import GROUND, EXCITED, rotation, apply_unitary, excited_population


def rabi(times, rabi_freq, t1=np.inf, t2=np.inf, detuning=0.0):
    """Drive the qubit continuously from the ground state and watch it oscillate.

    Without noise, P1(t) = sin^2(rabi_freq * t / 2). Noise makes the oscillations decay.
    The Rabi frequency tells you how long a pi pulse is: t_pi = pi / rabi_freq.
    """
    h = qubit_hamiltonian(detuning=detuning, rabi_freq=rabi_freq)
    states = evolve(GROUND, h, collapse_operators(t1, t2), times)
    return np.array([excited_population(r) for r in states])


def t1_decay(times, t1, t2=None):
    """Energy relaxation: prepare the excited state, wait, measure.

    P1(t) = exp(-t / T1).
    """
    t2 = 2 * t1 if t2 is None else t2
    h = qubit_hamiltonian()
    states = evolve(EXCITED, h, collapse_operators(t1, t2), times)
    return np.array([excited_population(r) for r in states])


def ramsey(times, detuning, t1, t2):
    """Ramsey experiment: pi/2 pulse, free evolution for time t, pi/2 pulse, measure.

    The qubit precesses at the detuning frequency while its coherence decays,
    so P1(t) oscillates at `detuning` inside an envelope that decays with T2.
    Pulses are treated as instantaneous and perfect.
    """
    half_pi = rotation("x", np.pi / 2)
    rho_after_first = apply_unitary(GROUND, half_pi)
    h = qubit_hamiltonian(detuning=detuning)
    states = evolve(rho_after_first, h, collapse_operators(t1, t2), times)
    return np.array([excited_population(apply_unitary(r, half_pi)) for r in states])


def add_shot_noise(p1, shots=500, rng=None):
    """Turn exact probabilities into what a real measurement would give.

    Each point is estimated from `shots` repeated single-shot measurements,
    so it carries binomial (shot) noise.
    """
    rng = np.random.default_rng() if rng is None else rng
    p = np.clip(p1, 0.0, 1.0)
    return rng.binomial(shots, p) / shots
