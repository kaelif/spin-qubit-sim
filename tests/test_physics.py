"""Tests that check the simulator obeys basic physics and matches known exact results."""

import numpy as np
import pytest

from spinsim import (
    qubit_hamiltonian, collapse_operators, evolve,
    rabi, t1_decay, ramsey, add_shot_noise, fit_t1, fit_ramsey,
)
from spinsim.operators import GROUND, rotation, apply_unitary

TIMES = np.linspace(0, 20, 101)


# --- A density matrix must stay a valid quantum state -------------------------

@pytest.fixture
def noisy_states():
    rho0 = apply_unitary(GROUND, rotation("y", 1.0))
    h = qubit_hamiltonian(detuning=0.7, rabi_freq=1.3)
    return evolve(rho0, h, collapse_operators(t1=5.0, t2=3.0), TIMES)


def test_trace_is_preserved(noisy_states):
    traces = np.real(np.trace(noisy_states, axis1=1, axis2=2))
    assert np.allclose(traces, 1.0, atol=1e-10)


def test_state_stays_hermitian(noisy_states):
    for rho in noisy_states:
        assert np.allclose(rho, rho.conj().T, atol=1e-10)


def test_state_stays_positive(noisy_states):
    for rho in noisy_states:
        assert np.min(np.linalg.eigvalsh(rho)) > -1e-10


def test_t2_longer_than_2t1_is_rejected():
    with pytest.raises(ValueError):
        collapse_operators(t1=1.0, t2=3.0)


# --- Compare against exact analytic formulas ---------------------------------

def test_rabi_matches_sin_squared_without_noise():
    omega = 1.1
    assert np.allclose(rabi(TIMES, omega), np.sin(omega * TIMES / 2) ** 2, atol=1e-10)


def test_t1_decay_is_exponential():
    t1 = 4.0
    assert np.allclose(t1_decay(TIMES, t1), np.exp(-TIMES / t1), atol=1e-10)


def test_ramsey_without_t1_matches_formula():
    # With pure dephasing only, P1(t) = (1 + exp(-t/T2) cos(detuning * t)) / 2
    detuning, t2 = 1.5, 6.0
    p1 = ramsey(TIMES, detuning, t1=np.inf, t2=t2)
    expected = 0.5 * (1 + np.exp(-TIMES / t2) * np.cos(detuning * TIMES))
    assert np.allclose(p1, expected, atol=1e-10)


# --- Calibration: recover the true parameters from noisy simulated data -------

def test_fit_recovers_t1_from_noisy_data():
    rng = np.random.default_rng(0)
    true_t1 = 4.0
    data = add_shot_noise(t1_decay(TIMES, true_t1), shots=1000, rng=rng)
    t1_fit, _ = fit_t1(TIMES, data)
    assert t1_fit == pytest.approx(true_t1, rel=0.05)


def test_fit_recovers_t2_from_noisy_ramsey():
    rng = np.random.default_rng(1)
    true_t2, detuning = 6.0, 1.5
    data = add_shot_noise(ramsey(TIMES, detuning, t1=10.0, t2=true_t2), shots=1000, rng=rng)
    t2_fit, _, freq_fit = fit_ramsey(TIMES, data, detuning_guess=detuning)
    assert t2_fit == pytest.approx(true_t2, rel=0.1)
    assert freq_fit == pytest.approx(detuning, rel=0.02)


# --- Cross-check against QuTiP, the standard library (skipped if not installed)

def test_matches_qutip():
    qutip = pytest.importorskip("qutip")
    t1, t2, omega = 5.0, 3.0, 1.2
    h = qubit_hamiltonian(rabi_freq=omega)
    c_ops = collapse_operators(t1, t2)
    ours = evolve(GROUND, h, c_ops, TIMES)
    result = qutip.mesolve(
        qutip.Qobj(h), qutip.Qobj(GROUND), TIMES, [qutip.Qobj(c) for c in c_ops]
    )
    for rho_ours, rho_qt in zip(ours, result.states):
        assert np.allclose(rho_ours, rho_qt.full(), atol=1e-5)
