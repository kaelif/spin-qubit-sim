"""A small Lindblad master-equation solver written from scratch with NumPy/SciPy.

The Lindblad equation describes how a quantum state (density matrix rho) evolves
when the system loses energy to, or gets scrambled by, its environment:

    d rho / dt = -i [H, rho] + sum_k ( L_k rho L_k^dagger - 1/2 {L_k^dagger L_k, rho} )

H is the Hamiltonian (the "coherent" part: precession, driving pulses).
Each L_k is a collapse operator (the "noisy" part):
    - sqrt(1/T1) * sigma_minus      -> energy relaxation (T1)
    - sqrt(gamma_phi / 2) * sigma_z -> pure dephasing (adds to T2)

Because the equation is linear in rho, we can flatten rho into a vector and write
the right-hand side as one matrix (the "Liouvillian" superoperator). For a
time-independent H the exact solution is then rho(t) = expm(Liouvillian * t) rho(0).
"""

import numpy as np
from scipy.linalg import expm

from .operators import SM, SZ, SX


def qubit_hamiltonian(detuning: float = 0.0, rabi_freq: float = 0.0) -> np.ndarray:
    """Spin qubit in the frame rotating with the drive (rotating-wave approximation).

    detuning:  how far the drive frequency is from the qubit frequency (rad / time unit)
    rabi_freq: drive strength; sets how fast the population oscillates (rad / time unit)
    """
    return -0.5 * detuning * SZ + 0.5 * rabi_freq * SX


def collapse_operators(t1: float = np.inf, t2: float = np.inf) -> list:
    """Collapse operators that give the requested T1 and T2.

    Physics constraint: T2 <= 2 * T1. The total coherence decay rate is
    1/T2 = 1/(2*T1) + gamma_phi, so the pure dephasing rate is
    gamma_phi = 1/T2 - 1/(2*T1).
    """
    if t2 > 2 * t1:
        raise ValueError("Unphysical: T2 cannot exceed 2*T1.")
    ops = []
    gamma1 = 0.0 if np.isinf(t1) else 1.0 / t1
    if gamma1 > 0:
        ops.append(np.sqrt(gamma1) * SM)
    gamma_phi = (0.0 if np.isinf(t2) else 1.0 / t2) - gamma1 / 2
    if gamma_phi > 1e-15:
        ops.append(np.sqrt(gamma_phi / 2) * SZ)
    return ops


def liouvillian(h: np.ndarray, c_ops: list) -> np.ndarray:
    """Build the superoperator so that d vec(rho)/dt = L @ vec(rho).

    Uses column-stacking: vec(A rho B) = (B^T kron A) vec(rho).
    """
    d = h.shape[0]
    eye = np.eye(d)
    lv = -1j * (np.kron(eye, h) - np.kron(h.T, eye))
    for c in c_ops:
        cdc = c.conj().T @ c
        lv += np.kron(c.conj(), c) - 0.5 * np.kron(eye, cdc) - 0.5 * np.kron(cdc.T, eye)
    return lv


def evolve(rho0: np.ndarray, h: np.ndarray, c_ops: list, times) -> np.ndarray:
    """Return rho(t) for every t in `times` (array of shape [len(times), d, d])."""
    d = rho0.shape[0]
    lv = liouvillian(h, c_ops)
    vec0 = rho0.reshape(-1, order="F")
    out = np.empty((len(times), d, d), dtype=complex)
    for i, t in enumerate(times):
        out[i] = (expm(lv * t) @ vec0).reshape(d, d, order="F")
    return out
