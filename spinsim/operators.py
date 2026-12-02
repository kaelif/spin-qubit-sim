"""Basic single-qubit operators and states.

Convention used throughout this project:
    |0> = ground state  = [1, 0]
    |1> = excited state = [0, 1]
"""

import numpy as np

# Pauli matrices
SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)
I2 = np.eye(2, dtype=complex)

# Lowering operator: takes the excited state |1> down to the ground state |0>
SM = np.array([[0, 1], [0, 0]], dtype=complex)

# Projector onto the excited state, used to "measure" the excited-state population
P1 = np.array([[0, 0], [0, 1]], dtype=complex)

GROUND = np.array([[1, 0], [0, 0]], dtype=complex)   # density matrix |0><0|
EXCITED = np.array([[0, 0], [0, 1]], dtype=complex)  # density matrix |1><1|


def rotation(axis: str, angle: float) -> np.ndarray:
    """Ideal (instantaneous) rotation of the qubit about the x, y or z axis.

    R = exp(-i * angle/2 * sigma). A rotation by pi about x is a "pi pulse"
    (flips |0> <-> |1>); by pi/2 it is a "pi/2 pulse" (puts the qubit on the equator).
    """
    sigma = {"x": SX, "y": SY, "z": SZ}[axis]
    return np.cos(angle / 2) * I2 - 1j * np.sin(angle / 2) * sigma


def apply_unitary(rho: np.ndarray, u: np.ndarray) -> np.ndarray:
    return u @ rho @ u.conj().T


def excited_population(rho: np.ndarray) -> float:
    """Probability of measuring the qubit in the excited state."""
    return float(np.real(np.trace(P1 @ rho)))
