"""Run the three experiments, fit the noisy data, and save plots to figures/."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spinsim import rabi, t1_decay, ramsey, add_shot_noise, fit_t1, fit_ramsey

# Times in microseconds; frequencies in rad/us. Values are illustrative.
TRUE_T1, TRUE_T2 = 40.0, 15.0
FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(exist_ok=True)
rng = np.random.default_rng(42)

# 1. Rabi oscillations
t = np.linspace(0, 30, 300)
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(t, rabi(t, rabi_freq=1.0), label="no noise", alpha=0.6)
ax.plot(t, rabi(t, rabi_freq=1.0, t1=TRUE_T1, t2=TRUE_T2), label=f"T1={TRUE_T1}, T2={TRUE_T2}")
ax.set(xlabel="drive time (us)", ylabel="P(excited)", title="Rabi oscillations", ylim=(-0.05, 1.3))
ax.legend(loc="upper center", ncol=2)
fig.tight_layout()
fig.savefig(FIG_DIR / "rabi.png", dpi=150)

# 2. T1 measurement and fit
t = np.linspace(0, 150, 60)
data = add_shot_noise(t1_decay(t, TRUE_T1), shots=500, rng=rng)
t1_fit, t1_err = fit_t1(t, data)
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(t, data, "o", ms=4, label="simulated measurement (500 shots)")
ax.plot(t, np.exp(-t / t1_fit), label=f"fit: T1 = {t1_fit:.1f} ± {t1_err:.1f} us")
ax.set(xlabel="wait time (us)", ylabel="P(excited)", title=f"T1 measurement (true T1 = {TRUE_T1} us)")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "t1_fit.png", dpi=150)

# 3. Ramsey measurement and T2 fit
t = np.linspace(0, 50, 200)
detuning = 2 * np.pi * 0.2
data = add_shot_noise(ramsey(t, detuning, TRUE_T1, TRUE_T2), shots=500, rng=rng)
t2_fit, t2_err, f_fit = fit_ramsey(t, data, detuning_guess=detuning)
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(t, data, "o", ms=3, label="simulated measurement (500 shots)")
ax.plot(t, 0.5 + 0.5 * np.exp(-t / t2_fit), "--", label=f"fitted envelope: T2 = {t2_fit:.1f} ± {t2_err:.1f} us")
ax.set(xlabel="free evolution time (us)", ylabel="P(excited)", title=f"Ramsey measurement (true T2 = {TRUE_T2} us)")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "ramsey_fit.png", dpi=150)

print(f"T1: true {TRUE_T1}, fitted {t1_fit:.2f} ± {t1_err:.2f}")
print(f"T2: true {TRUE_T2}, fitted {t2_fit:.2f} ± {t2_err:.2f}")
print(f"Figures saved to {FIG_DIR}")
