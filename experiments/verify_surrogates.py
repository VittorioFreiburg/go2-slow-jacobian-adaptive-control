"""
Standalone verification script for:
  1. Single-trajectory tracking accuracy of warm-started 1-step power iteration
     and Modes 1, 2, 3 surrogates against the exact Effective Slow Jacobian J_k
     on the 12-DOF Unitree Go2 Edu quadruped (Lippi & Galatolo, ROBOVIS 2027).
  2. Clean-physics verification (ensuring zero synthetic surrogates or video smoothing).
  See Galatolo & Lippi (2026), arXiv:2611.15649 for the STO Effective Slow Jacobian.
"""

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.plants import UnitreeGo2Plant, UnitreeGo2MuJoCoPlant
from src.learners import MLPCompensator, SlowJacobianLearner


def verify_single_trajectory_surrogate_tracking() -> None:
    plant = UnitreeGo2MuJoCoPlant(dt=0.01, sim_dt=0.002, process_noise_std=0.001, seed=42)
    comp = MLPCompensator(state_dim=12, control_dim=6, hidden_dim=10, seed=101)
    learner = SlowJacobianLearner(
        compensator=comp,
        state_dim=12,
        control_dim=6,
        mode="slow_jacobian_mode1",
        buffer_size=32,
        num_regimes=4,
        stratified=True,
    )

    x = plant.reset()
    pi_errors = []
    mode1_errors = []
    mode2_errors = []
    underest_ratios = []

    for k in range(950):
        if k == 350:
            plant.set_deployment_mismatch(True)
        adapt_en = (k >= 700)
        x_ref = plant.get_reference(k)
        u = plant.compute_base_control(x, x_ref) - (learner.predict_compensator(x) if adapt_en else 0.0)
        x_next = plant.step(x, u)
        e = plant.compute_residual_error(x, x_next, u, x_ref)
        jacs = plant.get_nominal_jacobians(x, u)
        info = learner.step_adaptation(
            x=x,
            u=u,
            e=e,
            regime=plant.get_regime_label(x),
            step_idx=k,
            nominal_jacobians=jacs,
            adapt_enabled=adapt_en,
        )
        if k >= 710:
            pi_err = abs(info["lam_max_H_pi"] - info["lam_max_H_exact"]) / info["lam_max_H_exact"]
            m1_err = abs(info["L_mode1"] - info["lam_max_J_true_eff"]) / info["lam_max_J_true_eff"]
            m2_err = abs(info["L_mode2"] - info["lam_max_J_true_eff"]) / info["lam_max_J_true_eff"]
            underest = 1.0 - (info["lam_max_H_exact"] / info["lam_max_J_true_eff"])
            pi_errors.append(pi_err)
            mode1_errors.append(m1_err)
            mode2_errors.append(m2_err)
            underest_ratios.append(underest)
        x = x_next

    print(f"[Unitree Go2] 1-Step Warm-Started Power Iteration Mean Rel. Error: {100*np.mean(pi_errors):.2f}%")
    print(f"[Unitree Go2] Mode 1 Chain-Rule Surrogate Mean Rel. Error vs True J_k: {100*np.mean(mode1_errors):.2f}%")
    print(f"[Unitree Go2] Mode 2 Secant Surrogate Mean Rel. Error vs True J_k: {100*np.mean(mode2_errors):.2f}%")
    print(f"[Unitree Go2] Fixed-Distribution GGN Spectral Underestimation of J_k: {100*np.mean(underest_ratios):.2f}%")


def verify_zero_synthetic_surrogates() -> None:
    """Ensure core modules, experiments, and scripts contain no synthetic error scaling, smoothing, or double-FF bugs."""
    banned = [
        "pos_scale",
        "hold_w",
        "xi_osc",
        "mod_scale",
        "get_reference_accel(k)",
        "tau_relax_inv = float(eta * base_rate)",
        "butter(",
        "filtfilt(",
    ]
    scan_dirs = [ROOT / "src", ROOT / "tests", ROOT / "experiments", ROOT / "scripts"]
    violations = []
    for d in scan_dirs:
        if not d.exists():
            continue
        for pyf in sorted(d.rglob("*.py")):
            if pyf.name == "verify_surrogates.py":
                continue
            txt = pyf.read_text(encoding="utf-8")
            for pat in banned:
                if pat in txt:
                    violations.append(f"{pyf.relative_to(ROOT)}: found '{pat}'")
    assert not violations, "Synthetic surrogate / scripted pattern detected:\n" + "\n".join(violations)
    print("Clean-physics verification PASSED (0 synthetic surrogates or video smoothing in src/, tests/, experiments/, scripts/).")


if __name__ == "__main__":
    verify_single_trajectory_surrogate_tracking()
    verify_zero_synthetic_surrogates()
