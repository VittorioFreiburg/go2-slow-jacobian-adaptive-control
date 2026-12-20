"""
Consolidated MuJoCo vs. Domain-Randomized ROS 2 Loopback Table Generator
========================================================================

Reads genuine closed-loop MuJoCo metrics directly from:
  - ``experiments/results_mujoco.json``
  - ``experiments/robustness_multi_trial_results.json``

Generates Markdown and LaTeX tables matching Table 3 of the manuscript
and keeps ``paper/generated/table_consolidated.tex`` in sync. No hardcoded
fallback numbers are embedded anywhere in this generator.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.export_paper_artifacts import generate_consolidated_table_tex


def load_data() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    mujoco_path = ROOT / "experiments" / "results_mujoco.json"
    hw_path = ROOT / "experiments" / "robustness_multi_trial_results.json"

    with open(mujoco_path, "r", encoding="utf-8") as f:
        mujoco = json.load(f).get("summary", {})
    with open(hw_path, "r", encoding="utf-8") as f:
        hw = json.load(f)
    return mujoco, hw


def _pick(mapping: Dict[str, Any], keys: Tuple[str, ...]) -> Dict[str, Any]:
    for key in keys:
        if key in mapping:
            return mapping[key]
    return {}


def _first_val(row: Dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in row:
            return row[key]
    return None


def _fmt_mj_rate(row: Dict[str, Any]) -> str:
    val = _first_val(row, "mean_12dof_chattering_nm_s", "mean_12dof_chatter_nm_s")
    return f"{val:.1f}" if val is not None else "N/A"


def _fmt_mj_chatt(row: Dict[str, Any]) -> str:
    val = _first_val(row, "comp_chattering_nm", "comp_nyquist_chatter_nm")
    return f"{val:.3f}" if val is not None else "N/A"


def _fmt_hw_rmse(row: Dict[str, Any]) -> str:
    if not row or "rmse_mean" not in row:
        return "N/A"
    s = f"{row['rmse_mean']:.3f} ± {row['rmse_std']:.3f}"
    fails = int(row.get("fail_count", 0))
    n_tr = int(row.get("n_trials", 10))
    if fails > 0:
        s += f" ({fails}/{n_tr} fail)"
    return s


def _fmt_hw_rate(row: Dict[str, Any]) -> str:
    mean_v = _first_val(row, "torque_rate_mean", "chatter_mean")
    std_v = _first_val(row, "torque_rate_std", "chatter_std")
    if mean_v is None or std_v is None:
        return "N/A"
    return f"{mean_v:.1f} ± {std_v:.1f}"


def _fmt_hw_chatt(row: Dict[str, Any]) -> str:
    mean_v = _first_val(row, "comp_chattering_mean", "comp_nyquist_mean")
    std_v = _first_val(row, "comp_chattering_std", "comp_nyquist_std")
    if mean_v is None or std_v is None:
        return "N/A"
    return f"{mean_v:.3f} ± {std_v:.3f}"


def _fmt_rk_fell(row: Dict[str, Any]) -> str:
    if not row or "min_rank_in_stand_hold" not in row:
        return "N/A"
    rk = int(round(float(row["min_rank_in_stand_hold"])))
    fell = row.get("fell_at_s", -1.0)
    fell_str = f"{fell:.2f}s" if (fell is not None and fell >= 0.0) else "No"
    return f"{rk}/{fell_str}"


METHOD_ROWS = [
    ("Offline Ideal STO (J_*)", ("ensemble_sto_ref_256",), ("offline_sto_emulation",)),
    ("Offline Fixed-Dist. GGN (H_*)", ("ensemble_fixed_dist_ggn_256",), ("offline_ggn_emulation",)),
    ("Fixed Nominal (No Adapt.)", ("single_fixed_nominal",), ("fixed_nominal",)),
    ("Unclipped SGD (N_B=1, delta_0=0.22)", ("single_unclipped_sgd",), ("unclipped_sgd",)),
    ("Fixed Clipping (ICINCO '26)", ("single_fixed_clipping",), ("fixed_clipping",)),
    ("Fixed-Dist. GGN (N_B=1)", ("single_fixed_dist_ggn_nb1",), ("fixed_ggn_nb1",)),
    ("Fixed-Dist. GGN (FIFO-32)", ("single_fixed_dist_ggn_fifo32",), ("fixed_ggn_fifo32",)),
    ("Fixed-Dist. GGN (B_k, eta=1.68)", ("single_fixed_dist_ggn_strat32",), ("fixed_ggn_strat32",)),
    ("Conservative GGN (B_k, eta=0.84)", ("single_fixed_dist_ggn_strat32_eta084",), ("fixed_ggn_strat32_eta084",)),
    ("**Mode 1 (Chain-Rule, B_k)**", ("single_mode1_chain",), ("slow_jacobian_mode1",)),
    ("**Mode 2 (Secant, B_k)**", ("single_mode2_secant",), ("slow_jacobian_mode2",)),
    ("**Mode 3 (Frobenius, B_k)**", ("single_mode3_norm_bound",), ("slow_jacobian_mode3",)),
]


def generate_consolidated_markdown(mujoco: Dict[str, Any], hw: Dict[str, Any]) -> str:
    md = [
        "### Consolidated Table: Nominal MuJoCo 18-DOF vs. DR ROS 2 Loopback (N=10)\n",
        "| Adaptation Controller | Nominal RMSE | Nominal Rate | Nominal Chatt. | Rk/Fell | DR RMSE (Fails) | DR Rate | DR Chatt. |",
        "|:---|---:|---:|---:|:---:|---:|---:|---:|",
    ]
    for idx, (label, mj_keys, hw_keys) in enumerate(METHOD_ROWS):
        if idx == 2:
            md.append("| **Online Single-Trajectory Adaptation (100 Hz Simulation Loop)** | | | | | | | |")
        m_row, h_row = _pick(mujoco, mj_keys), _pick(hw, hw_keys)
        rmse_s = f"{m_row['phase3_rmse']:.3f}" if m_row and m_row.get("phase3_rmse") is not None else "N/A"
        md.append(
            f"| {label} | {rmse_s} | {_fmt_mj_rate(m_row)} | {_fmt_mj_chatt(m_row)} | {_fmt_rk_fell(m_row)} | "
            f"{_fmt_hw_rmse(h_row)} | {_fmt_hw_rate(h_row)} | {_fmt_hw_chatt(h_row)} |"
        )
    return "\n".join(md)


def main() -> None:
    mujoco, hw = load_data()
    exp_dir = ROOT / "experiments"

    md_text = generate_consolidated_markdown(mujoco, hw)
    (exp_dir / "consolidated_hardware_vs_sim_table.md").write_text(md_text, encoding="utf-8")

    tex_springer = generate_consolidated_table_tex(mujoco, hw)
    (exp_dir / "table_consolidated_springer.tex").write_text(tex_springer, encoding="utf-8")

    gen_dir = ROOT / "paper" / "generated"
    gen_dir.mkdir(parents=True, exist_ok=True)
    (gen_dir / "table_consolidated.tex").write_text(tex_springer, encoding="utf-8")

    print("\n" + md_text)
    print(f"\nSaved Springer Table to: {exp_dir / 'table_consolidated_springer.tex'}")


if __name__ == "__main__":
    main()
