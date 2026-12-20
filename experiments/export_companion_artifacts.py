"""
Export Zero-Hardcoded LaTeX Tables for Companion Papers S2 & S3.

Reads strictly from:
  - results/camera_ready_protocol_prereg.json
  - results/camera_ready_baselines.json
  - results/dr50_camera_ready_results.json
  - results/latency_profile_camera_ready.json
  - results/mode2_live_secant_diagnostic.json

Zero matplotlib imports.
"""

import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
S2_GEN = ROOT / "supplementary_material" / "papers" / "S2_system_and_reproducibility" / "generated"
S3_GEN = ROOT / "supplementary_material" / "papers" / "S3_empirical_compendium" / "generated"
S2_GEN.mkdir(parents=True, exist_ok=True)
S3_GEN.mkdir(parents=True, exist_ok=True)


def _load(rel: str) -> Dict[str, Any]:
    with open(ROOT / rel, "r", encoding="utf-8") as f:
        return json.load(f)


def _fmt_p(p: float) -> str:
    if p < 0.0001:
        return r"$<10^{-4}$"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.3f}"


def _fmt_ci(ci: List[float], digits: int = 2) -> str:
    return f"[{ci[0]:.{digits}f},\\,{ci[1]:.{digits}f}]"


def _fmt_cell_outcome(row: Dict[str, Any]) -> str:
    if row["survived"]:
        return "Pass"
    t = row["fell_at_s"]
    return f"{t:.1f}*" if row["pre_phase3_fall"] else f"{t:.1f}"


def export_s2_dr50_roster(prereg: Dict[str, Any]) -> None:
    roster = prereg["dr50_roster"]
    assert len(roster) == 50
    lines = [
        r"\begin{table}[h!]",
        r"\centering",
        r"\caption{Complete pre-registered $N=50$ domain-randomization roster (seeds 1--10: canonical suite; seeds 11--50: generated with \texttt{np.random.default\_rng(2027)}, exact 15 compliant / 15 rigid / 10 slippery / 10 yielding proportions, payloads uniform in $[3.0, 4.6]$~kg).}",
        r"\label{tab:s2_dr50_roster}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{0.95}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}rrlrc@{\hspace{12pt}}rrlr@{}}",
        r"\toprule",
        r"\textbf{\#} & \textbf{Seed} & \textbf{Terrain} & \textbf{Payload [kg]} & \textbf{Set} & \textbf{\#} & \textbf{Seed} & \textbf{Terrain} & \textbf{Payload [kg]} \\",
        r"\midrule",
    ]
    for i in range(25):
        a = roster[i]
        b = roster[i + 25]
        set_a = "Can." if a["cohort"] == "canonical_10" else "Ext."
        lines.append(
            f"{a['idx']} & \\texttt{{{a['seed']}}} & {a['terrain']} & {a['payload']:.2f} & {set_a} & "
            f"{b['idx']} & \\texttt{{{b['seed']}}} & {b['terrain']} & {b['payload']:.2f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (S2_GEN / "table_dr50_roster.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_s3_e3_sweeps(baselines: Dict[str, Any]) -> None:
    adam_sw = baselines["nominal_sweeps"]["online_adam"]
    rls_sw = baselines["nominal_sweeps"]["rls_forgetting"]
    sc = baselines["strong_coupling"]
    aw = baselines["frozen_hyperparams"]["online_adam"]["adam_lr"]
    rw = baselines["frozen_hyperparams"]["rls_forgetting"]

    lines = [
        r"\begin{table}[h!]",
        r"\centering",
        r"\caption{Nominal 26.0~s tuning sweep for Online Adam (seed 42, compliant, $+3.8$~kg; frozen winner marked \textbf{*}). Non-monotonic failure at $\mathrm{lr}=0.05$ illustrates sensitivity without closed-loop curvature scaling.}",
        r"\label{tab:s3_adam_sweep}",
        r"\scriptsize",
        r"\begin{tabular}{@{}rrrrrr@{}}",
        r"\toprule",
        r"\textbf{$\mathrm{lr}$} & \textbf{P3 RMSE [rad]} & \textbf{P3a RMSE} & \textbf{Slew [Nm/s]} & \textbf{Chatt.\ [Nm]} & \textbf{Fell [s]} \\",
        r"\midrule",
    ]
    for r in adam_sw:
        star = r"\textbf{*}" if abs(r["adam_lr"] - aw) < 1e-9 else ""
        fell = "No" if r["fell_at_s"] < 0 else f"{r['fell_at_s']:.2f}"
        lines.append(
            f"{r['adam_lr']:g}{star} & {r['phase3_rmse']:.3f} & {r['phase3a_rmse']:.3f} & "
            f"{r['mean_12dof_chattering_nm_s']:.1f} & {r['comp_chattering_nm']:.3f} & {fell} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])

    lines.extend([
        r"\begin{table}[h!]",
        r"\centering",
        r"\caption{Nominal 26.0~s tuning sweep for Forgetting-Factor RLS ($\gamma_{\mathrm{rls}} \times \alpha_{\mathrm{rls}} \times P_0$; frozen winner marked \textbf{*}). Columns $P_{\mathrm{hold,0}} \to P_{\mathrm{hold,1}}$ report $\mathrm{tr}(P_k)$ at the start ($12.5$~s) and end ($16.0$~s) of the standing hold, documenting exponential covariance windup.}",
        r"\label{tab:s3_rls_sweep}",
        r"\scriptsize",
        r"\begin{tabular}{@{}rrrrrrrr@{}}",
        r"\toprule",
        r"$\gamma_{\mathrm{rls}}$ & $\alpha_{\mathrm{rls}}$ & $P_0$ & \textbf{P3 RMSE} & \textbf{Slew [Nm/s]} & \textbf{Chatt.\ [Nm]} & $\mathrm{tr}(P_k)$ Hold & \textbf{Fell [s]} \\",
        r"\midrule",
    ])
    for r in rls_sw:
        is_w = (
            abs(r["rls_gamma"] - rw["rls_gamma"]) < 1e-9
            and abs(r["rls_alpha"] - rw["rls_alpha"]) < 1e-9
            and abs(r["rls_init_p"] - rw["rls_init_p"]) < 1e-9
        )
        star = r"\textbf{*}" if is_w else ""
        fell = "No" if r["fell_at_s"] < 0 else f"{r['fell_at_s']:.2f}"
        lines.append(
            f"{r['rls_gamma']:.3f}{star} & {r['rls_alpha']:.1f} & {r['rls_init_p']:.1f} & "
            f"{r['phase3_rmse']:.3f} & {r['mean_12dof_chattering_nm_s']:.1f} & {r['comp_chattering_nm']:.3f} & "
            f"${r['rls_p_trace_hold_start']:.1f}\\to{r['rls_p_trace_hold_end']:.1f}$ & {fell} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])

    lines.extend([
        r"\begin{table}[h!]",
        r"\centering",
        r"\caption{Strong-coupling stress regimes for frozen Online Adam ($\mathrm{lr}=" + f"{aw:g}" + r"$) and Forgetting-Factor RLS ($\gamma=" + f"{rw['rls_gamma']:g},\\alpha={rw['rls_alpha']:g},P_0={rw['rls_init_p']:g}" + r"$); single deterministic run per regime.}",
        r"\label{tab:s3_e3_stress}",
        r"\scriptsize",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"& \multicolumn{3}{c}{\textbf{Online Adam ($\mathcal{B}_k$)}} & \multicolumn{3}{c}{\textbf{Forgetting-Factor RLS}} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"\textbf{Stress Regime} & \textbf{RMSE} & \textbf{Chatt.} & \textbf{Fell} & \textbf{RMSE} & \textbf{Chatt.} & \textbf{Fell} \\",
        r"\midrule",
    ])
    for lbl, rk in [
        (r"+6.0~kg Payload", "high_payload_6kg"),
        (r"Soft Terrain ($\mu=0.40$)", "soft_terrain"),
        (r"Slippery +4.5~kg ($\mu=0.22$)", "slippery_heavy"),
        (r"1~s Load Switching", "rapid_switch_1s"),
    ]:
        ra = sc[rk]["online_adam"]
        rr = sc[rk]["rls_forgetting"]
        fa = "No" if ra["fell_at_s"] < 0 else f"{ra['fell_at_s']:.2f}s"
        fr = "No" if rr["fell_at_s"] < 0 else f"{rr['fell_at_s']:.2f}s"
        lines.append(
            f"{lbl} & {ra['phase3_rmse']:.3f} & {ra['comp_chattering_nm']:.3f} & {fa} & "
            f"{rr['phase3_rmse']:.3f} & {rr['comp_chattering_nm']:.3f} & {fr} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (S3_GEN / "table_e3_sweeps.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_s3_dr50_tables(dr50: Dict[str, Any]) -> None:
    ds = dr50["summaries"]
    pt = dr50["pairwise_tests"]
    labels = [
        ("fixed_nominal", "Fixed Nominal"),
        ("unclipped_sgd", "Unclipped SGD"),
        ("fixed_clipping", "Fixed Clipping"),
        ("fixed_ggn_nb1", r"GGN ($N_B=1$)"),
        ("fixed_ggn_fifo32", "GGN (FIFO-32)"),
        ("fixed_ggn_strat32", r"GGN ($\mathcal{B}_k,1.68$)"),
        ("fixed_ggn_strat32_eta084", r"Cons.\ GGN ($0.84$)"),
        ("online_adam", "Online Adam"),
        ("rls_forgetting", "Forgetting RLS"),
        ("slow_jacobian_mode1", r"Mode 1 ($\mathcal{B}_k$)"),
        ("slow_jacobian_mode2", r"Mode 2 ($\mathcal{B}_k$)"),
        ("slow_jacobian_mode3", r"Mode 3 ($\mathcal{B}_k$)"),
        ("mode1_fifo32", "Mode 1 + FIFO-32"),
        ("mode2_zero_secant", "Mode 2 Zero Sec."),
        ("mode2_kinematic_only", "Mode 2 Kin.-Only"),
        ("mode3_fifo32", "Mode 3 + FIFO-32"),
        ("mode3_k100", r"Mode 3 ($\kappa=1.0$)"),
    ]

    # Summary + per-terrain table
    lines = [
        r"\begin{table}[h!]",
        r"\centering",
        r"\caption{Pre-registered $N=50$ DR summary (all 17 controllers; 15 compliant, 15 rigid, 10 slippery, 10 yielding; 95\% exact Clopper--Pearson CI on survival; 10,000-resample percentile bootstrap 95\% CI on pre-fall RMSE).}",
        r"\label{tab:s3_dr50_summary}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{0.95}",
        r"\resizebox{\textwidth}{!}{%",
        r"\setlength{\tabcolsep}{3pt}%",
        r"\begin{tabular}{@{}llccccrrrr@{}}",
        r"\toprule",
        r"\textbf{Controller} & \textbf{Surv.\ [95\% CI]} & \textbf{Comp} & \textbf{Rigid} & \textbf{Slip} & \textbf{Yield} & \textbf{PF RMSE [95\% CI]} & \textbf{Med [IQR]} & \textbf{PF Chatt.} & \textbf{$t_{\mathrm{P3}}$ [s]} \\",
        r"\midrule",
    ]
    for k, lbl in labels:
        s = ds[k]
        bt = s["by_terrain"]
        pfr = s["prefall_rmse"]
        lines.append(
            f"{lbl} & {s['surv_count']}/50 {_fmt_ci(s['cp_ci95_all50'],2)} & "
            f"{bt['compliant']['surv_count']}/15 & {bt['rigid']['surv_count']}/15 & "
            f"{bt['slippery']['surv_count']}/10 & {bt['yielding']['surv_count']}/10 & "
            f"{pfr['mean']:.3f} {_fmt_ci(pfr['boot_ci95'],3)} & "
            f"{pfr['median']:.3f} [{pfr['q25']:.2f},{pfr['q75']:.2f}] & "
            f"{s['prefall_chatt']['mean']:.3f} & {s['phase3_survival_time_s']['mean']:.2f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    (S3_GEN / "table_e1_dr50_summary.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Pairwise p-value matrices (key 10 controllers)
    mkeys = [
        ("fixed_clipping", "Clip"),
        ("fixed_ggn_fifo32", "FIFO"),
        ("fixed_ggn_strat32", "GGN"),
        ("fixed_ggn_strat32_eta084", "CGN"),
        ("online_adam", "Adam"),
        ("rls_forgetting", "RLS"),
        ("slow_jacobian_mode1", "M1"),
        ("slow_jacobian_mode2", "M2"),
        ("slow_jacobian_mode3", "M3"),
        ("mode1_fifo32", "M1F"),
    ]

    def _pmat(title: str, label: str, mat: Dict[str, Any], field: str = "p_value") -> List[str]:
        out = [
            r"\begin{table}[h!]",
            r"\centering",
            rf"\caption{{{title}}}",
            rf"\label{{{label}}}",
            r"\scriptsize",
            r"\resizebox{\textwidth}{!}{%",
            r"\setlength{\tabcolsep}{3.2pt}%",
            r"\begin{tabular}{@{}l" + "r" * len(mkeys) + r"@{}}",
            r"\toprule",
            r"& " + " & ".join(rf"\textbf{{{short}}}" for _, short in mkeys) + r" \\",
            r"\midrule",
        ]
        for ka, sa in mkeys:
            cells = []
            for kb, _ in mkeys:
                cells.append("--" if ka == kb else _fmt_p(mat[ka][kb][field]))
            out.append(f"\\textbf{{{sa}}} & " + " & ".join(cells) + r" \\")
        out.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""])
        return out

    plines: List[str] = []
    plines.extend(_pmat("Exact two-sided McNemar $p$-value matrix on shared $N=50$ DR survival outcomes.", "tab:s3_mcnemar", pt["mcnemar_exact"]))
    plines.extend(_pmat("Two-sided Wilcoxon signed-rank $p$-value matrix on paired pre-fall Phase-3 RMSE ($N=46$ Phase-3-reachable pairs).", "tab:s3_wilcoxon_rmse", pt["wilcoxon_prefall_rmse"]))
    plines.extend(_pmat("Two-sided Wilcoxon signed-rank $p$-value matrix on paired pre-fall compensator chattering ($N=46$).", "tab:s3_wilcoxon_chatt", pt["wilcoxon_prefall_chatt"]))
    plines.extend(_pmat("Two-sided Wilcoxon signed-rank $p$-value matrix on paired Phase-3 survival time $t_{\\mathrm{P3}}$ ($N=50$).", "tab:s3_wilcoxon_tp3", pt["wilcoxon_p3_time"]))
    (S3_GEN / "table_e1_pvalues.tex").write_text("\n".join(plines) + "\n", encoding="utf-8")

    # Complete 50-seed per-trial outcome matrix
    mcols = [
        ("fixed_clipping", "Clip"),
        ("fixed_ggn_fifo32", "FIFO"),
        ("fixed_ggn_strat32", "GGN"),
        ("fixed_ggn_strat32_eta084", "CGN"),
        ("online_adam", "Adam"),
        ("rls_forgetting", "RLS"),
        ("slow_jacobian_mode1", "M1"),
        ("slow_jacobian_mode2", "M2"),
        ("slow_jacobian_mode3", "M3"),
        ("mode2_zero_secant", "M2Z"),
    ]
    ptrial = dr50["per_trial"]
    mlines = [
        r"\begin{table}[h!]",
        r"\centering",
        r"\caption{Complete 50-seed DR per-trial outcomes (\texttt{Pass} = survived 26.0~s; numeric = fall time [s]; asterisk \texttt{*} = fall during frozen Phase~2 before adaptation starts).}",
        r"\label{tab:s3_50seed_matrix}",
        r"\tiny",
        r"\renewcommand{\arraystretch}{0.88}",
        r"\resizebox{\textwidth}{!}{%",
        r"\setlength{\tabcolsep}{2.8pt}%",
        r"\begin{tabular}{@{}rll" + "c" * len(mcols) + r"@{}}",
        r"\toprule",
        r"\textbf{Seed} & \textbf{Terr.} & \textbf{kg} & " + " & ".join(rf"\textbf{{{s}}}" for _, s in mcols) + r" \\",
        r"\midrule",
    ]
    for i in range(50):
        ref = ptrial["slow_jacobian_mode1"][i]
        vals = [_fmt_cell_outcome(ptrial[ck][i]) for ck, _ in mcols]
        mlines.append(
            f"\\texttt{{{ref['seed']}}} & {ref['terrain'][:5]} & {ref['payload']:.2f} & " + " & ".join(vals) + r" \\"
        )
    mlines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    (S3_GEN / "table_e1_50seed_matrix.tex").write_text("\n".join(mlines) + "\n", encoding="utf-8")


def export_s3_latency(latency: Dict[str, Any]) -> None:
    si = latency["system_info"]
    dep = latency["results"]["deployment_hot_path"]
    tel = latency["results"]["full_telemetry"]
    modes = [
        ("fixed_dist_ggn", r"Fixed-Dist.\ GGN ($\mathcal{B}_k$)"),
        ("online_adam", "Online Adam"),
        ("rls_forgetting", "Forgetting-Factor RLS"),
        ("slow_jacobian_mode1", "Mode 1 (Chain-Rule)"),
        ("slow_jacobian_mode2", "Mode 2 (Secant+Kin.)"),
        ("slow_jacobian_mode3", "Mode 3 (Frob.\ Surr.)"),
    ]
    lines = [
        r"\begin{table}[h!]",
        r"\centering",
        rf"\caption{{Single-threaded Phase-3 ($n=1900$ steps) execution-time profile (\texttt{{predict\_compensator}} + \texttt{{step\_adaptation}}, excluding MuJoCo step) on {si['cpu_model'].replace('13th Gen Intel(R) Core(TM) ', 'Intel Core ')}, Python {si['python_version']}, NumPy {si['numpy_version']}, OpenBLAS64 (1 thread).}}",
        r"\label{tab:s3_latency}",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{%",
        r"\setlength{\tabcolsep}{3.5pt}%",
        r"\begin{tabular}{@{}lrrrrrr@{\hspace{8pt}}rrrrr@{}}",
        r"\toprule",
        r"& \multicolumn{6}{c}{\textbf{Deployment Hot Path (\texttt{compute\_diagnostics=False})}} & \multicolumn{5}{c}{\textbf{Full Telemetry (\texttt{True})}} \\",
        r"\cmidrule(lr){2-7}\cmidrule(lr){8-12}",
        r"\textbf{Controller} & \textbf{Med} & \textbf{Mean} & \textbf{P95} & \textbf{P99} & \textbf{Max} & \textbf{$>10$\,ms} & \textbf{Med} & \textbf{P95} & \textbf{P99} & \textbf{Max} & \textbf{$>10$\,ms} \\",
        r"\midrule",
    ]
    for k, lbl in modes:
        sd = dep[k]["phase3_stats"]
        st = tel[k]["phase3_stats"]
        lines.append(
            f"{lbl} & {sd['median_ms']:.3f} & {sd['mean_ms']:.3f} & {sd['p95_ms']:.3f} & {sd['p99_ms']:.3f} & {sd['max_ms']:.3f} & "
            f"{sd['miss_gt_10ms_count']}/{sd['n']} & "
            f"{st['median_ms']:.3f} & {st['p95_ms']:.3f} & {st['p99_ms']:.3f} & {st['max_ms']:.3f} & {st['miss_gt_10ms_count']}/{st['n']} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    (S3_GEN / "table_e2_latency.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_s3_mode2_diag(m2d: Dict[str, Any]) -> None:
    res = m2d["results"]
    lines = [
        r"\begin{table}[h!]",
        r"\centering",
        r"\caption{Mode~2 gradient-source secant diagnostic on nominal MuJoCo (seed~42, compliant, $+3.8$~kg, Phase~3 = 1,900 steps). Even under raw replay and live gradients, raw Barzilai--Borwein secants remain positive on $<3\%$ of steps and never exceed the $0.65\,\Delta\lambda_k^{\mathrm{kin}}$ clamp.}",
        r"\label{tab:s3_mode2_diag}",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Gradient Source} & \textbf{Pos.\ [\%]} & \textbf{Mean $\hat{\gamma}_k^{\mathrm{fb}}$} & \textbf{Med $\hat{\gamma}_k^{\mathrm{fb}}$} & \textbf{Mean $\Delta\lambda_k^{\mathrm{kin}}$} & \textbf{$>$Clamp [\%]} & \textbf{RMSE} & \textbf{Chatt.} & \textbf{Fell} \\",
        r"\midrule",
    ]
    for k, lbl in [
        ("replay_relinearized", r"\texttt{replay\_relinearized}"),
        ("replay_raw", r"\texttt{replay\_raw}"),
        ("live", r"\texttt{live}"),
    ]:
        r = res[k]
        fell = "No" if r["fell_at_s"] < 0 else f"{r['fell_at_s']:.2f}s"
        lines.append(
            f"{lbl} & {r['gamma_raw_pos_pct']:.1f} & {r['gamma_raw_mean']:.3f} & {r['gamma_raw_median']:.3f} & "
            f"{r['dlam_kin_mean']:.3f} & {r['pct_raw_exceeds_clamp']:.1f} & {r['phase3_rmse']:.3f} & "
            f"{r['comp_chattering_nm']:.3f} & {fell} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    (S3_GEN / "table_mode2_live_secant.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    export_s2_dr50_roster(_load("results/camera_ready_protocol_prereg.json"))
    export_s3_e3_sweeps(_load("results/camera_ready_baselines.json"))
    export_s3_dr50_tables(_load("results/dr50_camera_ready_results.json"))
    export_s3_latency(_load("results/latency_profile_camera_ready.json"))
    export_s3_mode2_diag(_load("results/mode2_live_secant_diagnostic.json"))
    print("Exported companion tables to", S2_GEN, "and", S3_GEN)


if __name__ == "__main__":
    main()
