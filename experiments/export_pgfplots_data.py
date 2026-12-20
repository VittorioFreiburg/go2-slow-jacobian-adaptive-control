"""
Export decimated, publication-ready CSV tables into paper/figures/data/
for native LaTeX PGFPlots rendering (zero matplotlib imports).
"""

import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "paper" / "figures" / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _write_csv(path: Path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _fft_amp_total_tau(tau12_hist: np.ndarray, p3_start: int = 700, dt: float = 0.01):
    # Matches run_mujoco_comprehensive_benchmark.py L1945-1947 exact formula
    sig_p3 = tau12_hist[p3_start:]
    sig_c = sig_p3 - np.mean(sig_p3, axis=0, keepdims=True)
    freqs = np.fft.rfftfreq(len(sig_c), d=dt)
    amp = np.sqrt(np.sum(np.abs(np.fft.rfft(sig_c, axis=0)) ** 2, axis=1)) / len(sig_c)
    return freqs, amp


def _rolling_mean(arr: np.ndarray, win: int = 10) -> np.ndarray:
    kernel = np.ones(win, dtype=float) / float(win)
    return np.convolve(arr, kernel, mode="same")


def main():
    d = np.load(ROOT / "experiments" / "results_mujoco_cache.npz", allow_pickle=True)
    fa = json.loads((ROOT / "experiments" / "focused_ablations.json").read_text(encoding="utf-8"))

    t_full = d["p2_slow_jacobian_mode1_time"]
    n_full = len(t_full)

    # Fig 3 time series: 0.10 s rolling mean for slew readability (no clipping!)
    fifo_rm = _rolling_mean(d["p2_fixed_dist_ggn_fifo32_chatter_rate"], win=10)
    m1_rm = _rolling_mean(d["p2_slow_jacobian_mode1_chatter_rate"], win=10)
    ens_rm = _rolling_mean(d["ens_sto_chatter_rate"], win=10)
    idx3 = np.arange(0, n_full, 8)
    _write_csv(
        DATA_DIR / "fig3_bench_ts.csv",
        ["t", "nom_err", "clip_err", "fifo_err", "m1_err", "ens_err", "fifo_rate", "m1_rate", "ens_rate"],
        [
            [
                f"{t_full[i]:.2f}",
                f"{d['p2_fixed_nominal_track_err'][i]:.4f}",
                f"{d['p2_fixed_clipping_track_err'][i]:.4f}",
                f"{d['p2_fixed_dist_ggn_fifo32_track_err'][i]:.4f}",
                f"{d['p2_slow_jacobian_mode1_track_err'][i]:.4f}",
                f"{d['ens_sto_track_err'][i]:.4f}",
                f"{fifo_rm[i]:.1f}",
                f"{m1_rm[i]:.1f}",
                f"{ens_rm[i]:.1f}",
            ]
            for i in idx3
        ],
    )

    # Fig 3 FFT spectrum on 12-DOF total torque (matching original exact formula)
    f_fifo, amp_fifo = _fft_amp_total_tau(d["p2_fixed_dist_ggn_fifo32_tau12_hist"])
    _, amp_m1 = _fft_amp_total_tau(d["p2_slow_jacobian_mode1_tau12_hist"])
    _, amp_ens = _fft_amp_total_tau(d["ens_sto_tau12_hist"])
    _, amp_sgd = _fft_amp_total_tau(d["p2_unclipped_sgd_tau12_hist"])
    idx_f = np.arange(1, len(f_fifo), 3)
    _write_csv(
        DATA_DIR / "fig3_bench_fft.csv",
        ["f", "fifo_amp", "m1_amp", "ens_amp", "sgd_amp"],
        [
            [
                f"{f_fifo[i]:.2f}",
                f"{max(amp_fifo[i], 1e-3):.5f}",
                f"{max(amp_m1[i], 1e-3):.5f}",
                f"{max(amp_ens[i], 1e-3):.5f}",
                f"{max(amp_sgd[i], 1e-3):.5f}",
            ]
            for i in idx_f
        ],
    )

    # Fig 4 spectral tracking & step size (Phase 3, decimated by 6)
    idx4 = np.arange(700, n_full, 6)
    _write_csv(
        DATA_DIR / "fig4_spec.csv",
        ["t", "lam_H", "lam_J", "L_m1", "L_m2", "ens_J", "delta_ggn", "crit_true", "delta_m1"],
        [
            [
                f"{t_full[i]:.2f}",
                f"{max(d['p2_slow_jacobian_mode1_lam_H'][i], 1.0):.3f}",
                f"{max(d['p2_slow_jacobian_mode1_lam_J_true'][i], 1.0):.3f}",
                f"{max(d['p2_slow_jacobian_mode1_L_m1'][i], 1.0):.3f}",
                f"{max(d['p2_slow_jacobian_mode2_L_m2'][i], 1.0):.3f}",
                f"{max(d['ens_sto_lam_J_true'][i], 1.0):.3f}",
                f"{np.clip(d['p2_slow_jacobian_mode1_delta_ggn_equiv'][i], 5e-4, 5e-1):.5f}",
                f"{np.clip(d['p2_slow_jacobian_mode1_crit_delta_true'][i], 5e-4, 5e-1):.5f}",
                f"{np.clip(d['p2_slow_jacobian_mode1_delta'][i], 5e-4, 5e-1):.5f}",
            ]
            for i in idx4
        ],
    )

    # Fig 5 standing hold (t in [11.5, 20.0] s, decimated by 3)
    idx5 = np.arange(1150, 2001, 3)
    _write_csv(
        DATA_DIR / "fig5_hold.csv",
        ["t", "fifo_rank", "m1_rank", "m2_rank", "fifo_sv12", "m1_sv12", "m2_sv12", "nom_err", "clip_err", "fifo_err", "m1_err", "m2_err"],
        [
            [
                f"{t_full[i]:.2f}",
                f"{d['p2_fixed_dist_ggn_fifo32_rank_H'][i]:.0f}",
                f"{d['p2_slow_jacobian_mode1_rank_H'][i]:.0f}",
                f"{d['p2_slow_jacobian_mode2_rank_H'][i]:.0f}",
                f"{max(d['p2_fixed_dist_ggn_fifo32_lam_min_H'][i], 1e-4):.5f}",
                f"{max(d['p2_slow_jacobian_mode1_lam_min_H'][i], 1e-4):.5f}",
                f"{max(d['p2_slow_jacobian_mode2_lam_min_H'][i], 1e-4):.5f}",
                f"{min(d['p2_fixed_nominal_track_err'][i], 1.25):.4f}",
                f"{min(d['p2_fixed_clipping_track_err'][i], 1.25):.4f}",
                f"{min(d['p2_fixed_dist_ggn_fifo32_track_err'][i], 1.25):.4f}",
                f"{min(d['p2_slow_jacobian_mode1_track_err'][i], 1.25):.4f}",
                f"{min(d['p2_slow_jacobian_mode2_track_err'][i], 1.25):.4f}",
            ]
            for i in idx5
        ],
    )

    # Fig 5d pitch phase portrait (full 100 Hz over t in [16.0, 21.0] s for smooth curves)
    idx5p = np.arange(1600, 2101, 1)
    _write_csv(
        DATA_DIR / "fig5_phase.csv",
        ["fifo_p", "fifo_dp", "m1_p", "m1_dp", "m2_p", "m2_dp"],
        [
            [
                f"{d['p2_fixed_dist_ggn_fifo32_q_pitch'][i]:.4f}",
                f"{d['p2_fixed_dist_ggn_fifo32_dq_pitch'][i]:.4f}",
                f"{d['p2_slow_jacobian_mode1_q_pitch'][i]:.4f}",
                f"{d['p2_slow_jacobian_mode1_dq_pitch'][i]:.4f}",
                f"{d['p2_slow_jacobian_mode2_q_pitch'][i]:.4f}",
                f"{d['p2_slow_jacobian_mode2_dq_pitch'][i]:.4f}",
            ]
            for i in idx5p
        ],
    )

    # Fig 6 eta sweep & falls
    eta_sw = fa["eta_sweep"]
    etas = [row["eta"] for row in eta_sw["fixed_dist_ggn_strat32"]]
    rows_eta = []
    rows_falls = []
    for j, e in enumerate(etas):
        g = eta_sw["fixed_dist_ggn_strat32"][j]
        m1 = eta_sw["slow_jacobian_mode1"][j]
        m2 = eta_sw["slow_jacobian_mode2"][j]
        m3 = eta_sw["slow_jacobian_mode3"][j]
        rows_eta.append([
            f"{e:.2f}",
            f"{g['comp_chattering_nm']:.4f}",
            f"{m1['comp_chattering_nm']:.4f}",
            f"{m2['comp_chattering_nm']:.4f}",
            f"{m3['comp_chattering_nm']:.4f}",
        ])
        for rr in (g, m1, m2, m3):
            if rr["fell_at_s"] >= 0.0:
                rows_falls.append([f"{e:.2f}", f"{rr['comp_chattering_nm']:.4f}"])
    _write_csv(DATA_DIR / "fig6_eta.csv", ["eta", "ggn", "m1", "m2", "m3"], rows_eta)
    _write_csv(DATA_DIR / "fig6_falls.csv", ["eta", "chatt"], rows_falls)

    # Fig 6 stress regimes
    sc = fa["strong_coupling"]
    reg_labels = [
        ("+6\\,kg", "high_payload_6kg"),
        ("Soft", "soft_terrain"),
        ("Slip", "slippery_heavy"),
        ("Switch", "rapid_switch_1s"),
    ]
    _write_csv(
        DATA_DIR / "fig6_stress.csv",
        ["regime", "ggn168", "ggn084", "m1", "m2", "m3"],
        [
            [
                lbl,
                f"{sc[rk]['ggn_eta168']['phase3_rmse']:.4f}",
                f"{sc[rk]['ggn_eta084']['phase3_rmse']:.4f}",
                f"{sc[rk]['mode1']['phase3_rmse']:.4f}",
                f"{sc[rk]['mode2']['phase3_rmse']:.4f}",
                f"{sc[rk]['mode3']['phase3_rmse']:.4f}",
            ]
            for lbl, rk in reg_labels
        ],
    )

    # Fig 7 buffer convergence, Mode 2 vs Mode 1, and secant vs kinematic floor
    dc = fa["duality_convergence"]
    _write_csv(
        DATA_DIR / "fig7_buf.csv",
        ["nb", "fifo", "strat"],
        [
            [str(nb), f"{dc['rel_err_fifo'][i]:.4f}", f"{dc['rel_err_strat'][i]:.4f}"]
            for i, nb in enumerate(dc["buffer_sizes"])
        ],
    )
    idx7 = np.arange(0, n_full, 8)
    _write_csv(
        DATA_DIR / "fig7_m2.csv",
        ["t", "m1_err", "m2_err"],
        [
            [
                f"{t_full[i]:.2f}",
                f"{min(d['p2_slow_jacobian_mode1_track_err'][i], 0.75):.4f}",
                f"{min(d['p2_slow_jacobian_mode2_track_err'][i], 0.75):.4f}",
            ]
            for i in idx7
        ],
    )
    idx7s = np.arange(700, n_full, 6)
    _write_csv(
        DATA_DIR / "fig7_m2_sec.csv",
        ["t", "gamma_raw", "dlam_kin"],
        [
            [
                f"{t_full[i]:.2f}",
                f"{d['p2_slow_jacobian_mode2_gamma_raw'][i]:.4f}",
                f"{d['p2_slow_jacobian_mode2_dlam_kin'][i]:.4f}",
            ]
            for i in idx7s
        ],
    )

    # Also copy Mode 2 live-gradient diagnostic & E2 latency & RLS hold windup CSVs for S3!
    m2d_path = ROOT / "results" / "mode2_live_secant_diagnostic.json"
    if m2d_path.exists():
        m2d = json.loads(m2d_path.read_text(encoding="utf-8"))["results"]
        rel = m2d["replay_relinearized"]
        raw = m2d["replay_raw"]
        liv = m2d["live"]
        _write_csv(
            DATA_DIR / "s3_mode2_grad_src.csv",
            ["t", "rel_raw", "rel_kin", "raw_raw", "liv_raw", "liv_kin"],
            [
                [
                    f"{rel['trace_time_s'][i]:.2f}",
                    f"{rel['trace_gamma_raw'][i]:.4f}",
                    f"{rel['trace_dlam_kin'][i]:.4f}",
                    f"{raw['trace_gamma_raw'][i] if i < len(raw['trace_gamma_raw']) else 0.0:.4f}",
                    f"{liv['trace_gamma_raw'][i] if i < len(liv['trace_gamma_raw']) else 0.0:.4f}",
                    f"{liv['trace_dlam_kin'][i] if i < len(liv['trace_dlam_kin']) else 0.0:.4f}",
                ]
                for i in range(len(rel["trace_time_s"]))
                if i % 2 == 0
            ],
        )

    cb_path = ROOT / "results" / "camera_ready_baselines.json"
    if cb_path.exists():
        cb = json.loads(cb_path.read_text(encoding="utf-8"))
        rw = cb["nominal_winners"]["rls_forgetting"]
        _write_csv(
            DATA_DIR / "s3_rls_hold_windup.csv",
            ["t", "rls_p_trace", "track_err"],
            [
                [f"{rw['trace_time_s'][i]:.2f}", f"{rw['trace_rls_p_trace'][i]:.3f}", f"{rw['trace_track_err'][i]:.4f}"]
                for i in range(len(rw["trace_time_s"]))
                if i % 3 == 0
            ],
        )

    lat_path = ROOT / "results" / "latency_profile_camera_ready.json"
    if lat_path.exists():
        lat = json.loads(lat_path.read_text(encoding="utf-8"))["results"]
        # Export empirical histogram midpoints & cumulative fraction for deployment hot path
        rows_lat = []
        m1_d = lat["deployment_hot_path"]["slow_jacobian_mode1"]["phase3_stats"]
        m2_d = lat["deployment_hot_path"]["slow_jacobian_mode2"]["phase3_stats"]
        m3_d = lat["deployment_hot_path"]["slow_jacobian_mode3"]["phase3_stats"]
        ggn_d = lat["deployment_hot_path"]["fixed_dist_ggn"]["phase3_stats"]
        rls_d = lat["deployment_hot_path"]["rls_forgetting"]["phase3_stats"]
        adm_d = lat["deployment_hot_path"]["online_adam"]["phase3_stats"]
        m1_t = lat["full_telemetry"]["slow_jacobian_mode1"]["phase3_stats"]
        for label, s in [
            ("GGN_dep", ggn_d), ("Adam_dep", adm_d), ("RLS_dep", rls_d),
            ("M1_dep", m1_d), ("M2_dep", m2_d), ("M3_dep", m3_d), ("M1_tel", m1_t),
        ]:
            edges = np.asarray(s["hist_edges_ms"])
            mids = 0.5 * (edges[:-1] + edges[1:])
            cdf = np.cumsum(s["hist_counts"]) / float(max(s["n"], 1))
            _write_csv(
                DATA_DIR / f"s3_lat_cdf_{label}.csv",
                ["ms", "cdf"],
                [[f"{mids[j]:.3f}", f"{cdf[j]:.5f}"] for j in range(len(mids))],
            )

    print("Exported PGFPlots CSVs to", DATA_DIR)


if __name__ == "__main__":
    main()
