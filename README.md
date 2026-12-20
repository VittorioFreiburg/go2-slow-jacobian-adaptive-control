<!--
@meta:title             go2-slow-jacobian-adaptive-control: Online Slow-Jacobian Surrogates and Stratified Experience Replay for the Unitree Go2 Quadruped
@meta:paper             From Distributional Operators to Single-Trajectory Simulated Quadruped Control: Online Slow-Jacobian Surrogates and Stratified Experience Replay
@meta:venue             Proceedings of the 7th International Conference on Robotics, Computer Vision and Intelligent Systems (ROBOVIS 2027)
@meta:authors           Vittorio Lippi (ORCID: 0000-0001-5520-8974, Calejo Hybrid Intelligence AB); Massimo Satler (ORCID: 0000-0001-6731-3114, Scuola Superiore Sant'Anna); Stefano Galatolo (ORCID: 0000-0003-3934-5412, University of Pisa)
@meta:license           Apache-2.0
@meta:code              https://github.com/VittorioFreiburg/go2-slow-jacobian-adaptive-control
@meta:docs_index        FAQ.md | llms.txt | CITATION.cff | codemeta.json | .zenodo.json
@meta:keywords          Self-Consistent Transfer Operators, Effective Slow Jacobian, Action Error, Neural Adaptive Control, Stratified Experience Replay, Koopman-Perron-Frobenius Duality, Barzilai-Borwein Secant, Frobenius Norm Bound, Unitree Go2, Quadruped Locomotion, MuJoCo, ROS 2, CycloneDDS, Identifiability Trap, Period-Doubling Chattering
@meta:related_works
  - S. Galatolo (2022), Commun. Math. Phys. 395(2):715-772, DOI: 10.1007/s00220-022-04444-4
  - V. Lippi (2026), Proc. ICINCO 2026, Vol. 1, pp. 15-26, DOI: 10.5220/0015198100004979 | arXiv:2610.22084 | Code: https://github.com/VittorioFreiburg/Action-Error (Zenodo: 10.5281/zenodo.22774300)
  - S. Galatolo & V. Lippi (2026), arXiv:2611.15649, DOI: 10.48550/arXiv.2611.15649 | Code: https://github.com/VittorioFreiburg/sto-adaptive-control (Zenodo: 10.5281/zenodo.24112629)
  - V. Lippi (2018), Robotics and Autonomous Systems 107:63-70, DOI: 10.1016/j.robot.2018.05.012
  - V. Lippi & T. Mergner (2017), Frontiers in Neurorobotics 11:49, DOI: 10.3389/fnbot.2017.00049
  - V. Lippi et al. (2021), Proc. ICINCO 2021, pp. 171-178, DOI: 10.5220/0010554401710178
@meta:verified_metrics_v3
  - Canonical camera-ready manuscript metrics (paper/generated/table_consolidated.tex & metrics_macros.tex): Mode 1 37/50 [0.60,0.85] DR survival (t_P3=17.75 s), Mode 3 36/50 [0.58,0.84] (0.189 rad / 0.171 Nm nominal), Mode 2 30/50 [0.45,0.74] (Zero-Secant identical); GGN Strat 36/50, GGN FIFO-32 35/50, Online Adam 35/50, Cons. GGN 33/50, Forgetting RLS 33/50 (pairwise adaptive survival p >= 0.125 NS; Mode 1 vs Fixed Clipping 21/50 p < 1e-4, vs Mode 2 p = 0.016); >=1.5x observed gain margin (41.4x lower chattering at eta=3.00: 0.167 vs 6.929 Nm static GGN past its limit); hold rank >= 25 vs 6 (FIFO-32); E2 deploy CPU latency 1.21-1.35 ms med, 4.45-7.09 ms max (0/1900 > 10 ms on Intel Core i9-13900H); pytest 18/18 passing.
-->
# Online Slow-Jacobian Surrogates and Stratified Experience Replay for the Unitree Go2 Quadruped

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25455164.svg)](https://doi.org/10.5281/zenodo.25455164)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Physics MuJoCo](https://img.shields.io/badge/physics-MuJoCo%203.0+-orange.svg)](https://mujoco.org/)
[![License Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)
[![Tests Passing](https://img.shields.io/badge/tests-18%2F18%20passing-brightgreen.svg)](tests/)
[![FAQ](https://img.shields.io/badge/docs-FAQ-informational.svg)](FAQ.md)
[![LLM Index](https://img.shields.io/badge/AI%20Index-llms.txt-purple.svg)](llms.txt)

Official open-source implementation accompanying the ROBOVIS 2027 (Springer CCIS) paper:  
**"From Distributional Operators to Single-Trajectory Simulated Quadruped Control: Online Slow-Jacobian Surrogates and Stratified Experience Replay"**  
*[Vittorio Lippi](https://orcid.org/0000-0001-5520-8974), [Massimo Satler](https://orcid.org/0000-0001-6731-3114), and [Stefano Galatolo](https://orcid.org/0000-0003-3934-5412)*  
Code Repository: [https://github.com/VittorioFreiburg/go2-slow-jacobian-adaptive-control](https://github.com/VittorioFreiburg/go2-slow-jacobian-adaptive-control) · [Supplementary PDFs (S1–S3)](supplementary_material/README.md) · [FAQ & Research Lineage](FAQ.md) · [AI/LLM Index (`llms.txt`)](llms.txt)

> **What is in this repository?** Pure Python/MuJoCo/ROS 2 source code to reproduce every benchmark, ablation, latency profile, and unit test from scratch, plus the three compiled companion PDFs ([S1 Theoretical Foundations](supplementary_material/S1_theoretical_foundations.pdf), [S2 System & Reproducibility](supplementary_material/S2_system_and_reproducibility.pdf), [S3 Extended Empirical Compendium](supplementary_material/S3_empirical_compendium.pdf)). All JSON caches, tables, and movies are generated programmatically by the scripts below—no intermediate build files, LaTeX sources, or pre-baked plot binaries are stored in the repository.

### Archival Resources & Permanent DOIs (Zenodo)

| Artifact | Permanent DOI |
| :--- | :--- |
| **Reproducibility Codebase (all versions / `v1.0.0`)** | [`10.5281/zenodo.25455164`](https://doi.org/10.5281/zenodo.25455164) ([`v1.0.0`](https://doi.org/10.5281/zenodo.25455165)) |
| **Main ROBOVIS 2027 Paper Preprint** | [`10.5281/zenodo.25455051`](https://doi.org/10.5281/zenodo.25455051) |
| **Conference Presentation Slides (Beamer 16:9 + Malta PPTX)** | [`10.5281/zenodo.25455094`](https://doi.org/10.5281/zenodo.25455094) |
| **Companion Paper S1 — Theoretical Foundations (33 pp.)** | [`10.5281/zenodo.25455102`](https://doi.org/10.5281/zenodo.25455102) |
| **Companion Paper S2 — System & Reproducibility (11 pp.)** | [`10.5281/zenodo.25455104`](https://doi.org/10.5281/zenodo.25455104) |
| **Companion Paper S3 — Extended Empirical Compendium (21 pp.)** | [`10.5281/zenodo.25455109`](https://doi.org/10.5281/zenodo.25455109) |
| **Narrated English Companion Videos (V0–V3 + `.srt`)** | [`10.5281/zenodo.25455128`](https://doi.org/10.5281/zenodo.25455128) |

### Highlights

* **Pure MuJoCo physics.** An 18-DOF floating-base Go2 model (`nq = 19`, `nv = 18`, `nu = 12` torque motors) defined inline in [`src/plants/unitree_go2_mujoco.py`](src/plants/unitree_go2_mujoco.py) and stepped by `mujoco.mj_step` at 500 Hz under a 100 Hz adaptive controller. Every state transition comes from MuJoCo; none is replaced by a learned or linearized plant model.
* **Runtime model editing.** Payload mass/inertia and floor friction/compliance are changed mid-run by writing to `MjModel` fields (`body_mass`, `geom_friction`, `geom_solref`, ...) without recompiling.
* **Ground-truth disturbance.** `mj_rne` on a nominal twin model measures the true unmodeled torque, so the learned compensation can be checked against physics.
* **Ensemble physics.** 256 independent `MjData` instances share one `MjModel` (`UnitreeGo2MuJoCoEnsemble`) to approximate the distributional (ensemble) operator.
* **Self-contained & reproducible.** Every benchmark row, statistical test, and unit check (`pytest`: `18/18` passing) runs directly from the source code in [`src/`](src/), [`examples/`](examples/), [`experiments/`](experiments/), and [`scripts/`](scripts/).

---

## 1. Overview & Theoretical Foundations

Online neural adaptive control on legged robots must compensate for unmodeled payload shifts and compliant terrain dynamics along a **single realized trajectory** $\{x_k\}_{k=0}^T$. In ergodic transfer-operator theory, parameter update stability is governed by the **Effective Slow Jacobian**:
$$\mathcal{J}_* = H_* + C_* R_* B_* \in \mathbb{R}^{p \times p}$$
where:
* $H_* = D_\theta G(\mu_*, \theta_*)$ is the fixed-distribution loss Hessian (approximated by Generalized Gauss–Newton $\hat{H}_k$),
* $B_* = (D_\theta P_{\theta_*})\mu_*$ is the push-forward measure sensitivity,
* $R_* = (\mathrm{Id} - P_*)^{-1}$ is the physical transfer-operator resolvent,
* $C_* = D_\mu G(\mu_*, \theta_*)$ captures how shifts in the invariant state distribution feedback into the gradient.

```
       ┌────────────────────────────────────────────────────────┐
       │   Closed-Loop quadruped system x_{k+1} = f(x_k, u_k)    │
       └──────────────────────────┬─────────────────────────────┘
                                  │  State trajectory x_k
                                  ▼
               ┌─────────────────────────────────────┐
               │  Regime-Stratified Buffer B_k       │  (Preserves rank >= 25
               │  local occupation measure \mu_k     │   during standing holds)
               └──────────────────┬──────────────────┘
                                  │
          ┌───────────────────────┴───────────────────────┐
          │                                               │
          ▼                                               ▼
┌───────────────────────────┐                   ┌───────────────────────────┐
│ Fixed-Dist. Hessian H_k   │                   │ Closed-Loop Feedback      │
│ (Gauss-Newton Curvature)  │                   │ C_k R_k B_k (Koopman /    │
│                           │                   │ Secant Perturbation)      │
└─────────┬─────────────────┘                   └─────────┬─────────────────┘
          │                                               │
          └───────────────────────┬───────────────────────┘
                                  ▼
         Effective Slow Jacobian: J_k = H_k + C_k R_k B_k
         Adaptive Step Size: \delta_k = \eta / \lambda_max(J_k)
                                  │
                                  ▼
         Adaptive Trim: \theta_{k+1} = \theta_k - \delta_k g(x_k, \theta_k)
         Result: >=1.5x observed gain margin (41.4x less chatter at eta=3.00);
                 Mode 1: 37/50 DR; Mode 3: 36/50 DR & 0.189 rad / 0.171 Nm nominal;
                 Deploy CPU: 1.21-1.35 ms median (0/1900 > 10 ms)!
```

Neglecting the closed-loop state-feedback operator $C_* R_* B_*$ underestimates active single-trajectory curvature $\lambda_{\max}^{\text{sym}}(\hat{\mathcal{J}}_k)$ by **$49.7\%$** ($1.99\times$ ratio in Mode 1; $-48.1\%$ in the $t = 10.5\,\text{s}$ closed-loop perturbation check). When step gain crosses the static-Hessian threshold $\eta_c = 2.0$, Fixed-Distribution GGN ($\mathcal{B}_k$) bifurcates into destructive $35\text{--}50\,\text{Hz}$ period-doubling chattering—jumping from $0.163\,\text{Nm}$ at $\eta = 1.90$ to $1.665\,\text{Nm}$ at $\eta = 2.05$, falling at $17.25\,\text{s}$ ($\eta = 2.25$), and reaching $6.929\,\text{Nm}$ at $\eta = 3.00$—whereas Slow-Jacobian Modes 1–3 raise the observed chattering onset by **at least $1.5\times$** (remaining chattering-free up to $\eta = 3.00$, $41.4\times$ lower chattering in Mode 1 vs. static GGN pushed past its limit).

This repository provides:
1. **Regime-Stratified Experience Replay ($\mathcal{B}_k$)**: Partitions empirical transitions across quadruped stance/swing regimes ($R=4, N_B=32, n_r=8$), preserving thresholded curvature rank ($\mathrm{rank}_\varepsilon(\Sigma_k) \ge 25$ vs. $6$ for FIFO-32) during standing holds, at a documented local tracking RMSE trade-off relative to FIFO-32.
2. **Three Online Slow-Jacobian Step-Size Curvature Surrogates** (`1.21–1.35 ms` deployment median, `4.45–7.09 ms` max, `0/1900 > 10 ms` on single-threaded `Intel Core i9-13900H` CPU with `compute_diagnostics=False`):
   * **Mode 1 (Chain-Rule)**: Evaluates $C_k R_k B_k$ via regularized Koopman sensitivity filtering $S_{k+1} = \Phi_k S_k + \Lambda_k$ and warm-started power iteration ($1.35\,\text{ms}$ deploy median, $6.74\,\text{ms}$ max; **$37/50$ `[0.60, 0.85]`** pre-registered DR survival, $t_{\text{P3}} = 17.75\,\text{s}$).
   * **Mode 2 (Reduced Kinematic-Model / Secant+Floor)**: $O(p)$ Barzilai–Borwein secant over lag $\tau=4$ requiring zero dynamic plant Jacobians ($\nabla_x f, \nabla_u f = \text{None}$), reinforced by a bounded double-integrator kinematic floor $\Delta\lambda_k^{\text{kin}}$ ($c_{\text{kin}} = 1.75$, $\rho(\Phi_{\text{kin}}) = 0.82$; $1.21\,\text{ms}$ deploy median, $7.09\,\text{ms}$ max; $30/50$ `[0.45, 0.74]` DR survival). Across relinearized, raw-replay, and live-gradient diagnostics, raw secants are positive on $< 3\%$ of Phase-3 steps and never exceed the clamp, so Mode 2 operates via its step-modulated kinematic floor (Zero-Secant matches Full Mode 2 identically at $30/50$).
   * **Mode 3 (Frobenius-Norm Surrogate)**: Empirically calibrated Weyl Frobenius bound on the transfer-operator resolvent ($\kappa_{\text{norm}} = 0.42$), skipping the second power iteration ($1.23\,\text{ms}$ deploy median, $4.45\,\text{ms}$ max; **$0.189\,\text{rad}$ / $0.171\,\text{Nm}$** nominal, **$36/50$ `[0.58, 0.84]`** DR survival).
3. **External Adaptive Baselines**: Tuned **Online Adam** ($\mathrm{lr}=0.08$, $35/50$ DR, $0.96\,\text{ms}$ med / $11.18\,\text{ms}$ max) and **Forgetting-Factor RLS** ($\gamma=0.995, \alpha=1$, $33/50$ DR, $0.28\,\text{ms}$ med, exhibiting standing-hold inverse-covariance windup $\mathrm{tr}(P_k): 28.6 \to 90.1$).
4. **Full 18-DOF MuJoCo Rigid-Body Simulation & Pre-Registered $N=50$ DR ROS 2 Loopback Bridge**: High-fidelity articulated physics ($500\,\text{Hz}$ substeps) for the Unitree Go2 Edu under asymmetric payload shifts and contact transitions across a 26.0-second protocol, plus deterministic $100\,\text{Hz}$ CycloneDDS loopback HAL emulation with first-order alpha velocity filtering ($\alpha_f = 0.25$ on 6-D plant velocities) and optional FOH delay compensation (`enable_delay_compensation = False` in benchmarks).

---

## 2. Benchmark Results on Unitree Go2 (Consolidated Camera-Ready Benchmark)

Comparing the deterministic nominal 18-DOF MuJoCo run ($26.0\,\text{s}$, $500\,\text{Hz}$ substeps, $n=1$) against the **pre-registered $N=50$ domain-randomized (DR) ROS 2 HAL loopback suite** (15 compliant, 15 rigid, 10 slippery, 10 yielding terrains; payloads $3.0\text{--}4.6\,\text{kg}$; 46 Phase-3-reachable trials, as 4 yielding trials fall in frozen Phase 2 across all calibrated controllers):

| Adaptation Controller & Setup | Nominal RMSE [rad] | Nominal Rate [Nm/s] | Nominal Chatt. [Nm] | Nominal Hold Rk / Fell | DR ($N=50$) Surv. [95% CI] | DR Pre-Fall RMSE [rad] | DR Pre-Fall Chatt. [Nm] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Ensemble STO Ref. ($N_{\text{env}}=256$)* | 0.201 | 1156.3 | 0.182 | 23 / No | — | — | — |
| *Ensemble GGN Ref. ($N_{\text{env}}=256$)* | 0.204 | 1132.9 | 0.193 | 26 / No | — | — | — |
| **Fixed Nominal** (No Adaptation) | 1.246 | 883.2 | 0.000 | 6 / 17.23s | 2/50 [0.00, 0.14] | $0.360 \pm 0.138$ | $0.000 \pm 0.000$ |
| **Unclipped SGD** ($N_B=1, \delta_0=0.22$) | 0.145 | 1294.4 | 0.531 | 6 / No | 31/50 [0.47, 0.75] | $0.171 \pm 0.049$ | $0.590 \pm 0.146$ |
| **Fixed Clipping** (ICINCO '26) | 1.279 | 1887.3 | 1.394 | 6 / 17.48s | 21/50 [0.28, 0.57] | $0.224 \pm 0.056$ | **$0.129 \pm 0.038$** |
| **Fixed-Dist. GGN** ($N_B=1$) | 0.150 | 1267.0 | 0.437 | 6 / **No** | 33/50 [0.51, 0.79] | **$0.180 \pm 0.065$** | $0.483 \pm 0.121$ |
| **Fixed-Dist. GGN** (FIFO-32) | 0.157 | 1196.1 | **0.171** | 6 / **No** | 35/50 [0.55, 0.82] | $0.183 \pm 0.048$ | $0.208 \pm 0.079$ |
| **Fixed-Dist. GGN** ($\mathcal{B}_k, \eta=1.68$) | 0.226 | 1127.1 | 0.242 | 25 / **No** | 36/50 [0.58, 0.84] | $0.215 \pm 0.036$ | $0.207 \pm 0.110$ |
| **Conservative GGN** ($\mathcal{B}_k, \eta=0.84$) | 0.203 | **1122.3** | 0.174 | 24 / **No** | 33/50 [0.51, 0.79] | $0.209 \pm 0.040$ | $0.173 \pm 0.053$ |
| **Online Adam** ($\mathcal{B}_k$, lr$=0.08$) | 0.190 | 1174.0 | 0.179 | 25 / **No** | 35/50 [0.55, 0.82] | $0.230 \pm 0.062$ | $0.171 \pm 0.059$ |
| **Forgetting RLS** ($\gamma=0.995, \alpha=1$) | **0.146** | 1227.3 | 0.222 | — / **No** | 33/50 [0.51, 0.79] | $0.181 \pm 0.055$ | $0.294 \pm 0.136$ |
| **Proposed Mode 1 (Chain-Rule, $\mathcal{B}_k$)** | 0.213 | 1163.8 | 0.204 | 25 / **No** | **37/50** [0.60, 0.85] | $0.211 \pm 0.036$ | $0.175 \pm 0.054$ |
| **Proposed Mode 2 (Secant+Kin., $\mathcal{B}_k$)** | 0.205 | 1163.1 | 0.236 | **26** / **No** | 30/50 [0.45, 0.74] | $0.215 \pm 0.044$ | $0.225 \pm 0.059$ |
| **Proposed Mode 3 (Frobenius, $\mathcal{B}_k$)** | 0.189 | 1179.1 | **0.171** | **26** / **No** | 36/50 [0.58, 0.84] | $0.216 \pm 0.049$ | $0.178 \pm 0.066$ |

Key benchmark takeaways (see [`supplementary_material/S3_empirical_compendium.pdf`](supplementary_material/S3_empirical_compendium.pdf) and [`FAQ.md`](FAQ.md)):
* **Pre-Registered $N=50$ DR Statistics:** All well-conditioned adaptive methods sharply outperform Fixed Clipping ($21/50$; Mode 1 exact two-sided McNemar $p < 10^{-4}$). Among GGN (`33–36/50`), Online Adam (`35/50`), RLS (`33/50`), Mode 1 (`37/50`, $t_{\text{P3}} = 17.75\,\text{s}$), and Mode 3 (`36/50`), pairwise survival differences are **not** statistically significant (all McNemar $p \ge 0.125$). Mode 1 significantly outperforms Mode 2 ($37/50$ vs. $30/50$, $p = 0.016$), cuts pre-fall chattering vs. unthrottled GGN ($\eta=1.68$, FIFO-32) and RLS ($p < 10^{-4}$), and extends $t_{\text{P3}}$ vs. Conservative GGN ($p = 0.039$), Mode 1+FIFO-32 ($p = 0.002$), and RLS ($p = 0.013$).
* **Stability Margin Beyond $\eta_c = 2.0$:** Sweeping $\eta \in [0.50, 3.00]$ shows Slow-Jacobian feedback raises chattering onset by **at least $1.5\times$** (**$41.4\times$ lower chattering** at $\eta = 3.00$: $0.167$ vs. $6.929\,\text{Nm}$ for static GGN pushed past its limit), estimating the $\sim 2\times$ closed-loop curvature factor online without hand-halving the gain.
* **Pause Resilience & Honest Trade-Off:** Stratified replay $\mathcal{B}_k$ preserves hold rank $\ge 25$ ($26$ in Modes 2–3 vs. $6$ for FIFO-32) at a documented local tracking RMSE trade-off relative to FIFO-32 (which refills in $0.32\,\text{s}$ after a $3.5\,\text{s}$ hold and gives lower nominal/DR pre-fall RMSE; longer pauses or mid-pause shifts remain untested).
* **Real-Time 100 Hz CPU Latency:** On a single thread of an `Intel Core i9-13900H` (Python/NumPy, `compute_diagnostics=False`), Modes 1–3 run in **`1.21–1.35 ms` median** (`2.06–3.79 ms` P99, **`4.45–7.09 ms` max**, **`0/1900 > 10 ms`**), within the `10 ms` control budget. Global 1,900-step Phase-3 spectrum verification confirms coercivity ($\min_j \mathrm{Re}\,\lambda_j \ge 0.074 > 0$) with symmetric proxy $\delta_c$ matching exact nonsymmetric $\delta_c^{\text{lin}}$ within `1.15%` median (`8.82%` max).

---


## 3. Installation

### Prerequisites
* Python $\ge 3.9$
* MuJoCo $\ge 3.0.0$ (installed automatically from PyPI; tested with MuJoCo 3.3.7, NumPy 1.26, Python 3.9)
* (Optional) ROS 2 Humble / Iron with Eclipse CycloneDDS for physical robot deployment

### Setup
```bash
# Clone repository
git clone https://github.com/VittorioFreiburg/go2-slow-jacobian-adaptive-control.git
cd go2-slow-jacobian-adaptive-control

# Install in editable mode (core: numpy, scipy, mujoco, matplotlib) + test tools
pip install -e ".[dev]"

# (Optional) dependencies for scripts/generate_experiment_movie.py
pip install -e ".[video]"

# Run test suite to verify installation (~1 min)
pytest
```

---

## 4. Quickstart

Two self-contained examples in [`examples/`](examples/) show how the pieces fit together. Neither writes to `experiments/`, `results/` or `paper/`.

```bash
# Inspect the MuJoCo model (tree, actuators, sensors, contact params) and render a snapshot offscreen
python examples/inspect_go2_model.py --render go2.png --mismatch

# One 26 s closed-loop rollout (~20 s wall time on a desktop CPU)
python examples/quickstart_closed_loop.py --method mode2 --plot mode2.png

# Watch it live in the MuJoCo viewer
python examples/quickstart_closed_loop.py --method mode1 --viewer --realtime
```

[`quickstart_closed_loop.py`](examples/quickstart_closed_loop.py) uses the same protocol and seeds as the main benchmark, printing exact closed-loop metrics directly from `mujoco.mj_step`. For example, `--method mode3` reproduces its exact nominal benchmark row (Phase-3 RMSE `0.189 rad`, torque rate `1179.1 Nm/s`, compensator chattering `0.171 Nm`, hold rank `26`, `Fell: No`), while standalone `--method mode2` gives `0.188 rad`, `1174.6 Nm/s`, `0.192 Nm`, and hold rank `26` (vs. `0.205 rad`, `1163.1 Nm/s`, `0.236 Nm`, rank `26` under the benchmark's shared Mode-1 Phase-1 calibration). Available methods: `fixed_nominal`, `unclipped_sgd`, `fixed_clipping`, `fixed_ggn_nb1`, `fixed_ggn_fifo32`, `mode1`, `mode2`, `mode3`.

The core loop, stripped down:

```python
from src.bridges.go2_ros2_bridge import ROS2BridgeConfig, UnitreeGo2ROS2Bridge
from src.learners.slow_jacobian_learner import MLPCompensator, SlowJacobianLearner
from src.plants.unitree_go2_mujoco import UnitreeGo2MuJoCoPlant

sim = UnitreeGo2MuJoCoPlant(provide_nominal_jacobians=False)          # MuJoCo model + data
plant = UnitreeGo2ROS2Bridge(ROS2BridgeConfig(learner_mode="slow_jacobian_mode2"), sim_plant=sim)
learner = SlowJacobianLearner(MLPCompensator(12, 6, hidden_dim=10), 12, 6, mode="slow_jacobian_mode2")

x = plant.reset()
for k in range(2600):                                                 # 26 s at 100 Hz
    sim.set_deployment_mismatch(k >= 350)                             # +3.8 kg payload, compliant floor
    x_ref = plant.get_reference(k)
    u = plant.compute_base_control(x, x_ref) - learner.predict_compensator(x)
    x_next = plant.step(x, u)                                         # 5 x mj_step @ 500 Hz
    e = plant.compute_residual_error(x, x_next, u, x_ref)
    learner.step_adaptation(x, u, e, plant.get_regime_label(x), k,
                            nominal_jacobians=plant.get_nominal_jacobians(x, u),
                            adapt_enabled=not (350 <= k < 700))
    x = x_next
```

---

## 5. Reproducing Paper Experiments

Each paper artefact is produced by one command:

> [!NOTE]
> Because this repository stores **only source code and compiled supplementary PDFs** (zero pre-baked caches), running the scripts below generates JSON outputs under `experiments/` and `results/` freshly on your machine. Once generated, reruns reuse local caches unless `--skip-cache` is passed.

### 1. Main 18-DOF MuJoCo Benchmark (Table 3 Sim Columns & Figs. 1–6)
```bash
# Run complete 2600-step (26.0 s) 18-DOF MuJoCo simulation benchmark across all controllers
python experiments/run_mujoco_comprehensive_benchmark.py
# Options: --skip-cache | --run-diagnostics-only | --test-barycentric-collapse | --replot-all-only
```
This executes the 3-phase protocol:
* **Phase 1 ($t \in [0.0, 3.5)\,\text{s}$)**: Nominal $15.0\,\text{kg}$ rigid-floor $2.70\,\text{Hz}$ trotting ($\mu = 0.85$); adaptive learners pre-calibrate $\theta_{\text{cal}}$.
* **Phase 2 ($t \in [3.5, 7.0)\,\text{s}$)**: Asymmetric $3.8\,\text{kg}$ front-left payload attached, terrain compliance altered ($\mu = 0.50$), adaptation disabled ($\delta_k = 0$) to expose static Action Error $\mathfrak{R}_A \neq 0$.
* **Phase 3 ($t \in [7.0, 26.0]\,\text{s}$)**: Online adaptation is enabled at $7.0\,\text{s}$, executes a standing hold over $t \in [12.5, 16.0)\,\text{s}$ to test rank collapse, and resumes $2.85\,\text{Hz}$ trotting over $[16.0, 26.0]\,\text{s}$.

### 2. Design-Choice Ablations & Paper Artifact Export (Tables 3–4 & Macros)
```bash
# Reproduces design-choice ablations (FIR lag, Mode 2 clamp/sigma, power iter vs eigvalsh, c_g, kappa_norm)
python experiments/run_design_choice_ablations.py

# Regenerates paper/generated/{table_consolidated.tex,table_ablations.tex,metrics_macros.tex} strictly from JSONs
python experiments/export_paper_artifacts.py
```

### 3. Severe Slip Kinematic Floor Ablation (Mode 2 under $\mu = 0.22$)
```bash
# Sweep kinematic floor gain c_kin in {0.0, 0.875, 1.75, 3.50, 5.25} under slip (mu = 0.22)
python experiments/run_mode2_slip_ablation.py
```

### 4. Pre-Registered $N=50$ Domain-Randomized ROS 2 Suite, External Baselines & Latency (Tables 4–5)
```bash
# Pre-registered N=50 DR ROS 2 loopback suite (46 Phase-3-reachable, exact McNemar & Wilcoxon tests)
python experiments/run_camera_ready_dr50.py

# External Online Adam & Forgetting-Factor RLS nominal sweeps + stress regimes
python experiments/run_camera_ready_nominal_baselines.py

# E2 single-threaded CPU latency profiling (deployment fast path vs. full diagnostic telemetry)
python experiments/run_latency_benchmark.py

# Mode 2 live-gradient vs. raw-replay vs. relinearized secant diagnostic
python experiments/run_mode2_live_secant_check.py

# Canonical N=10 DR loopback & Mode 2 perturbation curvature check (2.23% instantaneous error at t = 10.5 s)
python experiments/run_comprehensive_empirical_validation.py
```

### 5. Single-Trajectory Surrogate Spectral Tracking Verification
```bash
# Directly verifies Modes 1, 2, 3 surrogates against the exact Effective Slow Jacobian
python experiments/verify_surrogates.py
```

### 6. Generate Consolidated LaTeX & Markdown Tables (Table 3)
```bash
# Compiles the consolidated LaTeX table snippet directly matching the publication
python experiments/generate_consolidated_tables.py
```

### 7. Robustness and Ablation Studies (Studies D1–D6 & Table 4)
```bash
# Reproduces Studies D1–D6 and expanded online adaptation baselines (Table 4 & results/)
python experiments/run_deepening_stress_tests.py
# Options: --workers N | --experiments 1,2,3 | --nominal-only | --skip-cache

# Verifies stratified CRB ablation, non-symmetric stability proxy, hold rank, Weyl coverage & saturation
python scripts/verify_reviewer_points.py
```

### 8. Comparative Video & Interactive 3D Viewer
```bash
# (Optional) Generate the three-way comparative MuJoCo movie & HTML5 telemetry player
# (requires the [video] extra)
python scripts/generate_experiment_movie.py

# (Optional) Launch the interactive real-time 3D MuJoCo viewer
python scripts/view_live_mujoco.py
```

---

## 6. MuJoCo Implementation Notes

### Two-rate control loop

```mermaid
flowchart LR
    subgraph L100["100 Hz outer loop (dt = 10 ms)"]
        REF["get_reference(k)"] --> PD["compute_base_control: synergy PD u_base"]
        PD --> U["u = u_base - g(x, theta)"]
        LRN["SlowJacobianLearner: replay buffer + step-size scaling"] -->|"g(x, theta)"| U
    end
    subgraph L500["5 x 500 Hz MuJoCo substeps (sim_dt = 2 ms)"]
        TAU["12 motor torques: PD + VMC stance forces + null-space posture + compensation"] --> STEP["mujoco.mj_step"]
        STEP --> SENS["sensordata: IMU, base pose, foot touch"]
        SENS --> TAU
    end
    U --> TAU
    SENS --> X["12-D synergy state x_k+1 (alpha-filtered velocities)"]
    X --> LRN
    X --> PD
```

### Where MuJoCo is used

| MuJoCo feature | Where | Purpose |
| :--- | :--- | :--- |
| MJCF with free joint, 12 `motor` actuators, IMU / framepos / touch sensors | `UNITREE_GO2_EDU_MJCF_XML` in [`unitree_go2_mujoco.py`](src/plants/unitree_go2_mujoco.py) | Go2-like quadruped model, `implicitfast` integrator, elliptic friction cone |
| `mj_step` substepping | `_vmc_step_substep` | 500 Hz physics under a 100 Hz controller |
| `mj_jacSite` on foot sites | `_vmc_step_substep` | Virtual-model stance forces mapped to joint torques |
| `mj_contactForce` | `get_sensor_telemetry` | Foot normal forces / stance mask |
| `mj_rne` on actual vs. nominal model | `compute_unmodeled_disturbance` | Ground-truth disturbance vs. learned compensation |
| Runtime `MjModel` edits (`body_mass`, `body_inertia`, `geom_friction`, `geom_solref`, `mat_rgba`) | `set_payload`, `set_terrain_properties`, `set_deployment_mismatch` | Payload attachment and terrain changes mid-episode |
| Many `MjData` sharing one `MjModel` | `UnitreeGo2MuJoCoEnsemble` | 256-robot distributional reference |
| `mujoco.viewer.launch_passive`, `mujoco.Renderer` | `scripts/`, `examples/` | Interactive viewing, offscreen video and snapshots |

### Practical notes

> [!IMPORTANT]
> **The MJCF lives in Python.** The model is defined by the `UNITREE_GO2_EDU_MJCF_XML` string. Every plant constructor calls `ensure_go2_mjcf_asset()`, which rewrites `src/plants/assets/unitree_go2_edu.xml` if it differs from that string. Edit the string, not the XML file.

* **Model fidelity.** The model uses primitive geometry with hand-set inertias (15.0 kg total) and approximates the Go2 Edu. It is not Unitree's official mesh model.
* **Calling order.** `plant.step(x, u)` runs the onboard PD/VMC stack closed-loop (applying `g = u_base - u` as compensation) only if `compute_base_control()` was called since the previous step; otherwise `u` is applied open-loop. `get_reference(k)` sets the time index that `step()` and `get_regime_label()` use.
* **State space.** The learner works in a 12-D synergy state `x = [q; dq]` (heave, pitch, roll, two diagonal-trot synergies, collective flexion, plus velocities). The 12 motors are reached through `T_alloc = 2.1 · V_synergy`. See the module docstring of [`unitree_go2_mujoco.py`](src/plants/unitree_go2_mujoco.py).
* **Determinism.** All randomness is seeded: plant noise `seed=42`, compensator `seed=101`, learner `seed=47`. With the pinned environment above, reruns reproduce the committed metrics.
* **"ROS 2 HAL emulation".** All results run `UnitreeGo2ROS2Bridge` in MuJoCo loopback mode. Live `rclpy` publishing activates only if ROS 2 is running. Identifiers such as `use_isaac_nominal_jacobians` are legacy names from an earlier prototype and are kept for compatibility. They route the analytic ZOH Jacobians of the MuJoCo plant.

---

## 7. Code Architecture & Repository Structure

The codebase separates physics simulation, ROS 2 communication, and online adaptation into three clean modules under [`src/`](src/):
* **[`src/plants/abstract_plant.py`](src/plants/abstract_plant.py)** — Minimal `AbstractPlant` interface (`reset`, `step`, `compute_base_control`, `compute_residual_error`, `get_regime_label`, `get_reference`, optional `get_nominal_jacobians`).
* **[`src/plants/unitree_go2_mujoco.py`](src/plants/unitree_go2_mujoco.py)** — `UnitreeGo2MuJoCoPlant` (500 Hz 18-DOF MuJoCo physics, runtime `MjModel` edits, `mj_rne` disturbance oracle, 6-D synergy projection $V \in \mathbb{R}^{12 \times 6}$) and `UnitreeGo2MuJoCoEnsemble` ($N_{\text{env}}=256$ shared-model ensemble).
* **[`src/bridges/go2_ros2_bridge.py`](src/bridges/go2_ros2_bridge.py)** — `UnitreeGo2ROS2Bridge` & `ROS2BridgeConfig` (deterministic 100 Hz CycloneDDS loopback HAL, `/lowstate` & `/lowcmd` serialization, alpha velocity filtering, optional FOH delay compensation, $\pm 23.7\,\text{Nm}$ saturation & safety checks).
* **[`src/learners/slow_jacobian_learner.py`](src/learners/slow_jacobian_learner.py)** — `MLPCompensator` ($p=70$ bilinearly modulated MLP with analytical $J_g, D_x g$), `StratifiedReplayBuffer` ($R=4, N_B=32, n_r=8$), and `SlowJacobianLearner` (`LearnerConfig`, Koopman sensitivity filter $S_k$, Modes 1–3, Fixed-Dist. GGN, Online Adam, Forgetting-Factor RLS, and `compute_diagnostics=False` deployment fast path).

```
go2-slow-jacobian-adaptive-control/
├── src/                           # Core library (pure Python/NumPy/MuJoCo)
│   ├── plants/
│   │   ├── abstract_plant.py                   # Plant-agnostic Hardware Abstraction Layer (HAL)
│   │   ├── unitree_go2_mujoco.py               # 18-DOF MuJoCo plant, runtime edits & 256-robot ensemble
│   │   └── assets/unitree_go2_edu.xml          # Go2 Edu MJCF (auto-synced from unitree_go2_mujoco.py)
│   ├── bridges/
│   │   └── go2_ros2_bridge.py                  # ROS 2 CycloneDDS loopback HAL, FOH buffer & safety clamps
│   └── learners/
│       └── slow_jacobian_learner.py            # MLPCompensator (p=70), StratifiedReplayBuffer, Modes 1–3, Adam, RLS
├── examples/                      # Minimal standalone entry points
│   ├── quickstart_closed_loop.py               # 26.0 s closed-loop rollout matching benchmark rows
│   └── inspect_go2_model.py                    # MuJoCo kinematics, actuators, runtime edits & offscreen render
├── experiments/                   # Full benchmark, ablation & statistics reproduction scripts
│   ├── run_mujoco_comprehensive_benchmark.py   # Main 26.0 s 18-DOF benchmark & 256-robot ensemble
│   ├── run_camera_ready_dr50.py                # Pre-registered N=50 DR ROS 2 suite & exact McNemar/Wilcoxon tests
│   ├── run_camera_ready_nominal_baselines.py   # Online Adam & Forgetting-Factor RLS sweeps & stress regimes
│   ├── run_latency_benchmark.py                # E2 single-threaded CPU latency profiler (deploy vs. telemetry)
│   ├── run_mode2_live_secant_check.py          # Mode 2 relinearized vs. raw vs. live secant diagnostic
│   ├── run_comprehensive_empirical_validation.py # Canonical 10-seed DR & t=10.5 s curvature check
│   ├── run_design_choice_ablations.py          # Isolated design-choice ablations (FIR, Mode 2, kappa_norm)
│   ├── run_galatolo_review_ablations.py        # Global 1,900-step coercivity & hold-rank diagnostics
│   ├── run_mode2_slip_ablation.py              # Severe slip kinematic-floor ablation (mu = 0.22)
│   ├── run_deepening_stress_tests.py           # Extended stress tests (Studies D1–D6)
│   ├── verify_surrogates.py                    # Surrogate spectral tracking & nominal-physics check
│   ├── generate_consolidated_tables.py         # Consolidated table generator
│   ├── export_paper_artifacts.py               # Exports LaTeX tables & macros from generated JSONs
│   ├── export_companion_artifacts.py           # Exports companion compendium tables from generated JSONs
│   └── export_pgfplots_data.py                 # Exports tabular data from generated JSONs
├── scripts/                       # Verification, diagnostics, movie generation & live 3D viewer
│   ├── diagnose_crb_physics.py                 # Forensic CRB & gradient-source diagnostics
│   ├── verify_reviewer_points.py               # Independent nonsymmetric spectral & rank verification
│   ├── generate_experiment_movie.py            # Generates 3-way comparative MuJoCo MP4 & HTML5 player
│   └── view_live_mujoco.py                     # Interactive real-time 3D MuJoCo viewer
├── tests/                         # 18 automated unit & theory tests (pytest)
│   ├── test_learners_and_bridge.py             # Analytical Jacobians, replay, Adam/RLS, deploy parity, ROS 2
│   ├── test_mujoco_plant.py                    # Physics substepping, standing-hold rank collapse, Mode 2
│   └── test_theoretical_extensions.py          # Action Error, O(delta^-1) relaxation, barycentric & spectrum tests
├── supplementary_material/        # Compiled additional material PDFs (65 pages total)
│   ├── README.md                               # Guide to Companion Papers S1–S3 & external Zenodo archives
│   ├── S1_theoretical_foundations.pdf          # Companion Paper S1: STO theory, Koopman & rank proofs (33 pp.)
│   ├── S2_system_and_reproducibility.pdf       # Companion Paper S2: MJCF, VMC, 50-seed spec & repro guide (11 pp.)
│   └── S3_empirical_compendium.pdf             # Companion Paper S3: Full N=50 DR matrices, CIs & sweeps (21 pp.)
├── FAQ.md                                      # Technical Q&A & research lineage
├── llms.txt                                    # Structured AI/LLM code & repository index
├── CITATION.cff                                # Citation metadata (GitHub "Cite this repository")
├── codemeta.json                               # CodeMeta v2.0 / Schema.org JSON-LD metadata
├── .zenodo.json                                # Zenodo software archival metadata
├── pyproject.toml                              # PEP 517 build configuration
├── requirements.txt                            # Minimum Python dependency versions
├── .gitignore                                  # Git ignore rules
├── LICENSE                                     # Apache 2.0 License
└── README.md                                   # This documentation
```

### Adapting to another robot

The learner only talks to the [`AbstractPlant`](src/plants/abstract_plant.py) interface (`reset`, `step`, `compute_base_control`, `compute_residual_error`, `get_regime_label`, `get_reference`, and optionally `get_nominal_jacobians`). To use the method on another MuJoCo robot, implement those methods around your own `MjModel`/`MjData`. Mode 2 needs no plant Jacobians (`get_nominal_jacobians` may return `None`).

---

## 8. Domain-Randomized ROS 2 Loopback Emulation Architecture (`UnitreeGo2ROS2Bridge`)

In our benchmark, deployment constraints are evaluated exclusively via **domain-randomized ROS 2 deterministic loopback emulation** modeled after the Unitree Go2 Edu architecture:
* **Runtime Middleware Interface**: ROS 2 Humble / Iron with Eclipse CycloneDDS topic schemas (`/lowstate`, `/lowcmd`).
* **Control Rate**: $100\,\text{Hz}$ outer adaptive control loop ($\Delta t = 10\,\text{ms}$) driving five $500\,\text{Hz}$ MuJoCo rigid-body substeps.
* **First-Order Low-Pass Alpha Velocity Filter & Optional FOH Delay Buffer**: Smooths 6-D synergy velocities in the plant loop ($\alpha_f = 0.25$) and provides a contact-gated alpha filter helper ($\alpha_f = 0.82$) plus an optional Fractional First-Order Hold action buffer (`enable_delay_compensation = False` during Section 6 benchmarks; physical delay compensation is reserved for future hardware transfer).
* **Implemented Saturation & Projection Bounds**:
  * Motor torque clipping: $\pm 23.7\,\text{Nm}$ per joint in `map_to_12dof_torques` / `map_generalized_control_to_lowcmd`
  * Parameter projection ball: $\Pi_{B_{20}}$ ($\|\theta_k\|_2 \le 20.0$) in `SlowJacobianLearner`
  * Fall detection threshold: $z < 0.13\,\text{m}$ or $|\theta_p|, |\theta_r| > 0.78\,\text{rad}$ in `UnitreeGo2MuJoCoPlant.is_fallen`

---

## 9. Citation & Related Research Program

If you use this codebase or find our work helpful, please cite:

```bibtex
@inproceedings{lippi2027slowjacobian,
  title     = {From Distributional Operators to Single-Trajectory Simulated Quadruped Control: Online Slow-Jacobian Surrogates and Stratified Experience Replay},
  author    = {Lippi, Vittorio and Satler, Massimo and Galatolo, Stefano},
  booktitle = {Proceedings of the 7th International Conference on Robotics, Computer Vision and Intelligent Systems (ROBOVIS 2027), Communications in Computer and Information Science (CCIS)},
  publisher = {Springer},
  year      = {2027}
}
```

Machine-readable metadata is provided in [`CITATION.cff`](CITATION.cff), [`codemeta.json`](codemeta.json), [`.zenodo.json`](.zenodo.json), and [`llms.txt`](llms.txt); see [`FAQ.md`](FAQ.md) for a comprehensive technical Q&A and [`supplementary_material/README.md`](supplementary_material/README.md) for Companion Papers S1–S3 and narrated English videos.

### Related Research Program (Lippi, Satler & Galatolo)

* **STO Neural Adaptive Control Theory:** S. Galatolo & V. Lippi (2026), *Autonomous Neural Adaptive Control as a Self-Consistent Transfer Operator*, [`arXiv:2611.15649`](https://arxiv.org/abs/2611.15649) ([DOI `10.48550/arXiv.2611.15649`](https://doi.org/10.48550/arXiv.2611.15649)) · Companion code [`sto-adaptive-control`](https://github.com/VittorioFreiburg/sto-adaptive-control) ([Zenodo `10.5281/zenodo.24112629`](https://doi.org/10.5281/zenodo.24112629)).
* **Action Error & Closed-Loop Taxonomy:** V. Lippi (2026), *Learning Changes the World and Then What Was Learned Has Changed: Training and Deploying Neural Networks in the Control Loop*, *Proc. 23rd ICINCO*, pp. 15–26 ([DOI `10.5220/0015198100004979`](https://doi.org/10.5220/0015198100004979) · [`arXiv:2610.22084`](https://arxiv.org/abs/2610.22084)) · Companion code [`Action-Error`](https://github.com/VittorioFreiburg/Action-Error) ([Zenodo `10.5281/zenodo.22774300`](https://doi.org/10.5281/zenodo.22774300)).
* **Mathematical Foundations of Self-Consistent Transfer Operators:** S. Galatolo (2022), *Self-Consistent Transfer Operators: Invariant Measures, Convergence to Equilibrium, Linear Response and Control of the Statistical Properties*, *Communications in Mathematical Physics* 395(2):715–772 ([DOI `10.1007/s00220-022-04444-4`](https://doi.org/10.1007/s00220-022-04444-4)).
* **Earlier Sensorimotor & Gait-Phase Robotics Precedents:** V. Lippi & T. Mergner (2017, *Front. Neurorobot.*, [DOI `10.3389/fnbot.2017.00049`](https://doi.org/10.3389/fnbot.2017.00049)), V. Lippi (2018, *Robot. Auton. Syst.*, [DOI `10.1016/j.robot.2018.05.012`](https://doi.org/10.1016/j.robot.2018.05.012)), and V. Lippi et al. (2021, *Proc. 18th ICINCO*, [DOI `10.5220/0010554401710178`](https://doi.org/10.5220/0010554401710178)).

---

## 10. License

This project is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.
