# Frequently Asked Questions (FAQ): Online Slow-Jacobian Surrogates & Stratified Experience Replay

> **TL;DR:** This repository accompanies *"From Distributional Operators to Single-Trajectory Simulated Quadruped Control: Online Slow-Jacobian Surrogates and Stratified Experience Replay"* (Vittorio Lippi, Massimo Satler & Stefano Galatolo, ROBOVIS 2027, Springer CCIS). It translates infinite-dimensional **Self-Consistent Transfer Operator (STO)** theory ($\mathcal{J}_* = H_* + C_* R_* B_*$) into a **100 Hz, 70-parameter CPU controller (`1.21–1.35 ms` deployment median, `4.45–7.09 ms` max, `0/1900 > 10 ms`, zero GPU)** that raises the observed chattering onset gain by **at least `1.5x`** (**`41.4x` lower chattering** at $\eta = 3.00$ vs. static GGN pushed past its limit), preserves multi-regime curvature rank ($\ge 25$ vs. `6` for FIFO-32) during standing pauses, achieves **`0.189 rad / 0.171 Nm`** nominal performance (Frobenius Mode 3), and completes **`37/50`** (Mode 1) and **`36/50`** (Mode 3) pre-registered domain-randomized ROS 2 loopback trials without falling (`46` Phase-3-reachable).

---

## Table of Contents

- [Part I — Concepts & Theoretical Foundations](#part-i--concepts--theoretical-foundations)
  - [Q1. What is "Action Error" in closed-loop neural adaptive control?](#q1-what-is-action-error-in-closed-loop-neural-adaptive-control)
  - [Q2. What are Self-Consistent Transfer Operators (STO) and why do they apply to robotics?](#q2-what-are-self-consistent-transfer-operators-sto-and-why-do-they-apply-to-robotics)
  - [Q3. What is the Effective Slow Jacobian ($\mathcal{J}_* = H_* + C_* R_* B_*$) and why do SGD and Fixed-Dist. GGN chatter past $\eta_c = 2.0$?](#q3-what-is-the-effective-slow-jacobian-mathcalj_--h_--c_-r_-b_-and-why-do-sgd-and-fixed-dist-ggn-chatter-past-eta_c--20)
  - [Q4. How does this differ from Reinforcement Learning, MPC, classical MRAC/L1 adaptive control, and continual learning?](#q4-how-does-this-differ-from-reinforcement-learning-mpc-classical-mracl1-adaptive-control-and-continual-learning)
  - [Q5. How do you collapse a 256-robot STO ensemble down to a single 100 Hz trajectory? (Measure-to-Trajectory Reduction & Koopman Duality)](#q5-how-do-you-collapse-a-256-robot-sto-ensemble-down-to-a-single-100-hz-trajectory-measure-to-trajectory-reduction--koopman-duality)
- [Part II — Algorithms, Surrogates & Failure Modes](#part-ii--algorithms-surrogates--failure-modes)
  - [Q6. How do Modes 1, 2, and 3 compare, and how does Jacobian-free Mode 2 work without $\nabla_x f, \nabla_u f$?](#q6-how-do-modes-1-2-and-3-compare-and-how-does-jacobian-free-mode-2-work-without-nabla_x-f-nabla_u-f)
  - [Q7. Why not simply halve the learning rate (Conservative GGN) or low-pass filter motor torques?](#q7-why-not-simply-halve-the-learning-rate-conservative-ggn-or-low-pass-filter-motor-torques)
  - [Q8. What is the "Identifiability Trap" (standing-hold rank collapse), and how does Stratified Experience Replay fix it?](#q8-what-is-the-identifiability-trap-standing-hold-rank-collapse-and-how-does-stratified-experience-replay-fix-it)
  - [Q9. How do you handle hybrid foot impacts, velocity sensor noise, and nullspace posture dampers?](#q9-how-do-you-handle-hybrid-foot-impacts-velocity-sensor-noise-and-nullspace-posture-dampers)
- [Part III — Implementation, Benchmarks & Extensibility](#part-iii--implementation-benchmarks--extensibility)
  - [Q10. What are the exact compute, Big-O complexity, memory, and CPU latency budgets?](#q10-what-are-the-exact-compute-big-o-complexity-memory-and-cpu-latency-budgets)
  - [Q11. How do I reproduce the benchmarks, ablation tables, tests, and interactive 3-way video player?](#q11-how-do-i-reproduce-the-benchmarks-ablation-tables-tests-and-interactive-3-way-video-player)
  - [Q12. Is this locked to the Unitree Go2, or can I wrap it around my own robot or certified controller?](#q12-is-this-locked-to-the-unitree-go2-or-can-i-wrap-it-around-my-own-robot-or-certified-controller)
  - [Q13. What are the current limitations and the roadmap to physical hardware deployment?](#q13-what-are-the-current-limitations-and-the-roadmap-to-physical-hardware-deployment)
- [Part IV — The Lippi & Galatolo Research Program & Citability](#part-iv--the-lippi--galatolo-research-program--citability)
  - [Research Lineage Flowchart](#research-lineage-flowchart)
  - [Chronological Bibliography & Companion Repositories](#chronological-bibliography--companion-repositories)
  - [Consolidated BibTeX for Citing This Research Program](#consolidated-bibtex-for-citing-this-research-program)

---

## Part I — Concepts & Theoretical Foundations

### Q1. What is "Action Error" in closed-loop neural adaptive control?

**Short answer:** In physical control loops, *"learning changes the world, and then what was learned has changed."* Updating a neural network's weights $\theta$ modifies control torques $u_k$, which alters state transitions $x_{k+1} = f(x_k, u_k) + w_k$, breaking invariance of the training state distribution $\mu_{\text{off}}$ and producing a non-zero distributional **Action Error** ($\mathfrak{R}_A := P_{\theta_{\text{off}}}\mu_{\text{off}} - \mu_{\text{off}} \neq 0$).

This closed-loop pathology was identified empirically in human-inspired humanoid posture prediction by **Lippi (2018)** ([*Robotics and Autonomous Systems* 107:63–70](https://doi.org/10.1016/j.robot.2018.05.012))—extending modular Disturbance Estimation and Compensation (DEC) control (**Lippi & Mergner, 2017**, [*Frontiers in Neurorobotics* 11:49](https://doi.org/10.3389/fnbot.2017.00049))—and later formalized into a three-part closed-loop taxonomy by **Lippi (ICINCO 2026)** ([DOI: `10.5220/0015198100004979`](https://doi.org/10.5220/0015198100004979), [`arXiv:2610.22084`](https://arxiv.org/abs/2610.22084), companion repo [`VittorioFreiburg/Action-Error`](https://github.com/VittorioFreiburg/Action-Error), Zenodo [`10.5281/zenodo.22774300`](https://doi.org/10.5281/zenodo.22774300)):

1. **Closed-Loop Identification Error:** During offline data collection with an active baseline controller, feedback correlates state and control inputs with unobserved process noise.
2. **Action Error ($\mathfrak{R}_A \neq 0$):** Once a trained compensator is deployed or the plant shifts (e.g., `+3.8 kg` payload and compliant terrain at $t = 3.5\,\text{s}$), the closed-loop transfer operator $P_{\theta_{\text{off}}}$ no longer leaves $\mu_{\text{off}}$ invariant.
3. **Tracking Error:** Online weight updates chase a moving distribution; naive fixed-clipping heuristics from ICINCO 2026 under-adapt and cause the simulated Go2 to fall at **`17.48 s`** after resuming `2.85 Hz` trotting.

You can verify Action Error monotonicity directly in [`tests/test_theoretical_extensions.py`](tests/test_theoretical_extensions.py) (`test_action_error_invariance_residual_and_monotonicity`).

---

### Q2. What are Self-Consistent Transfer Operators (STO) and why do they apply to robotics?

**Short answer:** **Self-Consistent Transfer Operators (STO)**—introduced mathematically by **Galatolo (2022)** ([*Commun. Math. Phys.* 395(2):715–772](https://doi.org/10.1007/s00220-022-04444-4))—generalize Markov transfer operators to systems whose transition kernel depends on the current state measure itself. In **Galatolo & Lippi (2026)** ([`arXiv:2611.15649`](https://arxiv.org/abs/2611.15649), [`10.48550/arXiv.2611.15649`](https://doi.org/10.48550/arXiv.2611.15649), companion repo [`VittorioFreiburg/sto-adaptive-control`](https://github.com/VittorioFreiburg/sto-adaptive-control), Zenodo [`10.5281/zenodo.24112629`](https://doi.org/10.5281/zenodo.24112629)), an online adaptive controller and its physical plant are modeled jointly on the product space of states and weights $(\mu, m) \in \mathcal{M}(X) \times \mathcal{M}(\Theta)$.

Under noisy closed-loop dynamics ($w_k \sim \mathcal{N}(0, \Sigma_w)$, $\Sigma_w \succ 0$), each fixed parameter vector $\theta$ induces a Markov operator $P_\theta$ with a spectral gap and unique invariant measure $\mu_\theta$, while the averaged loss gradient is:
$$G(\mu, \theta) = \int_X \nabla_\theta \ell(x, \theta)\, d\mu(x).$$

When a parallel ensemble of controllers shares barycentric weight updates, **barycentric averaging** collapses the parameter distribution's Wasserstein-1 distance $W_1(m_k, \delta_{\theta_k})$ to zero in one step ($k=1$), yielding a *monokinetic* self-consistent equilibrium $\theta_*$ satisfying $\overline{G}(\theta_*) := G(\mu_{\theta_*}, \theta_*) = 0$ (verified in [`tests/test_theoretical_extensions.py`](tests/test_theoretical_extensions.py)). That mathematical bridge exposes the exact closed-loop curvature governing update stability—turning an intuitive robotics stability problem into an analyzable spectral operator problem.

---

### Q3. What is the Effective Slow Jacobian ($\mathcal{J}_* = H_* + C_* R_* B_*$) and why do SGD and Fixed-Dist. GGN chatter past $\eta_c = 2.0$?

**Short answer:** Differentiating the self-consistent gradient $\overline{G}(\theta) = G(\mu_\theta, \theta)$ with respect to $\theta$ via implicit/linear-response differentiation gives the **Effective Slow Jacobian** (`paper/main.tex`, Eq. 7):

$$\mathcal{J}_* := D\overline{G}(\theta_*) = \underbrace{H_*}_{\text{Fixed-dist.\ curvature}} + \underbrace{C_* R_* B_*}_{\text{Closed-loop distributional feedback}} \in \mathbb{R}^{p \times p}$$

Read $C_* R_* B_*$ from right to left:
- **$B_* := (D_\theta P_{\theta_*})\mu_*$:** Immediate push-forward sensitivity of the state distribution to a weight update.
- **$R_* := (\mathrm{Id} - P_*)^{-1} = \sum_{j=0}^\infty P_*^j$:** Transfer-operator resolvent accumulating that perturbation along future physical closed-loop steps.
- **$C_* := D_\mu G(\mu_*, \theta_*)$:** How the shifted invariant measure changes tomorrow's averaged gradient.

Standard learners (SGD, Adam, Fixed-Distribution Generalized Gauss–Newton $\hat{H}_k$) set $C_* R_* B_* \equiv 0$. On the 18-DOF Unitree Go2, Fixed-Dist. GGN underestimates single-trajectory curvature $\lambda_{\max}^{\text{sym}}(\hat{\mathcal{J}}_k)$ by **`49.7%`** (**`1.99x`** ratio in Mode 1; `48.1%` in perturbation tests at $t = 10.5\,\text{s}$). Consequently, when the step gain factor $\eta$ in $\delta_k = \eta / \hat{L}_{\theta,k}$ crosses the discrete static-Hessian limit $\eta_c = 2.0$:
- **Fixed-Dist. GGN ($\mathcal{B}_k$)** bifurcates abruptly into **35–50 Hz period-doubling chattering**: `0.163 Nm` ($\eta=1.90$) $\to$ `1.665 Nm` ($\eta=2.05$) $\to$ falls at **`17.25 s`** ($\eta=2.25$) $\to$ `5.444 Nm` ($\eta=2.50$) $\to$ **`6.929 Nm`** ($\eta=3.00$).
- **Slow-Jacobian Modes 1–3** divide by $\hat{L}_{\theta,k}$ incorporating $\widehat{\mathrm{CRB}}_k$, raising the observed chattering onset by **at least `1.5x`** (consistent with the $\sim 2\times$ curvature ratio, though not a certified bound). At $\eta = 3.00$, Mode 1 stays at **`0.167 Nm`** (**`41.4x` lower chattering** vs. static GGN pushed past its limit), Mode 2 at `0.342 Nm`, and Mode 3 at `0.193 Nm`, with **zero falls across all $\eta \in [0.50, 3.00]$ for Modes 2 and 3**.

*(Note on non-normality: across all **1,900 nominal Phase-3 steps**, exact $70\times 70$ eigenvalue diagnostics confirm global coercivity $\min_j \mathrm{Re}\,\lambda_j \ge 0.074 > 0$, and the symmetric adiabatic proxy $\delta_c = 2/\lambda_{\max}^{\text{sym}}(\hat{\mathcal{J}}_k)$ matches the exact nonsymmetric linear limit $\delta_c^{\text{lin}}$ within **`1.15%` median** and **`8.82%` maximum**.)*

---

### Q4. How does this differ from Reinforcement Learning, MPC, classical MRAC/L1 adaptive control, and continual learning?

| Paradigm | Needs Offline Sim / Accurate Model? | Handles Unseen $+25\%$ Asymmetric Payload On-the-Fly? | Accounts for Closed-Loop Distribution Feedback ($C_* R_* B_*$)? | Prevents Standing-Hold Rank Collapse? | Compute per 100 Hz Step |
| --- | --- | --- | --- | --- | --- |
| **Offline RL** | Yes (millions of rollouts) | Degrades outside training randomization | Offline only (frozen policy at runtime) | N/A | Policy inference |
| **Online Nonlinear MPC** | Yes (full physics + contact schedule) | Fails without online parameter ID | Via explicit model horizon | N/A | Heavy real-time QP |
| **Classical MRAC / $\mathcal{L}_1$ / Online RLS** | Linear-in-parameters or bandwidth-limited filter | Partial (see Study D6 in [`experiments/run_deepening_stress_tests.py`](experiments/run_deepening_stress_tests.py)) | No ($C_* R_* B_*$ ignored) | Unless concurrent-learning buffer added | $O(p^2)$ |
| **Standard Online SGD / Adam / Fixed-Dist. GGN** | No / nominal only | Underestimates curvature by **49.7%**; chatters past $\eta_c=2.0$ | **No** | **No** (FIFO-32 drops to rank **6**) | $O(p)$ to $O(N_B m p^2)$ |
| **This Work (STO Surrogates Modes 1–3 + $\mathcal{B}_k$)** | **Mode 2 needs zero dynamic plant Jacobians**; Modes 1 & 3 use nominal ZOH | **Yes** (`0.189 rad` Mode 3 nominal; `37/50` Mode 1 & `36/50` Mode 3 DR survival) | **Yes** (3 online $\widehat{\mathrm{CRB}}_k$ surrogates) | **Yes** ($\text{rank}_\varepsilon \ge 25$) | **`1.21–1.35 ms` deploy CPU** (NumPy, `0/1900 > 10 ms`) |

Unlike heuristics that patch chattering with blind torque filters or tiny fixed step sizes, STO theory explains *where* the instability boundary lies ($\delta_c$) and *why* it moves with closed-loop sensitivity $\|S_k\|_F$.

---

### Q5. How do you collapse a 256-robot STO ensemble down to a single 100 Hz trajectory? (Measure-to-Trajectory Reduction & Koopman Duality)

Evaluating $H_*$ and $C_* R_* B_*$ directly (`UnitreeGo2MuJoCoEnsemble`, `paper/main.tex` Eq. 8) requires $N_{\text{env}}=256$ parallel MuJoCo clones sharing $\theta_k$—impossible onboard a single deployed robot. Our **Measure-to-Trajectory Reduction** replaces both measure-level objects in real time:

1. **Invariant Measure $\mu_{\theta_k} \longrightarrow$ Gait-Stratified Replay Buffer $\mathcal{B}_k$:** Stores $N_B = 32$ tuples across $R=4$ operational strata (8 slots each), providing the empirical measure $\hat{\mu}_k$ and relinearized buffered gradient $\hat{G}_k = G_{\text{buf}}(\hat{\mu}_k, \theta_k)$.
2. **Transfer-Operator Resolvent $R_* B_* \longrightarrow$ Regularized Koopman Sensitivity Filter $S_k$:** By **Koopman–Perron–Frobenius duality** ($\langle \psi, P_\theta \nu \rangle = \langle U_\theta \psi, \nu \rangle$), choosing the pointwise gradient observable avoids density estimation in $\mathbb{R}^{12}$ and projects $R_* B_*$ onto the single trajectory's tangent sensitivity recursion $S_{k+1} = \Phi_k S_k + \Lambda_k \in \mathbb{R}^{12 \times 70}$ (`paper/main.tex`, Lemma 1; extended proofs in Companion Paper S1). Storing $S_i$ inside $\mathcal{B}_k$ accomplishes five coupled functions simultaneously:
   - Bypassing the $12$-D curse of dimensionality via direct matrix contraction $J_{\text{eff}, i}^\top K_{\text{cl}} S_i$;
   - Preserving closed-loop temporal sensitivity inside non-chronological stratified replay slots;
   - Absorbing hybrid foot impacts via isotropic damping $S_k \leftarrow \gamma_{\text{contact}} S_k$;
   - Supporting optional FIR lag-aware gradient compensation (`use_lag_compensation`);
   - Supplying the bounded kinematic sensitivity floor $\Delta\lambda_k^{\text{kin}}$ that protects Jacobian-free Mode 2.

---

## Part II — Algorithms, Surrogates & Failure Modes

### Q6. How do Modes 1, 2, and 3 compare, and how does Jacobian-free Mode 2 work without $\nabla_x f, \nabla_u f$?

All three modes live in [`SlowJacobianLearner`](src/learners/slow_jacobian_learner.py) (`step_rule`: `mode1_chain`, `mode2_secant`, `mode3_frob`), evaluate the identical relinearized buffered gradient $\hat{G}_k$, and differ only in how they estimate the Effective Slow-Jacobian curvature bound $\hat{L}_{\theta,k}$:

| Mode | Plant Jacobians Needed? | Curvature Estimator $\hat{L}_{\theta,k}$ | Nominal RMSE / Slew / Chatt / Rank | DR ($N=50$) Surv. [95% CI] / PF RMSE / PF Chatt | Deploy CPU Med (Max) | Best Use Case |
| --- | --- | --- | :---: | :---: | :---: | --- |
| **Mode 1 (`mode1_chain`)** | Yes (nominal ZOH $\nabla_x f, \nabla_u f$) | 2nd power iteration on $\hat{H}_k + \widehat{\mathrm{CRB}}_k^{\text{chain}}$ | `0.213 rad` / `1163.8 Nm/s` / `0.204 Nm` / `25` | **`37/50`** `[0.60, 0.85]` / `0.211 rad` / `0.175 Nm` | `1.35 ms` (`6.74 ms`) | Strongest overall DR survival ($t_{\text{P3}}=17.75\,\text{s}$) & load-switching resilience (`+6.0 kg`, `1 s` switching) |
| **Mode 2 (`mode2_secant`)** | **None** (`provide_nominal_jacobians=False`; uses kinematic proxy) | $\hat{\lambda}_{\max}(\hat{H}_k) + (1-\omega_k)\bar{\gamma}_k^{\text{fb}} + \omega_k \Delta\lambda_k^{\text{kin}}$ | `0.205 rad` / `1163.1 Nm/s` / `0.236 Nm` / **`26`** | `30/50` `[0.45, 0.74]` / `0.215 rad` / `0.225 Nm` | **`1.21 ms`** (`7.09 ms`) | **Reduced kinematic-model variant** when dynamic plant Jacobians are unavailable; 0 falls across $\eta \in [0.5, 3.0]$ |
| **Mode 3 (`mode3_frob`)** | Yes (nominal ZOH $\nabla_x f, \nabla_u f$) | $\hat{\lambda}_{\max}(\hat{H}_k) + 0.42\,\|\widehat{\mathrm{CRB}}_k^{\text{chain}}\|_F$ | **`0.189 rad`** / `1179.1 Nm/s` / **`0.171 Nm`** / **`26`** | `36/50` `[0.58, 0.84]` / `0.216 rad` / `0.178 Nm` | `1.23 ms` (**`4.45 ms`**) | **Best nominal balance & tightest max latency**; lowest nominal chattering (`0.171 Nm`) and 0 falls across $\eta \in [0.5, 3.0]$ |

**How Mode 2 Works (Transparent Camera-Ready Framing):**
Mode 2 forms a $\tau=4$ Barzilai–Borwein secant residual $y_k^{\text{fb}} = (\hat{G}_k - \hat{G}_{k-4}) - \hat{H}_k(\theta_k - \theta_{k-4})$, rectifies and EMA-smooths $\hat{\gamma}_k^{\text{fb}}$, and blends via $\omega_k = \exp(-\|\Delta\theta_k\|_2^2 / \sigma_{\theta,\text{sec}}^2)$ ($\sigma_{\theta,\text{sec}} = 1.2$) toward a bounded double-integrator kinematic floor $\Delta\lambda_k^{\text{kin}}$ ($\rho(\Phi_{\text{kin}}) = 0.82$, $c_{\text{kin}} = 1.75$, proven bounded in Proposition 2).
- *Important transparent finding (Section 6.5 & Fig. 7c):* Across relinearized (`2.3%`), raw-replay (`0.7%`), and live-gradient (`0.5%`) diagnostics, raw secants $\hat{\gamma}_k^{\text{fb}}$ are positive on `< 3%` of Phase-3 steps and never exceed the `0.65` clamp. Zeroing raw secants reproduces Full Mode 2 identically on $N=50$ (`30/50`, `0.215 rad`, `0.225 Nm`). Mode 2 therefore acts as a **reduced kinematic-model variant** of Mode 1 requiring no dynamic plant Jacobians, and its apparent survival lead on smaller 10-trial subsets (`8/10`) does not hold at $N=50$ (`30/50` vs. Mode 1 `37/50`, McNemar $p = 0.016$).

---

### Q7. Why not simply halve the learning rate (Conservative GGN) or low-pass filter motor torques?

We directly tested static gain halving via **Conservative GGN** ($\mathcal{B}_k, \eta=0.84$) alongside **Online Adam** ($\mathrm{lr}=0.08$) and **Forgetting-Factor RLS** ($\gamma=0.995, \alpha=1$) in Tables 4 and 5 (`paper/generated/table_consolidated.tex`, `table_ablations.tex`):

1. **Online $\sim 2\times$ Curvature Estimation Without Manual Gain Halving:** Conservative GGN ($\eta=0.84$) achieves similar survival (`33/50` vs. Mode 1 `37/50`, McNemar $p = 0.125$, NS), confirming that the defensible contribution of Modes 1–3 is **estimating the $\approx 2\times$ closed-loop curvature factor online** from single-trajectory sensitivities rather than hand-tuning a halved static gain. Mode 1 still extends mean Phase-3 survival time $t_{\text{P3}}$ over Conservative GGN (`17.75` vs. `16.40 s`, Wilcoxon $p = 0.039$) and lowers RMSE on **`+6.0 kg` payload** (`0.219` vs. `0.223 rad`), **soft terrain** $\mu=0.40$ (`0.191` vs. `0.197 rad`), and **`1 s` load switching** (`0.190` vs. `0.219 rad`; cutting chattering from `0.208` to `0.142 Nm`).
2. **State-dependent vs. blind braking:** Mode 1–3 braking scales automatically with closed-loop sensitivity $\|S_k\|_F$—raising chattering onset by at least $1.5\times$ past $\eta_c = 2.0$ without manual gain throttling. Meanwhile, Online Adam exhibits non-monotonic nominal failure at $\mathrm{lr}=0.05$, and Forgetting-Factor RLS suffers standing-hold inverse-covariance windup ($\mathrm{tr}(P_k): 28.6 \to 90.1$ at $\gamma=0.995$, exploding past $10^3$ with post-hold falls at $\gamma=0.985$).
3. **Why not torque low-pass filtering?** Filtering physical motor commands introduces phase lag directly inside the 500 Hz rigid-body plant loop, eroding phase margin without stopping internal parameter oscillation.

---

### Q8. What is the "Identifiability Trap" (standing-hold rank collapse), and how does Stratified Experience Replay fix it?

During dynamic trotting, recently visited states mix rapidly across the gait cycle. However, when a quadruped pauses in a standing hold ($t \in [12.5, 16.0)\,\text{s}$), a standard chronological FIFO buffer ($N_B=32$ at 100 Hz) evicts all swing postures in **0.32 seconds**. Once the buffer holds only near-identical stance postures $x_{\text{eq}}$, the curvature Gram matrix $\Sigma_k = \frac{1}{|\mathcal{B}_k|}\sum_i J_g(x_i, \theta_k)^\top J_g(x_i, \theta_k)$ collapses to rank $\le m = 6 \ll p = 70$ (**Proposition 1**). Hold operator error against an $N_B=128$ stratified reference stalls at **`0.85`** for FIFO-32, and non-adaptive (`17.23 s`) and fixed-clipping (`17.48 s`) baselines fall when brisk `2.85 Hz` trotting resumes.

**Stratified Experience Replay (`StratifiedReplayBuffer`):** Inspired by smooth gait-phase partitioning in wearable robotics (**Lippi et al., ICINCO 2021**, [`10.5220/0010554401710178`](https://doi.org/10.5220/0010554401710178)), we partition states into $R=4$ strata (`stance`, `trot A`, `flexion`, `trot B`; $n_r = 8$ slots each, novelty distance $d_{\min} = 0.03$, 200-step staleness guard). During any standing hold, incoming states enter *only* the stance stratum ($r=0$), leaving 24 dynamic states intact indefinitely:
- Preserves effective thresholded rank $\mathrm{rank}_\varepsilon(\Sigma_k) \ge \mathbf{25}$ (Mode 1) and **`26`** (Modes 2 & 3) vs. **`6`** for FIFO-32;
- Lowers hold Slow-Jacobian operator error from **`0.85`** ($N_B=1$) to **`0.43`** ($N_B=32$) and **`0.41`** ($N_B=64$);
- Cuts post-hold resumption peak error by **`71.3%`** (Mode 1, `0.600 rad`), **`77.8%`** (Mode 2, `0.464 rad`), and **`77.3%`** (Mode 3) relative to Fixed Clipping (`2.088 rad`).
- *Honest operational trade-off (Remark 1 & Section 6.3):* In this 3.5 s pause benchmark, rank preservation brings **no clear tracking or survival advantage over FIFO-32**: FIFO-32 refills within `0.32 s` upon resumption and yields lower nominal and DR pre-fall RMSE (`0.183` vs. `0.211 rad`), while $\mathcal{B}_k$ extends Mode 1 mean $t_{\text{P3}}$ (`17.75` vs. `15.40 s`, $p = 0.002$) with equal survival count in Mode 3 (`36` vs. `35/50`, $p = 1.000$). Scenarios where mismatch shifts during a pause or pauses exceed `3.5 s` remain untested.

---

### Q9. How do you handle hybrid foot impacts, velocity sensor noise, and nullspace posture dampers?

- **Hybrid foot impacts:** Differentiating explicitly across discontinuous contact guards $\mathcal{S}_{\text{contact}}$ amplifies impact velocity noise. Instead, whenever `regime(x_k) != regime(x_{k-1})`, we apply isotropic contraction $S_k \leftarrow \gamma_{\text{contact}} S_k$ ($\gamma_{\text{contact}} = 0.70$), combined with spectral rescaling of $\Phi_k$ to `0.985` whenever $\rho(\Phi_k) > 0.995$. (Table 4a shows disabling impact damping $\gamma_{\text{contact}}=1.0$ stays nominally stable at `0.209 rad` / `0.184 Nm`, confirming $\gamma_{\text{contact}}=0.70$ acts as a protective guard alongside $\Phi_k$ spectral normalization.)
- **Velocity sensor noise:** Rather than finite-differencing accelerations (which amplifies noise by $1/\Delta t^2$), residuals use first-order low-pass alpha-filtered velocities ($\alpha_f = 0.25$ in the 12-D plant state; $\alpha_f = 0.82$ in the contact-gated bridge helper) plus buffer averaging, $\tau=4$ differencing, and $\beta_{\text{ema}} = 0.75$ smoothing.
- **Orthogonal nullspace posture safety:** Motor commands sum $T_{\text{alloc}} u_k$ ($T_{\text{alloc}} = 2.1 V$, $V^\top V = I_6$), swing feedforward, VMC stance forces, and the nullspace damper $\tau_{\text{null}} = (I_{12} - V V^\top)(-120(q_{12} - q_{12,\text{des}}) - 4\dot{q}_{12})$. Because $I_{12}-VV^\top$ is orthogonal to $V$, the learned compensator and nullspace impedance never fight each other ($\Pi_{\ker(T_{\text{alloc}}^\top)} T_{\text{alloc}} g \equiv 0_{12}$), while HAL safety interlocks clip all 12 motor torques to $\pm 23.7\,\text{Nm}$ and project parameters onto $\|\theta_k\|_2 \le 20.0$.

---

## Part III — Implementation, Benchmarks & Extensibility

### Q10. What are the exact compute, Big-O complexity, memory, and CPU latency budgets?

All latency benchmarks run on a single thread of an **`Intel Core i9-13900H`** in pure Python + NumPy (OpenBLAS64, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`) with **$n=12$, $m=6$, $p=70$, $N_B=32$** and `compute_diagnostics=False` (deployment fast path)—no GPU, no online QP solver, and no autograd framework:

| Controller / Component | Big-O Complexity | Deploy Median (P99 / Max) | >10 ms Misses (of 1,900) |
| --- | --- | :---: | :---: |
| **Mode 1 (Chain-Rule)** | $O(N_B m n p) + O(p^2)$ | **`1.35 ms`** (`3.79 ms` / `6.74 ms`) | **`0 / 1,900`** |
| **Mode 2 (Secant + Kin. Floor)** | $O(p)$ secant + kin. filter | **`1.21 ms`** (`2.06 ms` / `7.09 ms`) | **`0 / 1,900`** |
| **Mode 3 (Frobenius Surrogate)** | Skips 2nd power iteration | **`1.23 ms`** (`2.17 ms` / **`4.45 ms`**) | **`0 / 1,900`** |
| Fixed-Dist. GGN ($\mathcal{B}_k$) | $O(N_B m p^2)$ | `1.07 ms` (`2.94 ms` / `5.02 ms`) | `0 / 1,900` |
| Online Adam ($\mathcal{B}_k$) | $O(N_B m p)$ | `0.96 ms` (`5.72 ms` / `11.18 ms`) | `1 / 1,900` (OS spike) |
| Forgetting-Factor RLS | $O(m p^2)$ Woodbury | `0.28 ms` (`0.87 ms` / `1.37 ms`) | `0 / 1,900` |

All three proposed modes stay strictly within the `10.0 ms` budget of a `100 Hz` outer control loop (`0/1900` deadline misses). Enabling full offline diagnostic telemetry (`compute_diagnostics=True`) adds $O(p^3)$ eigendecompositions (Mode 1 max `12.27 ms`, `1/1900`; RLS max `16.22 ms`, `9/1900`). Porting the fixed-size `12x70` / `70x70` matrix math to C++/Eigen targets sub-millisecond embedded execution.

---

### Q11. How do I reproduce the benchmarks, ablation tables, tests, and interactive 3-way video player?

1. **Install & run the 18 automated verification tests (`~25 s`):**
   ```bash
   pip install -e ".[dev]"
   pytest
   ```
   Verifies exact analytic MLP Jacobians, stratified buffer regime preservation, `compute_diagnostics=False` parity, Online Adam & Forgetting-Factor RLS updates, Mode 1–3 spectral tracking, Action Error monotonicity, period-doubling bifurcation past $\eta_c = 2.0$, one-step barycentric collapse, nonsymmetric spectrum margins, and ROS 2 bridge delay/safety clamps (`18/18` passing).

2. **Quickstart single-command rollout (`~20 s` CPU, read-only with respect to `results/` & `paper/`):**
   ```bash
   python examples/quickstart_closed_loop.py --method mode3 --plot mode3.png
   python examples/quickstart_closed_loop.py --method mode2 --viewer --realtime
   python examples/inspect_go2_model.py --render go2.png --mismatch
   ```

3. **Regenerate all paper tables, figures, stress tests, and verification JSONs:**
   ```bash
   python experiments/run_mujoco_comprehensive_benchmark.py --skip-cache
   python experiments/run_comprehensive_empirical_validation.py
   python experiments/run_mode2_slip_ablation.py
   python experiments/run_deepening_stress_tests.py --skip-cache
   python experiments/export_paper_artifacts.py
   python scripts/verify_reviewer_points.py
   ```

4. **Generate the synchronized 3-way comparative MuJoCo video + telemetry player:**
   Run `python scripts/generate_experiment_movie.py` (after `pip install -e ".[video]"`) to render the 3-way MP4 and open the generated interactive HTML5 telemetry player in any browser.

---

### Q12. Is this locked to the Unitree Go2, or can I wrap it around my own robot or certified controller?

**No—it is completely platform-agnostic by design.** `SlowJacobianLearner` communicates exclusively through the minimal [`AbstractPlant`](src/plants/abstract_plant.py) interface:
- `reset()`, `step(x, u)`
- `compute_base_control(x, x_ref)` — your existing certified PD/impedance/flight/MPC baseline $u^{\text{base}}$
- `compute_residual_error(x, x_next, u, x_ref)`
- `get_regime_label(x)` — e.g., gait strata, hover/cruise modes, contact/free-space phases
- `get_reference(k)`
- `get_nominal_jacobians(x, u)` — optional (`None` runs Jacobian-free Mode 2)

Because the compensator runs strictly as an additive residual wrapper $u_k = u_k^{\text{base}} - g(x_k, \theta_k)$ with $\|\theta_k\|_2 \le 20$ parameter projection and orthogonal nullspace separation, any supervisory monitor can freeze adaptation (`adapt_enabled=False`) or decay $g \to 0$ cleanly without disturbing $u^{\text{base}}$.

---

### Q13. What are the current limitations and the roadmap to physical hardware deployment?

In line with `paper/main.tex` (Section 7), we emphasize four transparent boundaries:
1. **Adiabatic stability proxy vs. formal proof:** Assumption 1 idealizes hybrid contact dynamics (established for smooth noisy loops in `arXiv:2611.15649`), so $\delta_c$ acts as an empirically validated adiabatic curvature scale (matching the unsymmetrized linear threshold within `1.15%` median / `8.82%` max across 1,900 Phase-3 steps) and Mode 3's $\kappa_{\text{norm}}=0.42$ is a simulator-calibrated surrogate rather than a certified hybrid bound.
2. **Mode 2 secant inactivity:** Across relinearized (`2.3%`), raw-replay (`0.7%`), and live-gradient (`0.5%`) sources, raw scalar two-point secants remain mostly non-positive and never exceed the `0.65` clamp—leaving Mode 2 governed by its step-modulated kinematic floor $\Delta\lambda_k^{\text{kin}}$. Filtered multi-step curvature estimators beyond scalar two-point secants are future work.
3. **Simulation-only validation & actuator saturation:** All results run in 500 Hz MuJoCo and deterministic ROS 2 loopback emulation omitting actuator dynamics, bandwidth/thermal limits, and transport latency (`enable_delay_compensation=False` in benchmarks). Across the pre-registered $N=50$ DR suite (`46` Phase-3-reachable; 4 yielding seeds fall in frozen Phase 2), virtually all Phase-3 falls occur on rigid terrain under the conservative $\pm 23.7\,\text{Nm}$ torque cap, and survival differences among strong adaptive baselines (`33–37/50`) are not statistically significant.
4. **Physical hardware roadmap:** Deploying onto a physical Unitree Go2 Edu will combine native knee torque limits, a 12-DOF friction-cone torque allocator, activated delay compensation over CycloneDDS, and saltation-aware contact sensitivity.

---

## Part IV — The Lippi, Satler & Galatolo Research Program & Citability

### Research Lineage Flowchart

```mermaid
flowchart LR
    DEC["Lippi & Mergner 2017 (DEC Posture) | Lippi 2018 (Closed-Loop Predictor, RAS)"] --> AE["Lippi ICINCO 2026 | Action Error & Taxonomy | arXiv:2610.22084"]
    GAIT["Lippi et al. ICINCO 2021 | Gait-Phase Neural Control"] --> R27
    STO22["Galatolo 2022 (CMP) | Self-Consistent Transfer Operators"] --> STO26["Galatolo & Lippi 2026 | Effective Slow Jacobian & Barycentric STO | arXiv:2611.15649"]
    AE --> STO26
    STO26 --> R27["Lippi, Satler & Galatolo ROBOVIS 2027 (This Work) | Single-Trajectory Surrogates & Stratified Replay | 18-DOF Go2 MuJoCo"]
```

### Chronological Bibliography & Companion Repositories

| Year | Authors | Work & Core Contribution | Links (DOI / arXiv / Code / Zenodo) |
| :---: | --- | --- | --- |
| **2017** | **V. Lippi** & T. Mergner | *Human-derived disturbance estimation and compensation (DEC) method lends itself to a modular sensorimotor control in a humanoid robot*, *Frontiers in Neurorobotics*, 11:49 — Modular human-inspired balance architecture. | [DOI `10.3389/fnbot.2017.00049`](https://doi.org/10.3389/fnbot.2017.00049) |
| **2018** | **V. Lippi** | *Prediction in the Context of a Human-Inspired Posture Control Model*, *Robotics and Autonomous Systems*, 107:63–70 — Identifies closed-loop feedback correlation between state, inputs, and noise during online humanoid prediction. | [DOI `10.1016/j.robot.2018.05.012`](https://doi.org/10.1016/j.robot.2018.05.012) |
| **2021** | **V. Lippi**, C. Camardella, A. Filippeschi & F. Porcini | *Identification of Gait Phases with Neural Networks for Smooth Transparent Control of a Lower Limb Exoskeleton*, *Proc. 18th ICINCO*, pp. 171–178 — Gait-regime neural identification for smooth switching. | [DOI `10.5220/0010554401710178`](https://doi.org/10.5220/0010554401710178) |
| **2022** | **S. Galatolo** | *Self-Consistent Transfer Operators: Invariant Measures, Convergence to Equilibrium, Linear Response and Control of the Statistical Properties*, *Communications in Mathematical Physics*, 395(2):715–772 — Rigorous ergodic & linear-response theory for measure-dependent transfer operators. | [DOI `10.1007/s00220-022-04444-4`](https://doi.org/10.1007/s00220-022-04444-4) |
| **2026** | **V. Lippi** | *Learning Changes the World and Then What Was Learned Has Changed: Training and Deploying Neural Networks in the Control Loop*, *Proc. 23rd ICINCO*, Vol. 1, pp. 15–26 — Formalizes Identification Error, **Action Error**, and Tracking Error. | [DOI `10.5220/0015198100004979`](https://doi.org/10.5220/0015198100004979) · [`arXiv:2610.22084`](https://arxiv.org/abs/2610.22084) · [GitHub `Action-Error`](https://github.com/VittorioFreiburg/Action-Error) · [Zenodo `10.5281/zenodo.22774300`](https://doi.org/10.5281/zenodo.22774300) |
| **2026** | **S. Galatolo** & **V. Lippi** | *Autonomous Neural Adaptive Control as a Self-Consistent Transfer Operator*, `arXiv:2611.15649` — Derives the **Effective Slow Jacobian** $\mathcal{J}_* = H_* + C_* R_* B_*$, barycentric monokinetic reduction, and Ulam solvers. | [`arXiv:2611.15649`](https://arxiv.org/abs/2611.15649) · [DOI `10.48550/arXiv.2611.15649`](https://doi.org/10.48550/arXiv.2611.15649) · [GitHub `sto-adaptive-control`](https://github.com/VittorioFreiburg/sto-adaptive-control) · [Zenodo `10.5281/zenodo.24112629`](https://doi.org/10.5281/zenodo.24112629) |
| **2027** | **V. Lippi**, **M. Satler** & **S. Galatolo** | *From Distributional Operators to Single-Trajectory Simulated Quadruped Control: Online Slow-Jacobian Surrogates and Stratified Experience Replay*, *Proc. 7th ROBOVIS* (Springer CCIS) — **This repository.** | [GitHub `go2-slow-jacobian-adaptive-control`](https://github.com/VittorioFreiburg/go2-slow-jacobian-adaptive-control) · [Code Zenodo `10.5281/zenodo.25455164`](https://doi.org/10.5281/zenodo.25455164) · [Paper Zenodo `10.5281/zenodo.25455051`](https://doi.org/10.5281/zenodo.25455051) · [Slides `10.5281/zenodo.25455094`](https://doi.org/10.5281/zenodo.25455094) · [S1](https://doi.org/10.5281/zenodo.25455102) / [S2](https://doi.org/10.5281/zenodo.25455104) / [S3](https://doi.org/10.5281/zenodo.25455109) · [Videos `10.5281/zenodo.25455128`](https://doi.org/10.5281/zenodo.25455128) |

**Author Identifiers:**
- **Vittorio Lippi** (Calejo Hybrid Intelligence AB, Tärnaby, Sweden): [ORCID `0000-0001-5520-8974`](https://orcid.org/0000-0001-5520-8974) · [`vittorio.lippi@calejo.ai`](mailto:vittorio.lippi@calejo.ai) · [`@VittorioFreiburg`](https://github.com/VittorioFreiburg)
- **Massimo Satler** (Institute of Mechanical Intelligence, Scuola Superiore Sant'Anna, Pisa, Italy): [ORCID `0000-0001-6731-3114`](https://orcid.org/0000-0001-6731-3114) · [`massimo.satler@santannapisa.it`](mailto:massimo.satler@santannapisa.it)
- **Stefano Galatolo** (Dipartimento di Matematica, Università di Pisa, Italy): [ORCID `0000-0003-3934-5412`](https://orcid.org/0000-0003-3934-5412) · [`stefano.galatolo@unipi.it`](mailto:stefano.galatolo@unipi.it)

### Consolidated BibTeX for Citing This Research Program

```bibtex
@inproceedings{lippi2027slowjacobian,
  title     = {From Distributional Operators to Single-Trajectory Simulated Quadruped Control: Online Slow-Jacobian Surrogates and Stratified Experience Replay},
  author    = {Lippi, Vittorio and Satler, Massimo and Galatolo, Stefano},
  booktitle = {Proceedings of the 7th International Conference on Robotics, Computer Vision and Intelligent Systems (ROBOVIS 2027), Communications in Computer and Information Science (CCIS)},
  publisher = {Springer},
  year      = {2027}
}

@article{galatolo2026barycentric,
  title         = {Autonomous Neural Adaptive Control as a Self-Consistent Transfer Operator},
  author        = {Galatolo, Stefano and Lippi, Vittorio},
  journal       = {arXiv preprint arXiv:2611.15649},
  year          = {2026},
  eprint        = {2611.15649},
  archiveprefix = {arXiv},
  doi           = {10.48550/arXiv.2611.15649}
}

@inproceedings{lippi2026icinco,
  title     = {Learning Changes the World and Then What Was Learned Has Changed: Training and Deploying Neural Networks in the Control Loop},
  author    = {Lippi, Vittorio},
  booktitle = {Proceedings of the 23rd International Conference on Informatics in Control, Automation and Robotics (ICINCO)},
  volume    = {1},
  pages     = {15--26},
  publisher = {SCITEPRESS},
  year      = {2026},
  doi       = {10.5220/0015198100004979}
}

@article{galatolo2022sto,
  title   = {Self-Consistent Transfer Operators: Invariant Measures, Convergence to Equilibrium, Linear Response and Control of the Statistical Properties},
  author  = {Galatolo, Stefano},
  journal = {Communications in Mathematical Physics},
  volume  = {395},
  number  = {2},
  pages   = {715--772},
  year    = {2022},
  doi     = {10.1007/s00220-022-04444-4}
}
```
