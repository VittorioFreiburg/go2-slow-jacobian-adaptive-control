# ROBOVIS 2027 Additional Material (Companion Papers S1–S3)

**Main Conference Paper:**  
*From Distributional Operators to Single-Trajectory Simulated Quadruped Control: Online Slow-Jacobian Surrogates and Stratified Experience Replay*  
**Authors:** Vittorio Lippi (ORCID: [`0000-0001-5520-8974`](https://orcid.org/0000-0001-5520-8974)), Massimo Satler (ORCID: [`0000-0001-6731-3114`](https://orcid.org/0000-0001-6731-3114)), Stefano Galatolo (ORCID: [`0000-0003-3934-5412`](https://orcid.org/0000-0003-3934-5412))  
**Venue:** Proceedings of the 7th International Conference on Robotics, Computer Vision and Intelligent Systems (ROBOVIS 2027), *Communications in Computer and Information Science* (CCIS), Springer  
**Code Repository:** [github.com/VittorioFreiburg/go2-slow-jacobian-adaptive-control](https://github.com/VittorioFreiburg/go2-slow-jacobian-adaptive-control)

These three compiled PDFs provide **65 pages** of extended proofs, simulation specifications, pre-registered $N=50$ domain-randomization matrices, external-baseline sweeps, latency distributions, and empirical audits accompanying the 20-page conference manuscript:

| Paper | Title & Scope | Length | PDF |
| :--- | :--- | :---: | :--- |
| **S1** | **Theoretical Foundations:** $L^1$ Doeblin–Fortet minorization and resolvent existence, `[D]/[A]/[H]` surrogate taxonomy, barycentric STO reduction ($N_{\text{env}}=256$), Koopman–Perron–Frobenius duality proof (Lemma 1) and five roles of $S_k$, ZOH Lyapunov margin ($\kappa_P = 48.51$), Propositions 1–2, non-normal spectral audit, non-Markovian lifting analysis, and analytical comparisons with Online Adam, Forgetting-Factor RLS windup, Concurrent Learning, and hybrid-contact saltation matrices. | 33 pp. | [`S1_theoretical_foundations.pdf`](S1_theoretical_foundations.pdf) |
| **S2** | **System Architecture & Reproducibility:** Complete 18-DOF Unitree Go2 MJCF specification ($n_q=19, n_v=18, n_u=12$), runtime `MjModel` edits, `mj_rne` nominal twin, synergy basis $V \in \mathbb{R}^{12 \times 6}$, 500 Hz VMC + nullspace allocation, bilinear MLP ($p=70$), `online_adam` / `rls_forgetting` / `compute_diagnostics=False` fast path, ROS 2 loopback HAL, complete pre-registered 50-seed DR roster, sim-to-real hardware-transfer engineering, and CLI reproduction guide. | 11 pp. | [`S2_system_and_reproducibility.pdf`](S2_system_and_reproducibility.pdf) |
| **S3** | **Extended Empirical Compendium:** Canonical nominal benchmark, 9-point $\eta \in [0.50, 3.00]$ bifurcation sweep ($\ge 1.5\times$ observed gain margin), strong-coupling stress regimes, Online Adam & Forgetting-Factor RLS tuning sweeps + RLS hold covariance-windup audit, full $N=50$ DR compendium (per-terrain Clopper–Pearson CIs, bootstrap CIs, pairwise McNemar & Wilcoxon $p$-value matrices, 50-seed outcome matrix), E2 deployment vs. telemetry latency CDF, and Mode 2 live-gradient vs. raw/relinearized secant diagnostic. | 21 pp. | [`S3_empirical_compendium.pdf`](S3_empirical_compendium.pdf) |
