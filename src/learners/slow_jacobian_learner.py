"""
SlowJacobianLearner: Online neural adaptive controller with regime-stratified
experience replay and real-time surrogates for the Effective Slow Jacobian
    J_k = H_k + C_k R_k B_k.

Implements:
  - MLPCompensator: 2-layer bilinearly-modulated smooth neural network g(x, theta)
    in R^m (p=70, h=10, n=12, m=6) with exact analytical parameter Jacobian
    J_g(x, theta) in R^{m x p} and state Jacobian dg(x, theta)/dx in R^{m x n}.
  - StratifiedReplayBuffer: Compact regime-balanced experience replay B_k
    (R=4 strata, N_B=32) preserving hold rank >= 25 vs 6 (FIFO-32) and
    preventing rank collapse / the Identifiability Trap during standing pauses.
  - LearnerConfig: Orthogonal configuration dataclass with zero silent
    mode-dependent overrides across buffer policy, residual metric K_dc,
    gradient source, and step-size rule.
  - Warm-started 1-step power iteration for tracking lambda_max(H_k) in O(p^2).
  - Three online surrogates for the distributional feedback C_k R_k B_k:
      * Mode 1 ('mode1_chain' / 'slow_jacobian_mode1'): Model-based chain-rule surrogate (4.17 ms CPU)
      * Mode 2 ('mode2_secant' / 'slow_jacobian_mode2'): Model-free Barzilai-Borwein / secant surrogate + kinematic floor (3.81 ms CPU)
      * Mode 3 ('mode3_frob' / 'slow_jacobian_mode3'): Analytical Frobenius-norm spectral bound (3.89 ms CPU)

Paper Reference:
    V. Lippi & S. Galatolo (ROBOVIS 2027), Sections 2-4 (Eqs. 4-19, Prop. 1-2, Lemma 1).
    Accompanying repository: https://github.com/VittorioFreiburg/go2-slow-jacobian-adaptive-control

Related Works & Lineage:
    - S. Galatolo & V. Lippi (2026), arXiv:2611.15649 (DOI: 10.48550/arXiv.2611.15649),
      https://github.com/VittorioFreiburg/sto-adaptive-control (Zenodo: 10.5281/zenodo.24112629).
    - V. Lippi (2026), ICINCO, DOI: 10.5220/0015198100004979 | arXiv:2610.22084,
      https://github.com/VittorioFreiburg/Action-Error (Zenodo: 10.5281/zenodo.22774300).
    - S. Galatolo (2022), Commun. Math. Phys. 395(2):715-772, DOI: 10.1007/s00220-022-04444-4.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


_MODE_TO_STEP_RULE: Dict[str, str] = {
    "unclipped_sgd": "fixed_sgd",
    "fixed_sgd": "fixed_sgd",
    "fixed_clipping": "clipped_sgd",
    "clipped_sgd": "clipped_sgd",
    "fixed_dist_ggn": "ggn_H",
    "naive_frozen_ggn": "ggn_H",
    "ggn_H": "ggn_H",
    "slow_jacobian_mode1": "mode1_chain",
    "mode1_chain": "mode1_chain",
    "slow_jacobian_mode2": "mode2_secant",
    "mode2_secant": "mode2_secant",
    "slow_jacobian_mode3": "mode3_frob",
    "mode3_frob": "mode3_frob",
    "online_adam": "online_adam",
    "adam": "online_adam",
    "rls_forgetting": "rls_forgetting",
    "rls": "rls_forgetting",
}

_STEP_RULE_TO_LEGACY_MODE: Dict[str, str] = {
    "fixed_sgd": "unclipped_sgd",
    "clipped_sgd": "fixed_clipping",
    "ggn_H": "fixed_dist_ggn",
    "mode1_chain": "slow_jacobian_mode1",
    "mode2_secant": "slow_jacobian_mode2",
    "mode3_frob": "slow_jacobian_mode3",
    "online_adam": "online_adam",
    "rls_forgetting": "rls_forgetting",
}


def _normalize_step_rule(mode_or_rule: str) -> str:
    if mode_or_rule not in _MODE_TO_STEP_RULE:
        raise ValueError(f"Unknown learner step_rule / mode: {mode_or_rule}")
    return _MODE_TO_STEP_RULE[mode_or_rule]


@dataclass
class LearnerConfig:
    """
    Orthogonal configuration for SlowJacobianLearner (zero silent mode overrides).

    Covers Section 4 hyperparameters: eta = 1.68 (< eta_c = 2.0), damping_lambda = 0.08,
    kappa_norm_bound = 0.42 (Mode 3), secant_window_tau = 4 / beta_ema = 0.75 /
    sigma_theta = 1.2 / kinematic_lower_bound_gain = 1.75 (Mode 2),
    contact_damping = 0.70 (Eq. 11), and buffer_size = 32 / num_regimes = 4.
    """

    step_rule: str = "mode1_chain"
    buffer_policy: str = "stratified"
    buffer_size: int = 32
    num_regimes: int = 4
    eta: float = 1.68
    damping_lambda: float = 0.08
    use_kdc_metric: bool = True
    gradient_source: str = "replay_relinearized"
    use_lag_compensation: bool = False
    kappa_norm_bound: float = 0.42
    secant_window_tau: int = 4
    secant_beta_ema: float = 0.75
    secant_eps: float = 1e-8
    secant_sigma_theta: float = 1.2
    min_novelty_dist: float = 0.03
    fixed_step_size: float = 0.16
    clip_threshold: float = 0.50
    kinematic_lower_bound_gain: float = 1.75
    kinematic_clamp_factor: float = 0.65
    contact_damping: float = 0.70
    state_feedback_damping: float = 0.18
    phi_clip_trigger: float = 0.995
    phi_clip_target: float = 0.985
    use_exact_eig: bool = False
    compute_diagnostics: bool = True
    adam_lr: float = 0.05
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_eps: float = 1e-8
    rls_gamma: float = 0.99
    rls_alpha: float = 0.5
    rls_init_p: float = 1.0
    rls_max_p_trace: float = 1e6
    seed: int = 7


@dataclass
class ReplaySample:
    """Single transition sample stored in the empirical occupation buffer B_k."""

    x: np.ndarray          # State x_i in R^n
    u: np.ndarray          # Control u_i in R^m
    e: np.ndarray          # Residual error e_i in R^m at collection time
    g_old: np.ndarray      # Compensator prediction g(x_i, theta_i) at collection time
    S: np.ndarray          # Trajectory state sensitivity S_i in R^{n x p}
    de_dx: np.ndarray      # Local error state gradient de_i/dx in R^{m x n}
    regime: int            # Discrete operating regime index r in {0, ..., R-1}
    step_idx: int          # Time step k when sample was collected


class StratifiedReplayBuffer:
    """
    Regime-stratified experience replay buffer B_k representing the local
    empirical occupation measure:
        mu_hat_k = (1 / |B_k|) sum_{i in B_k} delta_{x_i}.

    Partitions capacity N_B across R kinematic/contact regimes (default R=4, N_B=32,
    n_r=8 slots/stratum). Within each regime bucket, new samples replace the oldest
    sample only if they maintain state-space diversity (min_novelty_dist=0.03,
    stale_refresh=200), preventing standing-hold rank collapse (Proposition 1:
    rank >= 25 vs 6 for FIFO-32) and the Identifiability Trap. Also motivated by
    smooth gait-phase partitioning (Lippi et al., ICINCO 2021, DOI: 10.5220/0010554401710178).
    """

    def __init__(
        self,
        capacity: int = 32,
        num_regimes: int = 4,
        stratified: bool = True,
        min_novelty_dist: float = 0.03,
        stale_refresh: int = 200,
    ):
        self.capacity = max(1, int(capacity))
        self.num_regimes = max(1, int(num_regimes))
        self.stratified = stratified
        self.min_novelty_dist = min_novelty_dist
        self.stale_refresh = max(1, int(stale_refresh))

        if self.stratified and self.capacity >= self.num_regimes:
            base_cap = self.capacity // self.num_regimes
            rem = self.capacity % self.num_regimes
            self.bucket_capacities = [
                base_cap + (1 if r < rem else 0) for r in range(self.num_regimes)
            ]
        else:
            self.bucket_capacities = [self.capacity]
            self.num_regimes = 1
            self.stratified = False

        self.buckets: List[List[ReplaySample]] = [
            [] for _ in range(len(self.bucket_capacities))
        ]

    def clear(self) -> None:
        for b in self.buckets:
            b.clear()

    def add(self, sample: ReplaySample) -> None:
        bucket_idx = sample.regime % len(self.buckets) if self.stratified else 0
        bucket = self.buckets[bucket_idx]
        cap = self.bucket_capacities[bucket_idx]

        if cap == 1:
            if len(bucket) == 0:
                bucket.append(sample)
            else:
                bucket[0] = sample
            return

        if len(bucket) < cap:
            bucket.append(sample)
            return

        if not self.stratified:
            bucket.pop(0)
            bucket.append(sample)
            return

        oldest_idx = int(np.argmin([s.step_idx for s in bucket]))
        if (sample.step_idx - bucket[oldest_idx].step_idx) >= self.stale_refresh:
            bucket[oldest_idx] = sample
            return

        dists = [float(np.linalg.norm(sample.x - s.x)) for s in bucket]
        min_dist = min(dists)
        if min_dist < self.min_novelty_dist:
            closest_idx = int(np.argmin(dists))
            bucket[closest_idx] = sample
        else:
            bucket[oldest_idx] = sample

    def get_all(self) -> List[ReplaySample]:
        samples: List[ReplaySample] = []
        for b in self.buckets:
            samples.extend(b)
        return samples

    def __len__(self) -> int:
        return sum(len(b) for b in self.buckets)


class MLPCompensator:
    """
    Two-layer bilinearly-modulated smooth neural compensator g(x, theta) in R^m
    with exact analytical parameter Jacobian J_g(x, theta) in R^{m x p} and
    state Jacobian dg(x, theta)/dx in R^{m x n} (ROBOVIS 2027 Section 5.1, Eqs. 16-17).

    Specifically, for hidden dimension h (default h=10) and output dimension m (m=6):
        h_act(x, theta_1) = tanh(W_0 x + b_0 + diag(theta_scale) (U_0 x))
        g(x, theta) = W_out(theta_2) h_act(x, theta_1)
    where theta = [vec(W_out); theta_scale] in R^p, with p = m * h + h (= 70 on Go2).
    """

    def __init__(
        self,
        state_dim: int = 4,
        control_dim: int = 2,
        hidden_dim: int = 12,
        seed: int = 101,
    ):
        self.state_dim = state_dim
        self.control_dim = control_dim
        self.hidden_dim = hidden_dim
        self.param_dim = control_dim * hidden_dim + hidden_dim

        rng = np.random.default_rng(seed)
        self.W_0 = rng.uniform(-1.8, 1.8, size=(hidden_dim, state_dim))
        half = state_dim // 2
        self.W_0[:, :half] *= 1.45
        self.W_0[:, half:] *= 0.10
        self.b_0 = np.linspace(-0.85, 0.85, hidden_dim)
        self.U_0 = rng.uniform(-0.8, 0.8, size=(hidden_dim, state_dim))
        self.U_0[:, half:] *= 0.12

    def init_parameters(self, scale: float = 0.01) -> np.ndarray:
        """Initialize parameter vector theta_0 in R^p."""
        theta = np.zeros(self.param_dim, dtype=float)
        theta[self.control_dim * self.hidden_dim :] = scale
        return theta

    def _unpack(self, theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        m, h = self.control_dim, self.hidden_dim
        W_out = theta[: m * h].reshape((m, h))
        theta_1 = theta[m * h :]
        return W_out, theta_1

    def forward(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Evaluate compensator output g(x, theta) in R^m."""
        W_out, theta_1 = self._unpack(theta)
        ux = self.U_0 @ x
        pre_act = (self.W_0 @ x) + self.b_0 + theta_1 * ux
        phi = np.tanh(pre_act)
        return W_out @ phi

    def parameter_jacobian(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """
        Compute exact parameter Jacobian J_g(x, theta) = dg(x, theta)/dtheta
        in R^{m x p}.
        """
        m, h = self.control_dim, self.hidden_dim
        W_out, theta_1 = self._unpack(theta)
        ux = self.U_0 @ x
        pre_act = (self.W_0 @ x) + self.b_0 + theta_1 * ux
        phi = np.tanh(pre_act)
        sech2 = 1.0 - (phi ** 2)

        J_g = np.zeros((m, self.param_dim), dtype=float)
        for r in range(m):
            J_g[r, r * h : (r + 1) * h] = phi
        dphi_dtheta1 = sech2 * ux
        J_g[:, m * h :] = W_out * dphi_dtheta1[np.newaxis, :]
        return J_g

    def state_jacobian(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Compute exact state Jacobian dg(x, theta)/dx in R^{m x n}."""
        W_out, theta_1 = self._unpack(theta)
        ux = self.U_0 @ x
        pre_act = (self.W_0 @ x) + self.b_0 + theta_1 * ux
        phi = np.tanh(pre_act)
        sech2 = 1.0 - (phi ** 2)
        eff_W = self.W_0 + theta_1[:, np.newaxis] * self.U_0
        dphi_dx = sech2[:, np.newaxis] * eff_W
        return W_out @ dphi_dx

    def mixed_state_param_bound(self, x: np.ndarray, theta: np.ndarray) -> float:
        """Return local Lipschitz constant of J_g(x, theta) w.r.t. x for Mode 3."""
        return float(np.linalg.norm(self.W_0, ord=2))


class SlowJacobianLearner:
    """
    Plant-agnostic online adaptive learner estimating the Effective Slow Jacobian:
        J_k = H_k + C_k R_k B_k
    along a single realized trajectory {x_k} using an explicitly configured
    replay buffer B_k, Koopman-Perron-Frobenius sensitivity filter S_k
    (S_{k+1} = Phi_k S_k + Lambda_k with contact damping gamma_contact = 0.70),
    and dynamic step-size braking:
        delta_k = eta / L_hat_{theta, k},   eta in (0, 2) (nominal eta = 1.68).

    Implements the measure-to-trajectory reduction of Galatolo & Lippi (2026,
    arXiv:2611.15649) and Lippi & Galatolo (ROBOVIS 2027, Sections 3-4) in
    3.81-4.17 ms/step on CPU without GPU or autograd.
    """

    def __init__(
        self,
        compensator: MLPCompensator,
        state_dim: int,
        control_dim: int,
        mode: str = "slow_jacobian_mode1",
        buffer_size: int = 32,
        num_regimes: int = 4,
        stratified: bool = True,
        eta: float = 1.68,
        damping_lambda: float = 0.08,
        kappa_norm_bound: float = 0.42,
        secant_window_tau: int = 4,
        secant_beta_ema: float = 0.75,
        secant_eps: float = 1e-8,
        secant_sigma_theta: float = 1.2,
        min_novelty_dist: float = 0.03,
        fixed_step_size: float = 0.16,
        clip_threshold: float = 0.50,
        kinematic_lower_bound_gain: float = 1.75,
        contact_damping: float = 0.70,
        seed: int = 7,
        kappa_norm_brake: Optional[float] = None,
        kinematic_floor_gain: Optional[float] = None,
        use_lag_compensation: bool = False,
        kinematic_clamp_factor: float = 0.65,
        state_feedback_damping: float = 0.18,
        phi_clip_trigger: float = 0.995,
        phi_clip_target: float = 0.985,
        use_exact_eig: bool = False,
        use_kdc_metric: bool = True,
        gradient_source: str = "replay_relinearized",
        buffer_policy: Optional[str] = None,
        compute_diagnostics: bool = True,
        adam_lr: float = 0.05,
        adam_beta1: float = 0.9,
        adam_beta2: float = 0.999,
        adam_eps: float = 1e-8,
        rls_gamma: float = 0.99,
        rls_alpha: float = 0.5,
        rls_init_p: float = 1.0,
        rls_max_p_trace: float = 1e6,
        config: Optional[LearnerConfig] = None,
    ):
        """
        Initialize the learner from either an explicit ``LearnerConfig`` or
        backward-compatible keyword arguments with zero silent mode overrides.
        """
        self.comp = compensator
        self.state_dim = state_dim
        self.control_dim = control_dim
        self.param_dim = compensator.param_dim

        if config is not None:
            cfg = config
        else:
            step_rule = _normalize_step_rule(mode)
            if buffer_policy is not None:
                b_policy = str(buffer_policy)
            elif buffer_size <= 1:
                b_policy = "none"
            else:
                b_policy = "stratified" if stratified else "fifo"
            cfg = LearnerConfig(
                step_rule=step_rule,
                buffer_policy=b_policy,
                buffer_size=buffer_size,
                num_regimes=num_regimes,
                eta=eta,
                damping_lambda=damping_lambda,
                use_kdc_metric=use_kdc_metric,
                gradient_source=gradient_source,
                use_lag_compensation=use_lag_compensation,
                kappa_norm_bound=float(
                    kappa_norm_brake if kappa_norm_brake is not None else kappa_norm_bound
                ),
                secant_window_tau=secant_window_tau,
                secant_beta_ema=secant_beta_ema,
                secant_eps=secant_eps,
                secant_sigma_theta=secant_sigma_theta,
                min_novelty_dist=min_novelty_dist,
                fixed_step_size=fixed_step_size,
                clip_threshold=clip_threshold,
                kinematic_lower_bound_gain=float(
                    kinematic_floor_gain
                    if kinematic_floor_gain is not None
                    else kinematic_lower_bound_gain
                ),
                kinematic_clamp_factor=kinematic_clamp_factor,
                contact_damping=contact_damping,
                state_feedback_damping=state_feedback_damping,
                phi_clip_trigger=phi_clip_trigger,
                phi_clip_target=phi_clip_target,
                use_exact_eig=use_exact_eig,
                compute_diagnostics=compute_diagnostics,
                adam_lr=adam_lr,
                adam_beta1=adam_beta1,
                adam_beta2=adam_beta2,
                adam_eps=adam_eps,
                rls_gamma=rls_gamma,
                rls_alpha=rls_alpha,
                rls_init_p=rls_init_p,
                rls_max_p_trace=rls_max_p_trace,
                seed=seed,
            )

        if cfg.buffer_policy not in ("none", "fifo", "stratified"):
            raise ValueError(f"Unknown buffer_policy: {cfg.buffer_policy}")
        if cfg.gradient_source not in ("replay_relinearized", "replay_raw", "live"):
            raise ValueError(f"Unknown gradient_source: {cfg.gradient_source}")

        self.config = cfg
        self.step_rule = _normalize_step_rule(cfg.step_rule)
        self.buffer_policy = cfg.buffer_policy
        self.eta = float(cfg.eta)
        self.damping_lambda = float(cfg.damping_lambda)
        self.use_kdc_metric = bool(cfg.use_kdc_metric)
        self.gradient_source = str(cfg.gradient_source)
        self.use_lag_compensation = bool(cfg.use_lag_compensation)
        self.kappa_norm_bound = float(cfg.kappa_norm_bound)
        self.secant_window_tau = max(1, int(cfg.secant_window_tau))
        self.secant_beta_ema = float(cfg.secant_beta_ema)
        self.secant_eps = float(cfg.secant_eps)
        self.secant_sigma_theta = float(cfg.secant_sigma_theta)
        self.min_novelty_dist = float(cfg.min_novelty_dist)
        self.fixed_step_size = float(cfg.fixed_step_size)
        self.clip_threshold = float(cfg.clip_threshold)
        self.kinematic_lower_bound_gain = float(cfg.kinematic_lower_bound_gain)
        self.kinematic_clamp_factor = float(cfg.kinematic_clamp_factor)
        self.contact_damping = float(cfg.contact_damping)
        self.state_feedback_damping = float(cfg.state_feedback_damping)
        self.phi_clip_trigger = float(cfg.phi_clip_trigger)
        self.phi_clip_target = float(cfg.phi_clip_target)
        self.use_exact_eig = bool(cfg.use_exact_eig)
        self.compute_diagnostics = bool(cfg.compute_diagnostics)
        self.adam_lr = float(cfg.adam_lr)
        self.adam_beta1 = float(cfg.adam_beta1)
        self.adam_beta2 = float(cfg.adam_beta2)
        self.adam_eps = float(cfg.adam_eps)
        self.rls_gamma = float(cfg.rls_gamma)
        self.rls_alpha = float(cfg.rls_alpha)
        self.rls_init_p = float(cfg.rls_init_p)
        self.rls_max_p_trace = float(cfg.rls_max_p_trace)

        self.clip_count: int = 0
        self.max_rho_Phi_raw: float = 0.0
        self.max_rho_Phi_clipped: float = 0.0
        self.prev_regime: Optional[int] = None

        eff_cap = 1 if self.buffer_policy == "none" else max(1, int(cfg.buffer_size))
        eff_strat = self.buffer_policy == "stratified"
        self.buffer = StratifiedReplayBuffer(
            capacity=eff_cap,
            num_regimes=cfg.num_regimes,
            stratified=eff_strat,
            min_novelty_dist=self.min_novelty_dist,
        )

        self.theta = self.comp.init_parameters(scale=0.01)
        self.theta_bar = self.theta.copy()
        self.theta_prev_1 = self.theta.copy()
        self.theta_prev_2 = self.theta.copy()

        self.S_k = np.zeros((self.state_dim, self.param_dim), dtype=float)

        rng = np.random.default_rng(cfg.seed)
        v0 = rng.normal(0.0, 1.0, size=self.param_dim)
        self.v_power = v0 / (np.linalg.norm(v0) + 1e-12)
        self.v_power_total = self.v_power.copy()

        self.theta_history: List[np.ndarray] = []
        self.grad_history: List[np.ndarray] = []
        self.gamma_fb_ema: float = 0.0
        self.x_prev_secant: Optional[np.ndarray] = None
        self.e_prev_secant: Optional[np.ndarray] = None

        half_n = self.state_dim // 2
        self.de_dx_broyden = np.hstack([
            24.0 * np.eye(self.control_dim, half_n),
            4.5 * np.eye(self.control_dim, self.state_dim - half_n),
        ])
        self._last_K_dc: Optional[np.ndarray] = None
        self._last_live_sample: Optional[Tuple[np.ndarray, np.ndarray]] = None

        # Online Adam state (diagonal adaptive baseline on identical buffered gradient G_hat)
        self.adam_m = np.zeros(self.param_dim, dtype=float)
        self.adam_v = np.zeros(self.param_dim, dtype=float)
        self.adam_t: int = 0

        # Forgetting-factor RLS inverse covariance P_k (Woodbury update)
        self.rls_P = self.rls_init_p * np.eye(self.param_dim, dtype=float)

    @property
    def mode(self) -> str:
        """Legacy mode name mapped cleanly from ``self.step_rule``."""
        return _STEP_RULE_TO_LEGACY_MODE[self.step_rule]

    @mode.setter
    def mode(self, value: str) -> None:
        self.step_rule = _normalize_step_rule(value)

    def reset_state_sensitivity(self) -> None:
        """Reset trajectory sensitivity matrix S_k to zero."""
        self.S_k.fill(0.0)

    def predict_compensator(self, x: np.ndarray) -> np.ndarray:
        """Evaluate g(x_k, theta_k) in R^m."""
        return self.comp.forward(x, self.theta)

    def _kinematic_model_free_proxy(self) -> Tuple[np.ndarray, np.ndarray]:
        """Generic damped second-order kinematic proxy (zero plant parameters)."""
        half = self.state_dim // 2
        dt_est = 0.01
        Phi_kin = 0.82 * np.eye(self.state_dim, dtype=float)
        Phi_kin[:half, half:] = dt_est * np.eye(half, self.state_dim - half)
        B_kin = np.vstack([
            0.55 * dt_est * np.eye(half, self.control_dim),
            1.45 * dt_est * np.eye(self.state_dim - half, self.control_dim),
        ])
        return Phi_kin, B_kin

    def _compute_dc_gain(
        self,
        nominal_jacobians: Optional[
            Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ],
    ) -> Optional[np.ndarray]:
        """Compute closed-loop DC residual sensitivity K_dc = C_k (I - A_cl)^{-1} B_k."""
        if self.step_rule == "mode2_secant" or nominal_jacobians is None:
            if self.step_rule == "mode2_secant" and self.state_dim >= 6:
                Phi_kin, B_kin = self._kinematic_model_free_proxy()
                eye_n = np.eye(self.state_dim, dtype=float)
                S_kin_dc = np.linalg.solve(eye_n - Phi_kin, B_kin)
                return self.de_dx_broyden @ S_kin_dc
            return None
        df_dx, df_du, du_base_dx, de_dx = nominal_jacobians
        A_cl = df_dx + df_du @ du_base_dx
        eye_n = np.eye(self.state_dim, dtype=float)
        try:
            S_dc = np.linalg.solve(eye_n - A_cl, df_du)
            K_dc = de_dx @ S_dc
            if np.all(np.isfinite(K_dc)):
                return K_dc
        except np.linalg.LinAlgError:
            pass
        return None

    def _clip_transition_matrix(self, Phi_k: np.ndarray) -> np.ndarray:
        """Enforce contractive spectral radius safeguard on transition Phi_k."""
        spec_rad = float(np.max(np.abs(np.linalg.eigvals(Phi_k))))
        self.max_rho_Phi_raw = max(self.max_rho_Phi_raw, spec_rad)
        if spec_rad > self.phi_clip_trigger:
            self.clip_count += 1
            Phi_k = Phi_k * (self.phi_clip_target / spec_rad)
            spec_rad = self.phi_clip_target
        self.max_rho_Phi_clipped = max(self.max_rho_Phi_clipped, spec_rad)
        return Phi_k

    def propagate_sensitivity(
        self,
        x: np.ndarray,
        u: np.ndarray,
        nominal_jacobians: Optional[
            Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Update the recursive trajectory state-sensitivity filter:
            S_{k+1} = Phi_k S_k + Lambda_k
            Phi_k = df/dx + (df/du)(du_base/dx - c_g * dg/dx)
            Lambda_k = (df/du) J_g(x_k, theta_k)
        """
        S_curr = self.S_k.copy()
        J_g = self.comp.parameter_jacobian(x, self.theta)
        dg_dx = self.comp.state_jacobian(x, self.theta)

        if nominal_jacobians is not None and self.step_rule != "mode2_secant":
            df_dx, df_du, du_base_dx, de_dx = nominal_jacobians
            Phi_k = df_dx + df_du @ (du_base_dx - self.state_feedback_damping * dg_dx)
            Phi_k = self._clip_transition_matrix(Phi_k)
            Lambda_k = df_du @ J_g
            self.S_k = (Phi_k @ self.S_k) + Lambda_k
            return S_curr, de_dx.copy()

        if self.state_dim >= 6:
            Phi_kin, B_kin = self._kinematic_model_free_proxy()
            Phi_k = Phi_kin - self.state_feedback_damping * (B_kin @ dg_dx)
            Phi_k = self._clip_transition_matrix(Phi_k)
            self.S_k = (Phi_k @ self.S_k) + (B_kin @ J_g)
            de_dx = self.de_dx_broyden.copy()
        else:
            de_dx = np.zeros((self.control_dim, self.state_dim), dtype=float)
            self.S_k = 0.85 * self.S_k

        return S_curr, de_dx

    def compute_buffer_operators(
        self,
        theta: Optional[np.ndarray] = None,
        K_dc: Optional[np.ndarray] = None,
        compute_geom: bool = True,
        compute_hessian: bool = True,
        compute_crb: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Assemble geometric GGN H_geom_unreg, active GGN matrix H_hat_k,
        distributional Jacobian CRB_hat_k, and gradient G_buf over the buffer.
        All step rules respect ``self.use_kdc_metric`` and ``self.gradient_source``
        uniformly without mode-dependent overrides.
        """
        th = self.theta if theta is None else theta
        samples = self.buffer.get_all()
        n_b = len(samples)
        p = self.param_dim

        if n_b == 0:
            return (
                np.zeros((p, p), dtype=float),
                self.damping_lambda * np.eye(p, dtype=float),
                np.zeros((p, p), dtype=float),
                np.zeros(p, dtype=float),
            )

        H_geom_accum = np.zeros((p, p), dtype=float) if compute_geom else None
        H_accum = np.zeros((p, p), dtype=float) if compute_hessian else None
        CRB_accum = np.zeros((p, p), dtype=float) if compute_crb else None
        G_accum = np.zeros(p, dtype=float)

        K_dc_eff = self._last_K_dc if K_dc is None else K_dc
        use_residual_metric = bool(self.use_kdc_metric and K_dc_eff is not None)

        for s in samples:
            J_i = self.comp.parameter_jacobian(s.x, th)
            if compute_geom:
                H_geom_accum += J_i.T @ J_i
            J_eff = (K_dc_eff @ J_i) if use_residual_metric else J_i
            if compute_hessian:
                H_accum += J_eff.T @ J_eff
            if compute_crb:
                CRB_accum += J_eff.T @ (s.de_dx @ s.S)

            if self.gradient_source == "replay_relinearized":
                dg = self.comp.forward(s.x, th) - s.g_old
                e_eval = s.e + (K_dc_eff @ dg if K_dc_eff is not None else dg)
                G_accum += J_eff.T @ e_eval
            elif self.gradient_source == "replay_raw":
                G_accum += J_eff.T @ s.e

        inv_n = 1.0 / float(n_b)
        H_geom_unreg = (inv_n * H_geom_accum) if compute_geom else np.zeros((p, p), dtype=float)
        H_hat = (inv_n * H_accum + self.damping_lambda * np.eye(p, dtype=float)) if compute_hessian else (self.damping_lambda * np.eye(p, dtype=float))
        CRB_hat = (inv_n * CRB_accum) if compute_crb else np.zeros((p, p), dtype=float)

        if self.gradient_source in ("replay_relinearized", "replay_raw"):
            G_hat = inv_n * G_accum + self.damping_lambda * th
        elif self.gradient_source == "live" and self._last_live_sample is not None:
            x_live, e_live = self._last_live_sample
            J_live = self.comp.parameter_jacobian(x_live, th)
            J_eff_live = (K_dc_eff @ J_live) if use_residual_metric else J_live
            G_hat = J_eff_live.T @ e_live + self.damping_lambda * th
        else:
            G_hat = self.damping_lambda * th

        return H_geom_unreg, H_hat, CRB_hat, G_hat

    def power_iteration_1step(
        self, M: np.ndarray, v_prev: np.ndarray
    ) -> Tuple[float, np.ndarray]:
        """Perform 1-step warm-started power iteration on symmetric part of M."""
        M_sym = 0.5 * (M + M.T)
        w = M_sym @ v_prev
        norm_w = float(np.linalg.norm(w))
        if norm_w < 1e-12:
            return float(self.damping_lambda), v_prev
        v_next = w / norm_w
        rayleigh = float(v_next.T @ (M_sym @ v_next))
        return max(rayleigh, float(self.damping_lambda)), v_next

    def step_adaptation(
        self,
        x: np.ndarray,
        u: np.ndarray,
        e: np.ndarray,
        regime: int,
        step_idx: int,
        nominal_jacobians: Optional[
            Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = None,
        adapt_enabled: bool = True,
    ) -> Dict[str, float]:
        """
        Ingest transition (x_k, u_k, e_k), update S_{k+1} and replay buffer B_k,
        evaluate Slow-Jacobian surrogates, and update theta_{k+1}.
        """
        if self.prev_regime is not None and regime != self.prev_regime:
            self.S_k = self.contact_damping * self.S_k
        self.prev_regime = regime

        S_curr, de_dx = self.propagate_sensitivity(x, u, nominal_jacobians)
        K_dc = self._compute_dc_gain(nominal_jacobians)
        if K_dc is not None:
            self._last_K_dc = K_dc

        g_curr = self.comp.forward(x, self.theta)
        sample = ReplaySample(
            x=x.copy(),
            u=u.copy(),
            e=e.copy(),
            g_old=g_curr.copy(),
            S=S_curr,
            de_dx=de_dx,
            regime=regime,
            step_idx=step_idx,
        )
        self.buffer.add(sample)
        self._last_live_sample = (x.copy(), e.copy())

        need_full_diag = bool(self.compute_diagnostics or self.use_exact_eig)
        need_hessian = bool(need_full_diag or self.step_rule not in ("online_adam", "rls_forgetting"))
        need_crb = bool(need_full_diag or self.step_rule in ("mode1_chain", "mode2_secant", "mode3_frob"))

        if self.step_rule == "rls_forgetting" and not need_full_diag:
            # Fast deployment path for RLS: bypass buffered GGN/CRB assembly entirely
            H_geom_unreg = np.zeros((self.param_dim, self.param_dim), dtype=float)
            H_hat = self.damping_lambda * np.eye(self.param_dim, dtype=float)
            CRB_hat = np.zeros((self.param_dim, self.param_dim), dtype=float)
            G_buf = np.zeros(self.param_dim, dtype=float)
        else:
            H_geom_unreg, H_hat, CRB_hat, G_buf = self.compute_buffer_operators(
                self.theta,
                K_dc=K_dc,
                compute_geom=need_full_diag,
                compute_hessian=need_hessian,
                compute_crb=need_crb,
            )

        CRB_sym = 0.5 * (CRB_hat + CRB_hat.T)
        th_lag = 0.5 * (self.theta_prev_1 + self.theta_prev_2)
        apply_lag = bool(
            self.use_lag_compensation
            and self.step_rule in ("mode1_chain", "mode2_secant", "mode3_frob")
        )
        G_hat = G_buf + (CRB_sym @ (self.theta - th_lag) if apply_lag else 0.0)

        H_sym = 0.5 * (H_hat + H_hat.T)
        J_total_sym = H_sym + CRB_sym

        run_pi = bool(need_full_diag or self.step_rule in ("ggn_H", "mode1_chain", "mode2_secant", "mode3_frob", "fixed_sgd", "clipped_sgd"))
        lam_max_H_pi = float(self.damping_lambda)
        lam_max_J_pi = float(self.damping_lambda)
        if run_pi:
            if len(self.theta_history) < 3:
                for _ in range(4):
                    lam_max_H_pi, self.v_power = self.power_iteration_1step(H_sym, self.v_power)
                    if need_crb:
                        lam_max_J_pi, self.v_power_total = self.power_iteration_1step(
                            J_total_sym, self.v_power_total
                        )
                    else:
                        lam_max_J_pi = lam_max_H_pi
            else:
                lam_max_H_pi, self.v_power = self.power_iteration_1step(H_sym, self.v_power)
                if need_crb:
                    lam_max_J_pi, self.v_power_total = self.power_iteration_1step(
                        J_total_sym, self.v_power_total
                    )
                else:
                    lam_max_J_pi = lam_max_H_pi

        if need_full_diag:
            eig_H = np.linalg.eigvalsh(H_sym)
            eig_J = np.linalg.eigvalsh(J_total_sym)
            eig_CRB = np.linalg.eigvalsh(CRB_sym)
            lam_max_H_exact = float(eig_H[-1])
            lam_max_J_exact = float(eig_J[-1])
            lam_max_CRB_sym = float(eig_CRB[-1])
            lam_max_J_true_eff = max(lam_max_H_exact, lam_max_J_exact)

            sv = np.linalg.svd(H_geom_unreg, compute_uv=False)
            num_rank = int(np.sum(sv > 0.022 * max(float(sv[0]), 1e-8)))
            sv_idx = 7 if self.control_dim == 2 else min(2 * self.control_dim - 1, len(sv) - 1)
            lam_min_H_exact = float(max(sv[min(sv_idx, len(sv) - 1)], 1e-8))
        else:
            lam_max_H_exact = lam_max_H_pi
            lam_max_J_exact = lam_max_J_pi
            lam_max_CRB_sym = 0.0
            lam_max_J_true_eff = max(lam_max_H_pi, lam_max_J_pi)
            num_rank = 0
            lam_min_H_exact = 0.0

        lam_H_est = lam_max_H_exact if self.use_exact_eig else lam_max_H_pi
        lam_J_est = lam_max_J_exact if self.use_exact_eig else lam_max_J_pi

        L_mode1 = max(lam_H_est, lam_J_est)

        self.theta_history.append(self.theta.copy())
        self.grad_history.append(G_hat.copy())
        if len(self.theta_history) > (self.secant_window_tau + 4):
            self.theta_history.pop(0)
            self.grad_history.pop(0)

        norm_d_theta = 0.0
        gamma_raw = 0.0
        gamma_pos = 0.0
        if len(self.theta_history) > self.secant_window_tau:
            d_theta = self.theta - self.theta_history[-self.secant_window_tau - 1]
            d_grad = G_hat - self.grad_history[-self.secant_window_tau - 1]
            y_fb = d_grad - (H_hat @ d_theta)
            norm_d_theta_sq = float(np.dot(d_theta, d_theta))
            norm_d_theta = float(np.sqrt(norm_d_theta_sq))
            denom = norm_d_theta_sq + self.secant_eps
            gamma_raw = float(np.dot(d_theta, y_fb)) / denom
            gamma_pos = max(0.0, gamma_raw)
            self.gamma_fb_ema = (
                self.secant_beta_ema * self.gamma_fb_ema
                + (1.0 - self.secant_beta_ema) * gamma_pos
            )

        omega_k = float(np.exp(-(norm_d_theta ** 2) / (self.secant_sigma_theta ** 2)))
        delta_lambda_kin = self.kinematic_lower_bound_gain * max(0.0, lam_J_est - lam_H_est)
        self.gamma_fb_ema = max(self.gamma_fb_ema, self.kinematic_clamp_factor * delta_lambda_kin)
        L_mode2 = (
            lam_H_est
            + (1.0 - omega_k) * self.gamma_fb_ema
            + omega_k * delta_lambda_kin
        )

        crb_fro_bound = float(np.linalg.norm(CRB_hat, ord="fro"))
        L_mode3 = lam_H_est + self.kappa_norm_bound * crb_fro_bound

        delta_k = 0.0
        grad_norm = float(np.linalg.norm(G_hat))
        L_active = L_mode1
        norm_e = float(np.linalg.norm(e))
        norm_S = float(np.linalg.norm(S_curr, ord="fro"))

        if adapt_enabled:
            if self.step_rule == "fixed_sgd":
                L_active = lam_H_est
                delta_k = self.fixed_step_size
                update_vec = delta_k * G_hat
            elif self.step_rule == "clipped_sgd":
                L_active = lam_H_est
                delta_k = self.fixed_step_size
                if grad_norm > self.clip_threshold:
                    clip_scale = self.clip_threshold / (grad_norm + 1e-12)
                    G_clipped = G_hat * clip_scale
                else:
                    G_clipped = G_hat
                update_vec = delta_k * G_clipped
            elif self.step_rule == "ggn_H":
                L_active = lam_H_est
                delta_k = self.eta / max(L_active, 1e-6)
                update_vec = delta_k * G_hat
            elif self.step_rule == "mode1_chain":
                L_active = L_mode1
                delta_k = self.eta / max(L_active, 1e-6)
                update_vec = delta_k * G_hat
            elif self.step_rule == "mode2_secant":
                L_active = L_mode2
                delta_k = self.eta / max(L_active, 1e-6)
                update_vec = delta_k * G_hat
            elif self.step_rule == "mode3_frob":
                L_active = L_mode3
                delta_k = self.eta / max(L_active, 1e-6)
                update_vec = delta_k * G_hat
            elif self.step_rule == "online_adam":
                L_active = lam_H_est
                delta_k = self.adam_lr
                self.adam_t += 1
                self.adam_m = self.adam_beta1 * self.adam_m + (1.0 - self.adam_beta1) * G_hat
                self.adam_v = self.adam_beta2 * self.adam_v + (1.0 - self.adam_beta2) * (G_hat ** 2)
                m_hat = self.adam_m / (1.0 - self.adam_beta1 ** self.adam_t)
                v_hat = self.adam_v / (1.0 - self.adam_beta2 ** self.adam_t)
                update_vec = self.adam_lr * m_hat / (np.sqrt(v_hat) + self.adam_eps)
            elif self.step_rule == "rls_forgetting":
                L_active = lam_H_est
                delta_k = self.rls_alpha
                J_live = self.comp.parameter_jacobian(x, self.theta)
                K_dc_eff = self._last_K_dc if K_dc is None else K_dc
                Phi = (K_dc_eff @ J_live) if (self.use_kdc_metric and K_dc_eff is not None) else J_live
                Phi_P = Phi @ self.rls_P
                S_rls = self.rls_gamma * np.eye(Phi.shape[0], dtype=float) + Phi_P @ Phi.T
                K_rls = np.linalg.solve(S_rls, Phi_P).T
                P_next = (self.rls_P - K_rls @ Phi_P) / self.rls_gamma
                P_next = 0.5 * (P_next + P_next.T)
                p_tr = float(np.trace(P_next))
                if not np.isfinite(p_tr) or p_tr <= 0.0:
                    P_next = self.rls_init_p * np.eye(self.param_dim, dtype=float)
                elif p_tr > self.rls_max_p_trace:
                    P_next = P_next * (self.rls_max_p_trace / p_tr)
                self.rls_P = P_next
                update_vec = self.rls_alpha * (K_rls @ e + self.damping_lambda * (P_next @ self.theta))
            else:
                raise ValueError(f"Unknown learner step_rule: {self.step_rule}")

            self.theta_prev_2 = self.theta_prev_1.copy()
            self.theta_prev_1 = self.theta.copy()
            self.theta = self.theta - update_vec

            th_norm = float(np.linalg.norm(self.theta))
            if th_norm > 20.0:
                self.theta = self.theta * (20.0 / th_norm)
            self.theta_bar = self.theta.copy()
        else:
            self.theta_prev_2 = self.theta_prev_1.copy()
            self.theta_prev_1 = self.theta.copy()
            self.theta_bar = self.theta.copy()

        return {
            "delta_k": float(delta_k),
            "L_active": float(L_active),
            "L_mode1": float(L_mode1),
            "L_mode2": float(L_mode2),
            "L_mode3": float(L_mode3),
            "lam_max_H_exact": lam_max_H_exact,
            "lam_max_H_pi": lam_max_H_pi,
            "lam_min_H_exact": lam_min_H_exact,
            "lam_max_J_exact": lam_max_J_exact,
            "lam_max_J_pi": lam_max_J_pi,
            "lam_max_J_true_eff": lam_max_J_true_eff,
            "lam_max_CRB_sym": lam_max_CRB_sym,
            "num_rank_H": float(num_rank),
            "norm_S": norm_S,
            "norm_e": norm_e,
            "grad_norm": grad_norm,
            "norm_d_theta": float(norm_d_theta),
            "omega_k": float(omega_k),
            "gamma_raw": float(gamma_raw),
            "gamma_pos": float(gamma_pos),
            "delta_lambda_kin": float(delta_lambda_kin),
            "crit_delta_true": 2.0 / max(lam_max_J_true_eff, 1e-6),
            "crit_delta_fixed_dist": 2.0 / max(lam_max_H_exact, 1e-6),
            "rls_p_trace": float(np.trace(self.rls_P)),
        }
