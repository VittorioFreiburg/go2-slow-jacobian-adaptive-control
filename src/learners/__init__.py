"""
Learner module implementing the Regime-Stratified Replay Buffer (B_k),
Bilinearly-Modulated Neural Compensator (g(x, theta), p=70), Recursive
Koopman-Perron-Frobenius Trajectory-Sensitivity Filter (S_k), and three
Online Slow-Jacobian Curvature Surrogates (Modes 1, 2, and 3).

Paper Reference:
    Sections 3-5 of V. Lippi & S. Galatolo (ROBOVIS 2027), "From Distributional
    Operators to Single-Trajectory Simulated Quadruped Control: Online
    Slow-Jacobian Surrogates and Stratified Experience Replay."
    See also Galatolo & Lippi (2026), arXiv:2611.15649 (STO Effective Slow
    Jacobian J_* = H_* + C_* R_* B_*), and Lippi (ICINCO 2026), arXiv:2610.22084
    (Action Error & Fixed Clipping baseline).
"""

from .slow_jacobian_learner import (
    LearnerConfig,
    MLPCompensator,
    ReplaySample,
    StratifiedReplayBuffer,
    SlowJacobianLearner,
)

__all__ = [
    "LearnerConfig",
    "MLPCompensator",
    "ReplaySample",
    "StratifiedReplayBuffer",
    "SlowJacobianLearner",
]
