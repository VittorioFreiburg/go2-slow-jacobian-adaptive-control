"""
AbstractPlant: Plant-agnostic interface for discrete-time robotic systems
operating under online neural adaptive control.

System form:
    x_{k+1} = f(x_k, u_k) + w_k,   x_k in R^n, u_k in R^m
    u_k = u_base(x_k, x_ref_k) - g(x_k, theta_k),   theta_k in R^p

Design Pattern:
    Decouples `SlowJacobianLearner` (Modes 1, 2, and 3) from any specific robot
    or physics engine (MuJoCo, ROS 2 hardware, UAVs, manipulators). Returning
    `None` from `get_nominal_jacobians` exercises Jacobian-free Mode 2.

Paper Reference:
    V. Lippi & S. Galatolo (ROBOVIS 2027), Section 2 & Section 5; connects to
    Action Error formulation in V. Lippi (ICINCO 2026), DOI: 10.5220/0015198100004979
    (arXiv:2610.22084) and STO framework in S. Galatolo & V. Lippi (2026),
    arXiv:2611.15649.
"""

from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple
import numpy as np


class AbstractPlant(ABC):
    """
    Abstract base class for discrete-time controlled dynamical systems.

    Any robotic system implementing this interface can be paired with
    `SlowJacobianLearner` without modifying the learner or surrogate estimation
    algorithms (Lippi & Galatolo, ROBOVIS 2027, Section 2 & Section 5).
    """

    def __init__(self, state_dim: int, control_dim: int, dt: float, num_regimes: int = 4):
        """
        Args:
            state_dim: Dimension n of the state vector x_k in R^n.
            control_dim: Dimension m of the control input u_k in R^m.
            dt: Discrete sampling period (seconds).
            num_regimes: Number of kinematic/dynamic operating regimes for
                stratified experience replay buffering.
        """
        self.state_dim = state_dim
        self.control_dim = control_dim
        self.dt = dt
        self.num_regimes = num_regimes

    @abstractmethod
    def reset(self, x0: Optional[np.ndarray] = None) -> np.ndarray:
        """Reset plant internal state and return initial state x_0 in R^n."""
        pass

    @abstractmethod
    def step(
        self,
        x: np.ndarray,
        u: np.ndarray,
        w: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Advance the physical plant by one discrete time step:
            x_{k+1} = f(x_k, u_k) + w_k

        Args:
            x: Current state vector x_k in R^n.
            u: Applied control input u_k in R^m.
            w: Optional process noise vector w_k in R^n.

        Returns:
            Next state vector x_{k+1} in R^n.
        """
        pass

    @abstractmethod
    def compute_base_control(self, x: np.ndarray, x_ref: np.ndarray) -> np.ndarray:
        """
        Compute the baseline feedback/feedforward control u_base(x_k, x_ref_k) in R^m.
        """
        pass

    @abstractmethod
    def compute_residual_error(
        self,
        x: np.ndarray,
        x_next: np.ndarray,
        u: np.ndarray,
        x_ref: np.ndarray,
        x_ref_next: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Compute the control-space tracking/prediction residual e_k in R^m
        whose squared norm (1/2)||e_k||^2 drives online adaptation.

        Convention:
            With u_k = u_base(x_k, x_ref_k) - g(x_k, theta_k), the partial
            derivative of e_k with respect to theta_k (at fixed state x_k) is
            J_g(x_k, theta_k) = dg(x_k, theta_k)/dtheta in R^{m x p}, so that
            the fixed-state gradient is g_k = J_g(x_k, theta_k)^T e_k in R^p.
        """
        pass

    def get_nominal_jacobians(
        self, x: np.ndarray, u: np.ndarray
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """
        Optional method for Model-Based (Mode 1) and Frobenius-Norm Bound (Mode 3) surrogates.

        Returns:
            Tuple (df_dx, df_du, du_base_dx, de_dx):
                - df_dx: Nominal state Jacobian df/dx in R^{n x n}
                - df_du: Nominal input Jacobian df/du in R^{n x m}
                - du_base_dx: Baseline controller Jacobian du_base/dx in R^{m x n}
                - de_dx: Residual error state Jacobian de/dx in R^{m x n}
            Returns None if nominal Jacobians are unavailable (triggering Model-Free Mode 2).
        """
        return None

    @abstractmethod
    def get_regime_label(self, x: np.ndarray) -> int:
        """
        Map state x_k in R^n to a discrete operating regime index in {0, ..., num_regimes - 1}
        for regime-stratified experience replay buffering.
        """
        pass

    @abstractmethod
    def get_reference(self, k: int) -> np.ndarray:
        """Return reference state x_ref_k in R^n at discrete step k."""
        pass
