"""
Unitree Go2 Slow-Jacobian Neural Adaptive Control.

Real-Time Single-Trajectory Neural Adaptive Control with Online Slow-Jacobian
Surrogates and Regime-Stratified Experience Replay.

Paper Reference:
    V. Lippi and S. Galatolo, "From Distributional Operators to Single-Trajectory
    Simulated Quadruped Control: Online Slow-Jacobian Surrogates and Stratified
    Experience Replay," Proc. 7th International Conference on Robotics, Computer
    Vision and Intelligent Systems (ROBOVIS 2027).
    Authors: Vittorio Lippi (ORCID: 0000-0001-5520-8974, Calejo Hybrid
    Intelligence AB) & Stefano Galatolo (ORCID: 0000-0003-3934-5412,
    Universita di Pisa).

Related Works & Lineage:
    - S. Galatolo (2022), Commun. Math. Phys. 395(2):715-772,
      DOI: 10.1007/s00220-022-04444-4 (Self-Consistent Transfer Operators).
    - V. Lippi (2026), Proc. ICINCO 2026, Vol. 1, pp. 15-26,
      DOI: 10.5220/0015198100004979 | arXiv:2610.22084 |
      Code: https://github.com/VittorioFreiburg/Action-Error
      (Zenodo DOI: 10.5281/zenodo.22774300).
    - S. Galatolo & V. Lippi (2026), "Autonomous Neural Adaptive Control as a
      Self-Consistent Transfer Operator," arXiv:2611.15649,
      DOI: 10.48550/arXiv.2611.15649 |
      Code: https://github.com/VittorioFreiburg/sto-adaptive-control
      (Zenodo DOI: 10.5281/zenodo.24112629).

Keywords:
    Self-Consistent Transfer Operators, Effective Slow Jacobian, Action Error,
    Neural Adaptive Control, Stratified Experience Replay, Koopman-Perron-Frobenius
    Duality, Barzilai-Borwein Secant, Frobenius Norm Bound, Unitree Go2, MuJoCo, ROS 2.
"""

__version__ = "1.0.0"
