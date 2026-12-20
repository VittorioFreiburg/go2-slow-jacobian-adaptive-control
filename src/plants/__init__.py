"""
Plant-agnostic interface (`AbstractPlant`) and 18-DOF MuJoCo rigid-body simulation
(`UnitreeGo2MuJoCoPlant`, 256-robot `UnitreeGo2MuJoCoEnsemble`) for the Unitree Go2 Edu
quadruped (Lippi & Galatolo, ROBOVIS 2027).
"""

from .abstract_plant import AbstractPlant
from .unitree_go2_mujoco import (
    UnitreeGo2Config,
    UnitreeGo2MuJoCoPlant,
    UnitreeGo2MuJoCoEnsemble,
    ensure_go2_mjcf_asset,
    quat_to_rpy,
)

# Unified Hardware Abstraction Layer aliases
UnitreeGo2RealPlant = UnitreeGo2MuJoCoPlant
UnitreeGo2Plant = UnitreeGo2MuJoCoPlant

__all__ = [
    "AbstractPlant",
    "UnitreeGo2Config",
    "UnitreeGo2Plant",
    "UnitreeGo2MuJoCoPlant",
    "UnitreeGo2MuJoCoEnsemble",
    "UnitreeGo2RealPlant",
    "ensure_go2_mjcf_asset",
    "quat_to_rpy",
]
