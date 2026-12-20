"""
ROS 2 Hardware Abstraction Layer (HAL) bridge for the Unitree Go2 Edu.

`UnitreeGo2ROS2Bridge` implements `AbstractPlant` on top of any backing plant
(by default the MuJoCo `UnitreeGo2MuJoCoPlant`). All experiments in this
repository run it in MuJoCo-backed loopback mode ("ROS 2 HAL emulation");
live `rclpy` publishing is enabled automatically only when ROS 2 is running.

Paper Reference:
    Section 5.2 & Section 6.1 of V. Lippi & S. Galatolo (ROBOVIS 2027);
    implements `/lowstate` and `/lowcmd` serialization, alpha velocity filtering,
    safety torque clipping (+/- 23.7 Nm), and optional FOH delay compensation.

Note on naming: `UnitreeGo2RealPlant` exported here is an alias of
`UnitreeGo2ROS2Bridge`, whereas `src.plants.UnitreeGo2RealPlant` is an alias of
the raw `UnitreeGo2MuJoCoPlant`. Both expose the same `AbstractPlant` interface.
"""

from .go2_ros2_bridge import (
    UnitreeGo2ROS2Bridge,
    UnitreeGo2RealPlant,
    ROS2BridgeConfig,
)

__all__ = [
    "UnitreeGo2ROS2Bridge",
    "UnitreeGo2RealPlant",
    "ROS2BridgeConfig",
]
