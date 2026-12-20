"""
Inspect the Unitree Go2 MuJoCo model: kinematic tree, actuators, sensors,
contact settings, and the runtime model edits used by the deployment-mismatch
scenario. Optionally renders an offscreen snapshot with `mujoco.Renderer`.

Paper Reference:
  V. Lippi & S. Galatolo (ROBOVIS 2027), Section 5 & Section 6 (18-DOF Unitree
  Go2 Edu model, +3.8 kg front-left payload, compliant/slippery terrain edits).

Read-only with respect to paper results: it builds a plant, prints model
information, and (only with --render) writes a single PNG to the path given.

Usage:
  python examples/inspect_go2_model.py
  python examples/inspect_go2_model.py --render go2_snapshot.png --mismatch
"""

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.plants.unitree_go2_mujoco import UnitreeGo2MuJoCoPlant


def name(model: mujoco.MjModel, obj: mujoco.mjtObj, i: int) -> str:
    return mujoco.mj_id2name(model, obj, i) or f"<{i}>"


def print_model_summary(model: mujoco.MjModel) -> None:
    integrators = {int(v): k for k, v in mujoco.mjtIntegrator.__members__.items()}
    cones = {int(v): k for k, v in mujoco.mjtCone.__members__.items()}
    print("=" * 72)
    print("MuJoCo model summary")
    print("=" * 72)
    print(f"nq = {model.nq} (7 free-joint + 12 hinge), nv = {model.nv}, nu = {model.nu}")
    print(f"bodies = {model.nbody}, geoms = {model.ngeom}, sensors = {model.nsensor}")
    print(f"timestep = {model.opt.timestep} s, integrator = {integrators.get(int(model.opt.integrator))}, "
          f"cone = {cones.get(int(model.opt.cone))}, impratio = {model.opt.impratio}")

    print("\nBodies (mass [kg]):")
    for b in range(1, model.nbody):
        depth, p = 0, b
        while model.body_parentid[p] != 0:
            depth, p = depth + 1, model.body_parentid[p]
        print(f"  {'  ' * depth}{name(model, mujoco.mjtObj.mjOBJ_BODY, b):22s} {model.body_mass[b]:8.4f}")
    print(f"  total mass (mj_getTotalmass): {mujoco.mj_getTotalmass(model):.3f} kg")

    print("\nActuators (joint, ctrlrange [Nm]):")
    for a in range(model.nu):
        j = model.actuator_trnid[a, 0]
        lo, hi = model.actuator_ctrlrange[a]
        print(f"  {name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a):14s} -> "
              f"{name(model, mujoco.mjtObj.mjOBJ_JOINT, j):7s} [{lo:+.1f}, {hi:+.1f}]")

    print("\nSensors (sensordata slice):")
    for s in range(model.nsensor):
        adr, dim = model.sensor_adr[s], model.sensor_dim[s]
        print(f"  {name(model, mujoco.mjtObj.mjOBJ_SENSOR, s):12s} [{adr}:{adr + dim}]")


def print_contact_params(plant: UnitreeGo2MuJoCoPlant, label: str) -> None:
    m = plant.model
    fl = plant.foot_geom_ids[0]
    print(f"\n[{label}] payload mass = {m.body_mass[plant.payload_body_id]:.3f} kg, "
          f"total = {plant.get_total_mass():.3f} kg")
    print(f"[{label}] floor friction = {np.round(m.geom_friction[plant.floor_geom_id], 4).tolist()}, "
          f"solref = {np.round(m.geom_solref[plant.floor_geom_id], 4).tolist()}")
    print(f"[{label}] FL foot friction = {np.round(m.geom_friction[fl], 4).tolist()}, "
          f"solref = {np.round(m.geom_solref[fl], 4).tolist()}")


def render_snapshot(plant: UnitreeGo2MuJoCoPlant, path: Path, width: int, height: int) -> None:
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = 1.4, -18.0, 135.0
    cam.lookat[:] = [0.05, 0.0, 0.22]
    with mujoco.Renderer(plant.model, height=height, width=width) as renderer:
        renderer.update_scene(plant.data, camera=cam)
        pixels = renderer.render()
    import matplotlib.pyplot as plt  # matplotlib is a core dependency; avoids needing Pillow

    path.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(path, pixels)
    print(f"\nSaved offscreen render ({width}x{height}) to {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--render", type=Path, default=None, help="write an offscreen PNG snapshot")
    ap.add_argument("--mismatch", action="store_true", help="render with the payload/terrain mismatch active")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=640)
    args = ap.parse_args()

    plant = UnitreeGo2MuJoCoPlant(seed=42)
    print_model_summary(plant.model)

    # The deployment-mismatch scenario edits MjModel fields in place (no recompilation).
    print_contact_params(plant, "nominal ")
    plant.set_deployment_mismatch(True)
    print_contact_params(plant, "mismatch")
    plant.set_deployment_mismatch(args.mismatch)

    if args.render is not None:
        plant.reset()  # settle the robot on the floor before rendering
        render_snapshot(plant, args.render, args.width, args.height)


if __name__ == "__main__":
    main()
