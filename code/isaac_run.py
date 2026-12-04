"""Drive a simulated robot in NVIDIA Isaac Sim using the trained networks.

At each control step PhysX ray casts stand in for the 24 ultrasound sensors,
the network picks one of the 4 actions, and the robot pose is updated.

    python isaac_run.py                  # no window, tests the 2, 4 and 24 sensor networks
    python isaac_run.py --gui --sensors 4
    python isaac_run.py --shots          # also save pictures of the Isaac Sim scene
"""
import argparse
import math
import time

parser = argparse.ArgumentParser()
parser.add_argument("--gui", action="store_true", help="open the Isaac Sim window")
parser.add_argument("--sensors", type=int, nargs="+", default=[2, 4, 24], choices=[2, 4, 24])
parser.add_argument("--seconds", type=float, default=180.0, help="simulated driving time per network")
parser.add_argument("--shots", action="store_true", help="save rendered pictures of the scene")
args = parser.parse_args()

from isaacsim import SimulationApp  # must be created before any omni / pxr import

app = SimulationApp({"headless": not args.gui})

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import omni.timeline
import omni.usd
from omni.physx import get_physx_scene_query_interface
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics

from common import ARCS, CLASSES, OUT, load_model, predict
from style import COLOURS, INK, PANEL

# L-shaped room (metres): has both inward and outward corners.
ROOM = np.array([(0, 0), (6, 0), (6, 3), (3, 3), (3, 5), (0, 5)], float) - (3.0, 2.5)
START = np.array([-2.15, -1.0])  # beside the left wall
START_HEADING = math.pi / 2      # facing +y, so the wall is on the robot's left (clockwise lap)
LAP_CENTRE = np.array([-1.5, -1.0])  # a point inside the room that every lap goes around

# Assumptions: the dataset gives action names only, not speeds or the robot's size.
RADIUS = 0.2          # robot body radius, m; rays start on this ring
DT = 1 / 9            # the dataset was sampled at 9 Hz
MAX_RANGE = 5.0
ACTIONS = {           # forward speed (m/s), turn rate (rad/s, positive = left)
    "Move-Forward": (0.30, 0.0),
    "Slight-Right-Turn": (0.20, -0.6),
    "Sharp-Right-Turn": (0.05, -1.2),
    "Slight-Left-Turn": (0.20, 0.6),
}


def build_scene():
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.Scene.Define(stage, "/physicsScene")
    UsdLux.DomeLight.Define(stage, "/light").CreateIntensityAttr(1000)

    for i, (a, b) in enumerate(zip(ROOM, np.roll(ROOM, -1, axis=0))):
        wall = UsdGeom.Cube.Define(stage, f"/walls/wall_{i}")
        wall.CreateSizeAttr(1.0)
        mid, d = (a + b) / 2, b - a
        wall.AddTranslateOp().Set(Gf.Vec3d(float(mid[0]), float(mid[1]), 0.25))
        wall.AddRotateZOp().Set(math.degrees(math.atan2(d[1], d[0])))
        wall.AddScaleOp().Set(Gf.Vec3f(float(np.linalg.norm(d)), 0.02, 0.5))
        UsdPhysics.CollisionAPI.Apply(wall.GetPrim())

    # The robot is visual only, so its own rays cannot hit it.
    robot = UsdGeom.Xform.Define(stage, "/robot")
    move, turn = robot.AddTranslateOp(), robot.AddRotateZOp()
    body = UsdGeom.Cylinder.Define(stage, "/robot/body")
    body.CreateRadiusAttr(RADIUS)
    body.CreateHeightAttr(0.3)
    body.CreateDisplayColorAttr([Gf.Vec3f(0.02, 0.38, 0.48)])
    nose = UsdGeom.Cube.Define(stage, "/robot/nose")
    nose.CreateSizeAttr(0.07)
    nose.AddTranslateOp().Set(Gf.Vec3d(RADIUS, 0, 0.18))
    nose.CreateDisplayColorAttr([Gf.Vec3f(1.0, 0.8, 0.1)])
    return move, turn


def read_sensors(query, pos, heading):
    """24 ray casts. Sensor US13 faces forward, US19 left, US7 right, US1 back."""
    readings = np.full(24, MAX_RANGE, np.float32)
    for i in range(24):
        angle = heading + math.radians(-180 + 15 * i)
        d = (math.cos(angle), math.sin(angle))
        origin = (float(pos[0] + RADIUS * d[0]), float(pos[1] + RADIUS * d[1]), 0.25)
        hit = query.raycast_closest(origin, (d[0], d[1], 0.0), MAX_RANGE)
        if hit["hit"]:
            readings[i] = hit["distance"]
    return readings


def network_input(readings, n):
    if n == 24:
        return readings[None, :]
    return np.array([[readings[ARCS[k]].min() for k in list(ARCS)[:n]]], np.float32)


def wall_clearance(pos):
    """Shortest distance from the robot's centre to any wall."""
    a, b = ROOM, np.roll(ROOM, -1, axis=0)
    t = np.clip(((pos - a) * (b - a)).sum(1) / ((b - a) ** 2).sum(1), 0, 1)
    return np.linalg.norm(a + t[:, None] * (b - a) - pos, axis=1).min()


def drive(n, move, turn):
    net, mean, std = load_model(OUT / f"mlp_{n}.pt")
    query = get_physx_scene_query_interface()
    pos, heading = START.copy(), START_HEADING
    path, actions, left, swept, collided = [pos.copy()], [], [], 0.0, False
    for _ in range(int(args.seconds / DT)):
        readings = read_sensors(query, pos, heading)
        action = int(predict(net, mean, std, network_input(readings, n))[0])
        v, w = ACTIONS[CLASSES[action]]
        heading += w * DT
        before = math.atan2(*(pos - LAP_CENTRE)[::-1])
        pos += v * DT * np.array([math.cos(heading), math.sin(heading)])
        after = math.atan2(*(pos - LAP_CENTRE)[::-1])
        swept += (after - before + math.pi) % (2 * math.pi) - math.pi

        move.Set(Gf.Vec3d(float(pos[0]), float(pos[1]), 0.15))
        turn.Set(math.degrees(heading))
        if args.gui:
            app.update()
            time.sleep(DT / 4)  # about 4x real time
        path.append(pos.copy())
        actions.append(action)
        left.append(readings[ARCS["left"]].min())
        if wall_clearance(pos) < RADIUS:
            collided = True
            break
    return {"path": np.array(path), "actions": np.array(actions), "left": np.array(left),
            "laps": -swept / (2 * math.pi), "collided": collided}


def plot(results):
    fig, axes = plt.subplots(1, len(results), figsize=(5.5 * len(results), 5), squeeze=False)
    outline = np.vstack([ROOM, ROOM[:1]])
    for ax, (n, r) in zip(axes[0], results.items()):
        ax.fill(*outline.T, color=PANEL, zorder=0)
        ax.plot(*outline.T, color=INK, lw=4, solid_joinstyle="round")
        ax.axis("off")
        for c, name in enumerate(CLASSES):
            pts = r["path"][1:][r["actions"] == c]
            ax.scatter(*pts.T, s=9, color=COLOURS[c], label=name)
        ax.plot(*START, "*", color=INK, ms=9, ls="none", label="start")
        if r["collided"]:
            ax.plot(*r["path"][-1], "kX", ms=12, label="collision")
        ax.set_title(f"{n} sensors: {r['laps']:.2f} laps, {'collided' if r['collided'] else 'no collision'}")
        ax.set_aspect("equal")
    axes[0][0].legend(fontsize=8, loc="upper right", markerscale=1.5)
    plt.tight_layout()
    plt.savefig(OUT / "figures" / "isaac_trajectories.png", dpi=150)
    plt.close()


def render_shots(path):
    """Save two rendered pictures: the room with the driven path, and the 24 sensor rays."""
    import omni.replicator.core as rep

    stage = omni.usd.get_context().get_stage()

    def paint(prim_path, colour):
        UsdGeom.Gprim(stage.GetPrimAtPath(prim_path)).CreateDisplayColorAttr([Gf.Vec3f(*colour)])

    def line(prim_path, points, width, colour, counts=None):
        curve = UsdGeom.BasisCurves.Define(stage, prim_path)
        curve.CreateTypeAttr("linear")
        curve.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in points])
        curve.CreateCurveVertexCountsAttr(counts or [len(points)])
        curve.CreateWidthsAttr([width] * len(points))
        curve.CreateDisplayColorAttr([Gf.Vec3f(*colour)])

    # Everything added here is for looking at only; driving has already finished.
    stage.GetPrimAtPath("/light").GetAttribute("inputs:intensity").Set(350.0)
    sun = UsdLux.DistantLight.Define(stage, "/sun")
    sun.CreateIntensityAttr(1500)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(35, 20, 0))
    floor = UsdGeom.Mesh.Define(stage, "/floor")
    floor.CreatePointsAttr([Gf.Vec3f(float(x), float(y), 0.0) for x, y in ROOM])
    floor.CreateFaceVertexCountsAttr([len(ROOM)])
    floor.CreateFaceVertexIndicesAttr(list(range(len(ROOM))))
    floor.CreateSubdivisionSchemeAttr("none")
    paint("/floor", (0.62, 0.60, 0.68))
    for i in range(len(ROOM)):
        paint(f"/walls/wall_{i}", (0.10, 0.05, 0.28))
    line("/trail", [(x, y, 0.02) for x, y in path], 0.03, (0.95, 0.45, 0.0))

    # Pose the robot near the inward corner and draw what its sensors measure there.
    k = int(np.argmin(np.linalg.norm(path - (-0.6, 0.0), axis=1)))
    k = min(max(k, 1), len(path) - 1)
    pos, step = path[k], path[k] - path[k - 1]
    heading = math.atan2(step[1], step[0])
    stage.GetPrimAtPath("/robot").GetAttribute("xformOp:translate").Set(Gf.Vec3d(float(pos[0]), float(pos[1]), 0.15))
    stage.GetPrimAtPath("/robot").GetAttribute("xformOp:rotateZ").Set(math.degrees(heading))
    readings = read_sensors(get_physx_scene_query_interface(), pos, heading)
    rays = []
    for i, r in enumerate(readings):
        angle = heading + math.radians(-180 + 15 * i)
        d = np.array([math.cos(angle), math.sin(angle)])
        for dist in (RADIUS, RADIUS + r):
            rays.append((*(pos + dist * d), 0.25))
    line("/rays", rays, 0.012, (0.75, 0.0, 0.25), counts=[2] * 24)

    views = {
        "isaac_scene_overview.png": ((0.0, -4.6, 7.2), (0.0, -0.2, 0.0)),
        "isaac_scene_sensors.png": ((float(pos[0]) + 0.6, float(pos[1]) - 2.4, 2.9), (float(pos[0]), float(pos[1]), 0.1)),
    }
    for name, (eye, target) in views.items():
        camera = rep.create.camera(position=eye, look_at=target)
        product = rep.create.render_product(camera, (1600, 1000))
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach(product)
        for _ in range(3):
            rep.orchestrator.step(rt_subframes=32)
        plt.imsave(OUT / "figures" / name, np.asarray(rgb.get_data())[:, :, :3])
        rgb.detach()
        product.destroy()
        print(f"  saved figures/{name}", flush=True)


def main():
    move, turn = build_scene()
    omni.timeline.get_timeline_interface().play()
    for _ in range(10):  # let PhysX register the walls before casting rays
        app.update()

    lines = ["# Closed-loop test in NVIDIA Isaac Sim", "",
             "| Sensors | Time driven s | Distance m | Laps | Collision | Median left distance m | "
             + " | ".join(f"{c} %" for c in CLASSES) + " |",
             "|" + "---|" * 10]
    results = {}
    for n in args.sensors:
        r = results[n] = drive(n, move, turn)
        steps = len(r["actions"])
        length = np.linalg.norm(np.diff(r["path"], axis=0), axis=1).sum()
        share = np.bincount(r["actions"], minlength=4) / steps * 100
        lines.append(f"| {n} | {steps * DT:.1f} | {length:.1f} | {r['laps']:.2f} | "
                     f"{'yes' if r['collided'] else 'no'} | {np.median(r['left']):.2f} | "
                     + " | ".join(f"{s:.1f}" for s in share) + " |")
        print(f"  finished {n} sensors", flush=True)

    plot(results)
    if args.shots:
        render_shots(results.get(4, next(iter(results.values())))["path"])
    lines += [
        "",
        "How to read this: a network passes if it keeps going round the room without touching a wall. "
        "'Left distance' is how far the robot stayed from the wall it was following. The path plot "
        "(figures/isaac_trajectories.png) is coloured by the action chosen at each step.",
        "",
        "Limits: ray casts are ideal sensors with no ultrasonic noise or echoes; the robot is moved "
        "directly (no wheel dynamics); speeds, turn rates and robot radius are our assumptions; and "
        "only one room was tested.",
    ]
    (OUT / "isaac_results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nSaved isaac_results.md and figures/isaac_trajectories.png in {OUT}", flush=True)


main()
app.close()
