"""Train and replay a simulated Lumos Touch throw from the supplied URDF ZIP."""

import argparse
import csv
import json
import math
from pathlib import Path, PurePosixPath
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import mujoco as mj
import numpy as np


JOINTS = [f"joint{i}" for i in range(1, 7)]
ACTIVE = 5  # Joint 6 rolls about the axis through the ball center.
ANGLE_LIMITS = np.deg2rad([[-120, 120], [-5, 135], [-145, -1],
                          [-90, 90], [-78, 78], [-45, 45]])
BALL_RADIUS = 0.0415
BALL_CENTER = (0.132, 0, 0)
DT = 0.002
KP = np.array([140, 180, 160, 65, 40, 30])
KD = np.array([12, 16, 12, 4, 3, 2])


def build_scene(archive, directory, ball_mass):
    directory.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as source:
        urdf_path, = (name for name in source.namelist() if name.endswith(".urdf"))
        robot = ET.fromstring(source.read(urdf_path))
        mesh_dir = directory / "meshes"
        mesh_dir.mkdir(exist_ok=True)
        copied = set()
        for mesh in robot.findall(".//mesh"):
            name = PurePosixPath(mesh.get("filename")).name
            mesh.set("filename", name)
            if name not in copied:
                member = PurePosixPath(urdf_path).parents[1] / "meshes" / name
                (mesh_dir / name).write_bytes(source.read(member.as_posix()))
                copied.add(name)

    compiler = ET.SubElement(ET.SubElement(robot, "mujoco"), "compiler",
                             meshdir="meshes", fusestatic="false", discardvisual="true")
    compiler.set("balanceinertia", "true")
    urdf = directory / "arm.urdf"
    ET.ElementTree(robot).write(urdf, encoding="utf-8")
    imported = mj.MjModel.from_xml_path(str(urdf))
    staging_path = directory / "imported.xml"
    mj.mj_saveLastXML(str(staging_path), imported)
    scene = ET.parse(staging_path)
    root = scene.getroot()
    ET.SubElement(root, "option", timestep=str(DT), integrator="implicitfast")
    root.find("compiler").set("meshdir", "meshes")
    contacts = ET.SubElement(root, "contact")
    # The yaw housing and fixed mount overlap in the original CAD assembly.
    ET.SubElement(contacts, "exclude", body1="base_link", body2="link1")
    world = root.find("worldbody")
    ET.SubElement(world, "geom", name="ground", type="plane", size="12 12 0.1",
                  rgba="0.32 0.35 0.38 1", friction="0.8 0.02 0.001")
    ET.SubElement(world, "light", pos="0 0 3", dir="0 0 -1", directional="true")
    wrist = world.find(".//body[@name='gripper_base']")
    ET.SubElement(wrist, "site", name="held_center", size="0.002",
                  pos=" ".join(map(str, BALL_CENTER)))
    ball = ET.SubElement(world, "body", name="ball")
    ET.SubElement(ball, "freejoint", name="ball_free")
    ET.SubElement(ball, "geom", name="ball_surface", type="sphere", mass=str(ball_mass),
                  size=str(BALL_RADIUS), rgba="1 0.35 0.07 1",
                  solref="0.012 1", friction="0.6 0.005 0.001")
    ET.SubElement(ball, "site", name="ball_center", size="0.002")
    hold = ET.SubElement(root, "equality")
    ET.SubElement(hold, "connect", name="hold", site1="held_center", site2="ball_center",
                  solref="0.004 1", solimp="0.99 0.999 0.001")
    actuators = ET.SubElement(root, "actuator")
    speeds = []
    for i, name in enumerate(JOINTS):
        limit = robot.find(f"joint[@name='{name}']/limit")
        effort = float(limit.get("effort"))
        speeds.append(float(limit.get("velocity")))
        physics_joint = world.find(f".//joint[@name='{name}']")
        bounds = np.clip(ANGLE_LIMITS[i], float(limit.get("lower")), float(limit.get("upper")))
        physics_joint.set("range", " ".join(map(str, bounds)))
        physics_joint.set("armature", "0.005")
        physics_joint.set("damping", "0.09")
        ET.SubElement(actuators, "motor", name=name, joint=name,
                      ctrllimited="true", ctrlrange=f"{-effort} {effort}")
    for name in ("gripper_joint1", "gripper_joint2"):
        physics_joint = world.find(f".//joint[@name='{name}']")
        endpoint = float(robot.find(f"joint[@name='{name}']/limit").get(
            "lower" if name.endswith("1") else "upper"))
        physics_joint.set("range", " ".join(map(str, sorted([endpoint, endpoint * 0.999]))))
        physics_joint.set("damping", "2")
    ET.indent(scene)
    scene.write(staging_path, encoding="utf-8")
    mj.MjModel.from_xml_path(str(staging_path))
    (directory / "speed_limits.json").write_text(json.dumps(speeds), encoding="utf-8")
    staging_path.replace(directory / "scene.xml")


class ThrowSimulation:
    def __init__(self, directory):
        self.model = mj.MjModel.from_xml_path(str(directory / "scene.xml"))
        self.data = mj.MjData(self.model)
        self.ball = self.model.body("ball").id
        free_joint = self.model.joint("ball_free")
        self.ball_q = int(free_joint.qposadr[0])
        self.ball_v = int(free_joint.dofadr[0])
        self.ball_geom = self.model.geom("ball_surface").id
        self.ground = self.model.geom("ground").id
        self.base = self.model.body("base_link").id
        self.holder = self.model.site("held_center").id
        self.hold = self.model.equality("hold").id
        self.arm_q = np.array([self.model.joint(name).qposadr[0] for name in JOINTS])
        self.arm_v = np.array([self.model.joint(name).dofadr[0] for name in JOINTS])
        self.joints = np.array([self.model.joint(name).id for name in JOINTS])
        self.speeds = np.array(json.loads((directory / "speed_limits.json").read_text()))
        self.efforts = self.model.actuator_ctrlrange[:, 1].copy()
        self.limits = self.model.jnt_range[self.joints].copy()
        self.lower = np.r_[np.tile(self.limits[:ACTIVE, 0] + 0.035, 2),
                           np.full(ACTIVE, -0.9), 0.18, 0.15]
        self.upper = np.r_[np.tile(self.limits[:ACTIVE, 1] - 0.035, 2),
                           np.full(ACTIVE, 0.9), 0.95, 0.85]
        # Quadratic drag for a still-air spherical-ball approximation.
        self.drag = 0.5 * 1.2 * 0.47 * math.pi * BALL_RADIUS**2

    def simulate(self, params, record=False, from_zero=False):
        model, data = self.model, self.data
        q_start, q_finish = np.zeros(6), np.zeros(6)
        q_start[:ACTIVE], q_finish[:ACTIVE] = params[:ACTIVE], params[ACTIVE:2 * ACTIVE]
        warp = np.r_[params[2 * ACTIVE:3 * ACTIVE], 0]
        duration, fraction = params[-2:]
        release_step = round(duration * fraction / DT)
        settle_step = math.ceil((duration + 0.15) / DT)
        times = np.arange(math.ceil((duration + 2.2) / DT)) * DT
        nominal_phase = np.minimum(times[:, None] / duration, 1)
        phase = nominal_phase + warp * nominal_phase * (1 - nominal_phase)
        blend = phase**3 * (10 + phase * (-15 + 6 * phase))
        rate = 30 * (phase * (1 - phase))**2 * (1 + warp * (1 - 2 * nominal_phase)) / duration
        target = q_start + blend * (q_finish - q_start)
        target_v = rate * (q_finish - q_start)

        mj.mj_resetData(model, data)
        data.qpos[self.arm_q] = 0 if from_zero else q_start
        for name in ("gripper_joint1", "gripper_joint2"):
            finger = model.joint(name)
            data.qpos[finger.qposadr[0]] = np.mean(finger.range)
        mj.mj_fwdPosition(model, data)
        ball_pos = data.qpos[self.ball_q:self.ball_q + 3]
        ball_vel = data.qvel[self.ball_v:self.ball_v + 3]
        ball_pos[:] = data.site_xpos[self.holder]
        peak_speed = np.zeros(6)
        peak_effort = np.zeros(6)
        trace = [] if record else None
        release = None
        landing = None
        last_ball_pos = ball_pos.copy()
        preroll = 35
        zero_move = round(5.0 / DT)
        if from_zero:
            preroll = zero_move + round(0.7 / DT)
        limits = self.limits.copy()
        if from_zero:
            limits[2, 1] = 0  # The URDF allows J3 = 0 at home.
        for step in range(-preroll, len(times)):
            if step == release_step:
                data.eq_active[self.hold] = False
                release = {
                    "time_s": step * DT,
                    "center_m": ball_pos.tolist(),
                    "velocity_m_s": ball_vel.tolist(),
                }

            mj.mj_step1(model, data)
            if not np.all(np.isfinite(data.qpos)):
                return -3.0, None, trace
            for contact in data.contact:
                a, b = contact.geom
                if self.ground in (a, b):
                    other = b if a == self.ground else a
                    if model.geom_bodyid[other] == self.base:
                        continue
                    if other == self.ball_geom and release is not None:
                        if landing is None:
                            delta = last_ball_pos[2] - ball_pos[2]
                            weight = np.clip((last_ball_pos[2] - BALL_RADIUS) / max(delta, 1e-12), 0, 1)
                            landing = last_ball_pos + weight * (ball_pos - last_ball_pos)
                            landing_time = (step - 1 + weight) * DT
                        continue
                if contact.dist < -0.0008 or self.ball_geom in (a, b):
                    # CAD convex hulls can touch slightly at their assembly seams.
                    return -1.5, None, trace

            q, speed = data.qpos[self.arm_q], data.qvel[self.arm_v]
            abs_speed = np.abs(speed)
            if np.any(q < limits[:, 0] - 0.002) or np.any(q > limits[:, 1] + 0.002):
                return -1.25, None, trace
            speed_ratio = float(np.max(abs_speed / self.speeds))
            if speed_ratio > 1:
                return -0.5 - min(speed_ratio - 1, 0.7), None, trace
            i = max(step, 0)
            desired, desired_v = target[i], target_v[i]
            if from_zero and step < 0:
                progress = min((step + preroll) / zero_move, 1)
                blend = progress**3 * (10 + progress * (-15 + 6 * progress))
                rate = 30 * (progress * (1 - progress))**2 / (zero_move * DT)
                desired, desired_v = blend * q_start, rate * q_start
            torque = data.qfrc_bias[self.arm_v] + KP * (desired - q) + KD * (desired_v - speed)
            np.clip(torque, -self.efforts, self.efforts, out=data.ctrl)
            np.maximum(peak_effort, np.abs(data.ctrl), out=peak_effort)
            np.maximum(peak_speed, abs_speed, out=peak_speed)
            if release is not None:
                data.xfrc_applied[self.ball, :3] = -self.drag * np.linalg.norm(ball_vel) * ball_vel
            if trace is not None and (step >= 0 or from_zero):
                trace.append(self.frame(step * DT, release is not None))
            if landing is not None and step >= settle_step:
                distance = float(np.linalg.norm(landing[:2]))
                release_v = release["velocity_m_s"]
                report = {
                    "distance_m": distance,
                    "release": release,
                    "release_speed_m_s": float(np.linalg.norm(release_v)),
                    "launch_angle_deg": math.degrees(math.atan2(release_v[2], np.linalg.norm(release_v[:2]))),
                    "landing_center_m": landing.tolist(),
                    "flight_time_s": landing_time - release["time_s"],
                    "preparation_time_s": preroll * DT if from_zero else 0.0,
                    "peak_joint_speed_rad_s": peak_speed.tolist(),
                    "peak_motor_torque_nm": peak_effort.tolist(),
                }
                return distance, report, trace
            last_ball_pos[:] = ball_pos
            mj.mj_step2(model, data)
        return -2.0, None, trace

    def frame(self, time, released):
        return (time, int(released), self.data.qpos.copy(), self.data.qvel.copy())


def save_best(directory, sim, params, report, seed, trials):
    payload = {"parameters": params.tolist(), "seed": seed, "trials": trials,
               "ball_diameter_mm": 2 * BALL_RADIUS * 1000,
               "ball_mass_kg": float(sim.model.body_mass[sim.ball]),
               "joint_names": JOINTS,
               "start_deg": np.rad2deg(np.r_[params[:ACTIVE], 0]).tolist(),
               "finish_target_deg": np.rad2deg(np.r_[params[ACTIVE:2 * ACTIVE], 0]).tolist(),
               "swing_duration_s": float(params[-2]), "release_fraction": float(params[-1]),
               **report}
    temporary = directory / "best.tmp"
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(directory / "best.json")


def train(sim, directory, trials, seed):
    rng = np.random.default_rng(seed)
    # A feasible planar throw gives a fresh search an initial point.
    baseline = np.r_[np.deg2rad([0, -2.41, -133.95, -87.99, 0,
                                0, 81.74, -70.07, 29.59, 0]),
                     np.zeros(ACTIVE), 0.715, 0.491]
    best_file = directory / "best.json"
    if best_file.exists():
        baseline = np.array(json.loads(best_file.read_text())["parameters"])
        if len(baseline) == 8:  # Earlier planar runs used a single shared phase.
            baseline = np.r_[0, baseline[:3], 0, 0, baseline[3:6], 0, np.zeros(ACTIVE), baseline[-2:]]
    elite = []
    best = -np.inf
    valid = 0
    spread = sim.upper - sim.lower
    with (directory / f"training-{seed}.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["trial", "score", "landed", "best_m"])
        for trial in range(1, trials + 1):
            if trial == 1:
                candidate = baseline
            elif rng.random() < 0.05:
                candidate = rng.uniform(sim.lower, sim.upper)
            else:
                parent = elite[rng.integers(min(len(elite), 16))][1]
                scale = rng.choice([0.004, 0.012, 0.03, 0.07, 0.16])
                mutation = rng.normal(0, scale, size=len(parent))
                if rng.random() < 0.65:
                    mutation *= rng.random(len(parent)) < rng.uniform(0.12, 0.55)
                candidate = parent + spread * mutation
            candidate = np.clip(candidate, sim.lower, sim.upper)
            score, report, _ = sim.simulate(candidate)
            elite.append((score, candidate))
            elite.sort(key=lambda row: row[0], reverse=True)
            del elite[40:]
            if report is not None:
                valid += 1
                if score > best:
                    best = score
                    save_best(directory, sim, candidate, report, seed, trial)
                    print(f"Trial {trial:5d}: {score:.4f} m", flush=True)
            writer.writerow([trial, score, int(report is not None), max(best, 0)])
            if trial % 500 == 0:
                file.flush()
                print(f"{trial}/{trials} trials, {valid} valid", flush=True)
    if not np.isfinite(best):
        raise SystemExit("No valid throw found")
    print(f"Finished {trials} trials, {valid} valid, best {best:.4f} m")


def replay(sim, directory, render, from_zero=False):
    best = json.loads((directory / "best.json").read_text())
    if from_zero:
        sim.model.jnt_range[sim.joints[2], 1] = 0
    _, report, trace = sim.simulate(np.array(best["parameters"]), record=True, from_zero=from_zero)
    if report is None:
        raise SystemExit("Saved throw failed simulation")
    if not from_zero and not math.isclose(report["distance_m"], best["distance_m"], abs_tol=1e-7):
        raise SystemExit("Replay distance differs from the saved result")
    if from_zero:
        (directory / "from_zero.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    trajectory = "trajectory_from_zero.csv" if from_zero else "trajectory.csv"
    with (directory / trajectory).open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["time_s", "released", *[f"{name}_rad" for name in JOINTS],
                         *[f"{name}_rad_s" for name in JOINTS], "ball_x_m", "ball_y_m", "ball_z_m"])
        for time, released, qpos, qvel in trace:
            writer.writerow([time, released, *qpos[sim.arm_q], *qvel[sim.arm_v],
                             *qpos[sim.ball_q:sim.ball_q + 3]])
    print(json.dumps(report, indent=2))
    if render:
        import time as clock
        from mujoco import viewer

        with viewer.launch_passive(sim.model, sim.data) as window:
            window.cam.lookat[:] = np.asarray(report["landing_center_m"]) * 0.45
            window.cam.lookat[2] = 0.35
            window.cam.distance = max(1.7, report["distance_m"] * 1.3)
            window.cam.azimuth = 90
            window.cam.elevation = -18
            while window.is_running():
                for _, _, qpos, qvel in trace[::5]:
                    if not window.is_running():
                        return
                    with window.lock():
                        sim.data.qpos[:] = qpos
                        sim.data.qvel[:] = qvel
                        mj.mj_forward(sim.model, sim.data)
                    window.sync()
                    clock.sleep(0.022)
                clock.sleep(0.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    prepare_args = modes.add_parser("prepare", help="build the scene from the URDF ZIP")
    prepare_args.add_argument("--urdf-zip", type=Path, required=True)
    prepare_args.add_argument("--ball-mass-g", type=float)
    train_args = modes.add_parser("train")
    train_args.add_argument("--urdf-zip", type=Path)
    train_args.add_argument("--trials", type=int, default=2000)
    train_args.add_argument("--seed", type=int, default=42)
    train_args.add_argument("--ball-mass-g", type=float)
    replay_args = modes.add_parser("replay")
    replay_args.add_argument("--render", action="store_true")
    replay_args.add_argument("--from-zero", action="store_true",
                             help="include a simulated move from URDF zero to the windup pose")
    for mode in (prepare_args, train_args, replay_args):
        mode.add_argument("--output", type=Path, default=Path("runs/lumos-throw"))
    args = parser.parse_args()
    if args.mode in ("prepare", "train"):
        mass_g = 50.0 if args.ball_mass_g is None else args.ball_mass_g
        if not math.isfinite(mass_g) or mass_g <= 0:
            parser.error("ball mass must be positive and finite")
        if args.mode == "train" and args.trials < 1:
            parser.error("trial count must be positive")
        if not (args.output / "scene.xml").exists():
            if args.urdf_zip is None:
                parser.error("provide --urdf-zip to create the scene")
            build_scene(args.urdf_zip, args.output, mass_g / 1000)
        elif args.urdf_zip is not None or args.ball_mass_g is not None:
            parser.error("use a new --output directory to import a model or change ball mass")
        if args.mode == "prepare":
            print(f"Prepared {args.output / 'scene.xml'}")
        else:
            train(ThrowSimulation(args.output), args.output, args.trials, args.seed)
    else:
        replay(ThrowSimulation(args.output), args.output, args.render, args.from_zero)


if __name__ == "__main__":
    main()
