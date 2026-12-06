"""Train a target-conditioned throw policy for vertical airborne hoops."""

import argparse
import csv
from itertools import islice
import json
import math
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np

from arm_throw import ACTIVE, BALL_RADIUS, ThrowSimulation


TUBE_RADIUS = 0.012
TARGET_RANGE = (0.85, 3.10)
TARGET_HEIGHT = (0.50, 1.15)
TARGET_ANGLE_DEG = 75
TARGET_ANGLE = np.deg2rad(TARGET_ANGLE_DEG)
YAW = [0, ACTIVE]


def new_target(rng):
    radius = rng.uniform(*TARGET_RANGE)
    angle = rng.uniform(-TARGET_ANGLE, TARGET_ANGLE)
    return np.array([radius * np.cos(angle), radius * np.sin(angle), rng.uniform(*TARGET_HEIGHT)])


def aim(sim, parameters, crossing, target):
    angle = math.atan2(target[1], target[0]) - math.atan2(crossing[1], crossing[0])
    parameters = parameters.copy()
    parameters[YAW] += math.remainder(angle, math.tau)
    if np.any(parameters[YAW] < sim.lower[YAW]) or np.any(parameters[YAW] > sim.upper[YAW]):
        return None
    return parameters


def ranked_aims(sim, library, target):
    radius = np.linalg.norm(target[:2])
    candidates = []
    for radii, path, parameters in library:
        index = np.searchsorted(radii, radius)
        if 0 < index < len(radii):
            weight = (radius - radii[index - 1]) / (radii[index] - radii[index - 1])
            center = path[index - 1] + weight * (path[index] - path[index - 1])
            candidates.append((abs(center[2] - target[2]), center, parameters))
    for _, center, parameters in sorted(candidates, key=lambda candidate: candidate[0]):
        aimed = aim(sim, parameters, center, target)
        if aimed is not None:
            yield aimed


def select(sim, library, target):
    return next(ranked_aims(sim, library, target))


def flight_path(sim, trace, report):
    end = report["release"]["time_s"] + report["flight_time_s"]
    return np.array([q[sim.ball_q:sim.ball_q + 3] for t, released, q, _ in trace
                     if released and t < end] + [report["landing_center_m"]])


def measure(path, target, ring_radius):
    normal = target[:2] / np.linalg.norm(target[:2])
    delta = path - target
    axial = delta[:, :2] @ normal
    lateral = delta[:, :2] @ np.array([-normal[1], normal[0]])
    crossed = np.flatnonzero((axial[:-1] <= 0) & (axial[1:] > 0))
    if not len(crossed):
        return math.inf, None, False
    i = crossed[0]
    fraction = -axial[i] / (axial[i + 1] - axial[i])
    center = delta[i] + fraction * (delta[i + 1] - delta[i])
    offset = float(np.linalg.norm(center))
    radial = np.hypot(lateral, delta[:, 2])
    tube_distance = np.hypot(axial, radial - (ring_radius + TUBE_RADIUS))
    # Distance to the torus centerline is 1-Lipschitz. Subtract half a
    # segment's length to bound clearance between sampled centers.
    half_step = np.linalg.norm(np.diff(path, axis=0), axis=1) * 0.5
    clearance = float(np.min(np.minimum(tube_distance[:-1], tube_distance[1:]) - half_step)
                      - BALL_RADIUS - TUBE_RADIUS)
    fully_through = axial[0] < -BALL_RADIUS and np.max(axial[i + 1:]) > BALL_RADIUS
    hit = fully_through and offset + BALL_RADIUS < ring_radius and clearance > 0
    return offset, clearance, bool(hit)


def load_policy(path):
    with np.load(path) as policy:
        splits = np.cumsum(policy["lengths"])[:-1]
        library = list(zip(np.split(policy["radii"], splits),
                           np.split(policy["paths"], splits), policy["parameters"]))
        seeds = policy["seeds"].tolist() if "seeds" in policy else [int(policy["seed"])]
    return library, seeds


def train(sim, base, directory, episodes, seed, ring_radius, previous=None):
    rng = np.random.default_rng(seed)
    base[3] += np.deg2rad(8)
    library, seeds = load_policy(previous) if previous else ([], [])
    initial_count = len(library)

    def learn(parameters, target=None):
        _, report, trace = sim.simulate(parameters, record=True)
        if report is None:
            return math.inf
        path = flight_path(sim, trace, report)
        radii = np.linalg.norm(path[:, :2], axis=1)
        index = int(np.argmin(radii))
        # Keep the outward part of the flight for targeting.
        outward = np.r_[True, np.diff(np.maximum.accumulate(radii[index:])) > 0]
        library.append((radii[index:][outward], path[index:][outward], parameters.copy()))
        if target is None:
            return math.inf
        offset, clearance, hit = measure(path, target, ring_radius)
        return offset if hit else offset + 1 + max(0, -(clearance or 0))

    if not library:
        for duration in (0.67, 0.70, 0.73, 0.77, 0.82, 0.90):
            for fraction in np.linspace(0.38, 0.76, 21):
                p = base.copy()
                p[-2:] = duration, fraction
                learn(p)
    if not library:
        raise RuntimeError("No valid exploratory throws")

    with (directory / "air_hoop_training.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["episode", "target_x_m", "target_y_m", "target_z_m", "first_loss", "best_loss"])
        for episode in range(1, episodes + 1):
            target = new_target(rng)
            p = select(sim, library, target)
            first = best = learn(p, target)
            for _ in range(5 if previous else 4):
                q = p.copy()
                scale = rng.choice([0.55, 1.0, 1.7]) if previous else 1
                q[-2:] += scale * rng.normal(0, [0.016, 0.018])
                q[ACTIVE + 3] += scale * rng.normal(0, 0.10)
                if previous:
                    # Explore shoulder, elbow and wrist timing from the proven windup.
                    q[ACTIVE + 1:ACTIVE + 3] += scale * rng.normal(0, 0.065, 2)
                    q[2 * ACTIVE + 1:2 * ACTIVE + 4] += scale * rng.normal(0, 0.12, 3)
                q = np.clip(q, sim.lower, sim.upper)
                q[-2:] = np.clip(q[-2:], [0.62 if previous else 0.66, 0.38], [0.94, 0.77])
                score = learn(q, target)
                if score < best:
                    best, p = score, q
            writer.writerow([episode, *target, first, best])
            if episode % 100 == 0:
                file.flush()
                print(f"{episode}/{episodes} rings, {len(library) - initial_count} new valid throws",
                      flush=True)
    np.savez_compressed(directory / "air_hoop_policy.npz", seeds=[*seeds, seed],
                        lengths=[len(r) for r, _, _ in library],
                        radii=np.concatenate([r for r, _, _ in library]),
                        paths=np.concatenate([xy for _, xy, _ in library]),
                        parameters=np.array([p for _, _, p in library]))
    print(f"Trained on {episodes} random airborne rings; {len(library) - initial_count} new "
          f"valid throws ({len(library)} total).", flush=True)
    return library


def evaluate(sim, library, directory, count, seed, video, ring_radius):
    rng = np.random.default_rng(seed)
    sim.model.jnt_range[sim.joints[2], 1] = 0
    rows = []
    clips = []
    first_hits = 0
    for episode in range(1, count + 1):
        target = new_target(rng)
        offset, clearance, hit = math.inf, None, False
        checks = 0
        # Check candidate throws in simulation before committing to a trajectory.
        for p in islice(ranked_aims(sim, library, target), 5):
            checks += 1
            _, report, trace = sim.simulate(p, record=True, from_zero=True)
            if report is None:
                continue
            offset, clearance, hit = measure(flight_path(sim, trace, report), target, ring_radius)
            if hit:
                first_hits += checks == 1
                if video and len(clips) < 5:
                    clips.append((target, report, trace, hit))
                break
        rows.append([episode, *target, offset, clearance, checks, int(hit)])
    with (directory / "air_hoop_evaluation.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["episode", "ring_x_m", "ring_y_m", "ring_z_m", "plane_crossing_offset_m",
                         "clearance_lower_bound_m", "simulated_candidates_checked", "hit"])
        writer.writerows(rows)
    offsets = np.array([row[-4] for row in rows if math.isfinite(row[-4])])
    clearances = [row[-3] for row in rows if row[-1]]
    summary = {
        "seed": seed, "targets": count, "hits": sum(row[-1] for row in rows),
        "first_candidate_hits": first_hits,
        "candidate_checks": sum(row[-2] for row in rows),
        "ring_inner_diameter_m": 2 * ring_radius, "target_range_m": TARGET_RANGE,
        "target_height_m": TARGET_HEIGHT, "azimuth_limit_deg": TARGET_ANGLE_DEG,
        "mean_crossing_offset_m": float(offsets.mean()) if offsets.size else None,
        "max_crossing_offset_m": float(offsets.max()) if offsets.size else None,
        "minimum_hit_clearance_lower_bound_m": min(clearances, default=None),
    }
    (directory / "air_hoop_evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    if clips:
        render_video(sim, clips, directory / "airborne_hoop_throws.mp4", ring_radius)


def test_target(sim, library, directory, target, ring_radius, video):
    sim.model.jnt_range[sim.joints[2], 1] = 0
    for p in islice(ranked_aims(sim, library, target), 5):
        _, report, trace = sim.simulate(p, record=True, from_zero=True)
        if report is None:
            continue
        offset, clearance, hit = measure(flight_path(sim, trace, report), target, ring_radius)
        if hit:
            report.update(ring_center_m=target.tolist(), ring_inner_diameter_m=2 * ring_radius,
                          center_offset_m=offset, clearance_lower_bound_m=clearance,
                          release_from_zero_s=report["preparation_time_s"] + report["release"]["time_s"],
                          parameters=p.tolist())
            (directory / "target_throw.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(report, indent=2), flush=True)
            if video:
                render_video(sim, [(target, report, trace, hit)], directory / "target_throw.mp4", ring_radius)
            return
    raise SystemExit("No clean crossing found for this target in the first five candidates")


def add_line(scene, start, end, radius, color):
    geom = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                   np.eye(3).ravel(), np.asarray(color, dtype=np.float32))
    mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_CAPSULE, radius, start, end)
    scene.ngeom += 1


def render_video(sim, clips, path, ring_radius):
    width, height, fps = 960, 540, 30
    model, data = sim.model, sim.data
    model.vis.global_.offwidth, model.vis.global_.offheight = width, height
    camera = mj.MjvCamera()
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
           "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           str(path)]
    with mj.Renderer(model, height=height, width=width) as renderer, subprocess.Popen(
        cmd, stdin=subprocess.PIPE,
    ) as encoder:
        for target, report, trace, hit in clips:
            direction = math.degrees(math.atan2(target[1], target[0]))
            camera.lookat[:] = [target[0] * 0.42, target[1] * 0.42, 0.25]
            camera.azimuth, camera.elevation = 52 + direction, -20
            camera.distance = max(2.4, np.linalg.norm(target) * 1.35 + 0.35)
            angles = np.linspace(0, math.tau, 49)
            side = np.array([-target[1], target[0], 0.0]) / np.linalg.norm(target[:2])
            ring = (target + (ring_radius + TUBE_RADIUS) *
                    (np.cos(angles)[:, None] * side + np.sin(angles)[:, None] * [0, 0, 1]))
            times = np.array([row[0] for row in trace])
            landing_t = report["release"]["time_s"] + report["flight_time_s"]
            flight = [(t, q[sim.ball_q:sim.ball_q + 3]) for t, _, q, _ in trace[::8]
                      if report["release"]["time_s"] <= t <= landing_t]
            duration = 1.0 + landing_t * 3 + 0.9
            normal = target[:2] / np.linalg.norm(target[:2])
            passed_plane = False
            for frame in range(math.ceil(duration * fps)):
                elapsed = frame / fps - 1.0
                t = elapsed * 5.7 if elapsed < 0 else elapsed / 3
                index = min(np.searchsorted(times, t), len(trace) - 1)
                _, _, data.qpos[:], data.qvel[:] = trace[index]
                mj.mj_forward(model, data)
                renderer.update_scene(data, camera=camera)
                ball_xy = data.qpos[sim.ball_q:sim.ball_q + 2]
                passed_plane |= (ball_xy - target[:2]) @ normal > BALL_RADIUS
                color = (0.15, 0.9, 0.25, 1) if hit else (0.95, 0.24, 0.1, 1)
                for start, end in zip(ring, ring[1:]):
                    add_line(renderer.scene, start, end, TUBE_RADIUS,
                             color if passed_plane or t >= landing_t else (0.08, 0.7, 1, 1))
                for (start_t, start), (end_t, end) in zip(flight, flight[1:]):
                    if end_t > t:
                        break
                    add_line(renderer.scene, start, end, 0.006, (1, 0.38, 0.08, 0.75))
                encoder.stdin.write(renderer.render().tobytes())
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("FFmpeg failed to encode the hoop replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/lumos-throw"))
    parser.add_argument("--results", type=Path, help="store training and evaluation in a separate directory")
    parser.add_argument("--resume", type=Path, help="initialize the library from this saved policy")
    parser.add_argument("--compare", action="store_true", help="also test the resumed policy on the same targets")
    parser.add_argument("--ring-diameter-cm", type=float, default=30)
    parser.add_argument("--episodes", type=int, default=180)
    parser.add_argument("--eval-episodes", type=int, default=60)
    parser.add_argument("--seed", type=int, default=86)
    parser.add_argument("--eval-seed", type=int, default=1027)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--target", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="test one ring center in base coordinates (meters); requires --eval-only")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    if args.episodes < 1 or args.eval_episodes < 1 or args.seed == args.eval_seed:
        parser.error("Use positive episode counts and distinct training and evaluation seeds")
    radius = args.ring_diameter_cm / 200
    if not math.isfinite(radius) or radius <= BALL_RADIUS:
        parser.error("The ring diameter must be larger than the ball diameter")
    if args.compare and (args.resume is None or args.eval_only):
        parser.error("--compare requires training with --resume")
    if args.target is not None and (not args.eval_only or not np.all(np.isfinite(args.target))
                                    or not 0 < np.linalg.norm(args.target[:2])):
        parser.error("--target requires --eval-only and a finite center away from the base axis")
    directory = args.results or args.output
    directory.mkdir(parents=True, exist_ok=True)
    sim = ThrowSimulation(args.output)
    if args.eval_only:
        library, seeds = load_policy(args.resume or directory / "air_hoop_policy.npz")
        if args.target is not None:
            test_target(sim, library, directory, np.array(args.target), radius, args.video)
            return
        if args.eval_seed in seeds:
            parser.error("Evaluation seed must differ from the saved training seeds")
    else:
        if args.resume:
            prior, seeds = load_policy(args.resume)
            if args.seed in seeds or args.eval_seed in seeds:
                parser.error("Use new training and evaluation seeds when resuming")
        if args.compare:
            comparison = directory / "baseline"
            comparison.mkdir(exist_ok=True)
            print("Baseline on the new evaluation targets:", flush=True)
            evaluate(ThrowSimulation(args.output), prior, comparison,
                     args.eval_episodes, args.eval_seed, False, radius)
        baseline = json.loads((args.output / "best.json").read_text())["parameters"]
        library = train(sim, np.array(baseline), directory, args.episodes, args.seed, radius, args.resume)
    evaluate(sim, library, directory, args.eval_episodes, args.eval_seed, args.video, radius)


if __name__ == "__main__":
    main()
