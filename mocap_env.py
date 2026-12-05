from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from dance_env import MicrobanDanceEnv


MOTION = Path(__file__).resolve().parent / "motions" / "itzy-motto-02.npz"
SOURCE_FPS = 24
TRACK_ID = 3
LEG = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll")
ARM = ("shoulder_pitch", "shoulder_roll", "elbow")
SIDES = ("left", "right")


def unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-8)


def torso_frame(left, up):
    left = unit(left)
    forward = unit(np.cross(left, up))
    return np.stack((forward, left, np.cross(forward, left)), axis=-1)


def sample_motion(dt, path=MOTION, track_id=TRACK_ID):
    with np.load(path, allow_pickle=False) as data:
        actor = np.flatnonzero(data["track_id"] == track_id).item()
        source = data["smpl_joints_world"][actor].astype(np.float64)
        contacts = data["contact"][actor][:, [1, 3]]
        head_yaw = data["smplx/body_pose"][actor][:, 34] + data["smplx/body_pose"][actor][:, 43]

    # SMPL uses Y up. Rotate the measured stage once into MuJoCo's X forward/Y left/Z up.
    lateral = (source[:8, 1] - source[:8, 2]).mean(axis=0)
    stage_up = np.array([0.0, 1.0, 0.0])
    lateral[1] = 0
    stage = torso_frame(lateral, stage_up)
    points = 0.20 * ((source - source[0, 0]) @ stage)
    human_toes = points[:, [10, 11]]
    human_ankles = points[:, [7, 8]]
    floor = np.median(human_toes[:, :, 2][contacts])

    feet = 0.60 * human_toes + 0.40 * human_ankles
    # Account for the robot's hip spacing and the sole frame's offset from the toe.
    hip_lateral = unit((points[:, 1] - points[:, 2]) * [1, 1, 0])
    feet += 0.015 * hip_lateral[:, None, :] * np.array([1.0, -1.0])[None, :, None]
    feet[:, :, 2] = np.maximum(0, human_toes[:, :, 2] - floor)
    feet[:, :, 2][contacts] = 0
    direction = human_toes - human_ankles
    foot_yaw = np.unwrap(np.arctan2(direction[:, :, 1], direction[:, :, 0]), axis=0)
    pitch = np.arctan2(direction[:, :, 2], np.linalg.norm(direction[:, :, :2], axis=-1))
    pitch -= np.array([np.median(pitch[contacts[:, side], side]) for side in range(2)])
    pitch[contacts] = 0
    # Solve for robot orientation from the floor-relative shoe tilt.
    foot_forward = np.stack((np.cos(foot_yaw) * np.cos(pitch),
                             np.sin(foot_yaw) * np.cos(pitch), np.sin(pitch)), axis=-1)
    foot_left = np.stack((-np.sin(foot_yaw), np.cos(foot_yaw), np.zeros_like(foot_yaw)), axis=-1)

    pelvis = points[:, 0].copy()
    pelvis[:, 2] += 0.140
    upper = unit(points[:, [18, 19]] - points[:, [16, 17]])
    lower = unit(points[:, [20, 21]] - points[:, [18, 19]])
    shoulder_lateral = points[:, 16] - points[:, 17]
    torso_up = points[:, 12] - points[:, 0]
    sample_frames = np.arange(round((len(source) - 1) / (SOURCE_FPS * dt)) + 1) * dt * SOURCE_FPS

    def sample(values):
        flat = values.reshape(len(source), -1)
        columns = [np.interp(sample_frames, np.arange(len(source)), column) for column in flat.T]
        return np.stack(columns, axis=1).reshape(len(sample_frames), *values.shape[1:])

    forward, left = unit(sample(foot_forward)), unit(sample(foot_left))
    foot_rotation = np.stack((forward, left, np.cross(forward, left)), axis=-1)
    return (sample(pelvis), torso_frame(sample(shoulder_lateral), sample(torso_up)),
            sample(feet), foot_rotation, unit(sample(upper)), unit(sample(lower)), sample(head_yaw))


class MicrobanMocapEnv(MicrobanDanceEnv):
    """Retarget the ITZY stage take and learn residuals in contact simulation."""

    def __init__(self, render_mode=None, assist=1.0):
        if not 0 <= assist <= 1:
            raise ValueError("assist must be between 0 and 1")
        self.assist = assist
        super().__init__(render_mode=render_mode)
        self._home = self._trajectory[0].copy()
        self.episode_steps = len(self._trajectory) - 1
        self._root_qpos = self.model.joint("trunk_freejoint").qposadr.item()
        self.model.qpos0[self._root_qpos:self._root_qpos + 7] = self.root_frames[0]
        self._velocity = np.zeros(6)
        self._angular_error = np.zeros(3)
        self._reference_rotation = np.zeros(9)
        size = self.observation_space.shape[0] + 6
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (size,), np.float32)

    def _build_trajectory(self):
        pelvis, torso, feet, foot_rotation, upper, lower, head = self._source_motion()
        self.root_frames = np.column_stack((pelvis, np.zeros((len(pelvis), 4))))
        self.foot_frames = feet
        self._foot_sites = np.array([self.model.site(f"{side}_foot").id for side in SIDES])
        root = self.model.joint("trunk_freejoint").qposadr.item()
        index = {name: i for i, name in enumerate(self.joint_names)}
        leg = np.array([[index[f"{side}_{name}"] for name in LEG] for side in SIDES])
        arm = np.array([[index[f"{side}_{name}"] for name in ARM] for side in SIDES])
        shoulder, elbow = [
            np.array([self.model.joint(f"{side}_{joint}").bodyid.item() for side in SIDES])
            for joint in ("shoulder_roll", "elbow")
        ]
        radius_mesh = self.model.mesh("radius").id
        forearm = np.array([
            np.flatnonzero((self.model.geom_bodyid == body) & (self.model.geom_dataid == radius_mesh)).item()
            for body in elbow
        ])
        data = mujoco.MjData(self.model)
        data.qpos[self._position_ids] = self._home
        leg_rest = np.deg2rad([[0, 5, -24, 42, -18, -5], [0, -5, -24, 42, -18, 5]])
        data.qpos[self._position_ids[leg]] = leg_rest
        limits_low = self._joint_low.copy()
        limits_low[leg[:, 3]] = np.deg2rad(4)
        mujoco.mj_kinematics(self.model, data)
        upper_length = np.linalg.norm(data.xpos[elbow] - data.xpos[shoulder], axis=-1)[:, None]
        lower_length = np.linalg.norm(data.geom_xpos[forearm] - data.xpos[elbow], axis=-1)[:, None]
        jac = np.zeros((4, 3, self.model.nv))
        traj = []

        def update(joint_indices, matrix, error, rest=None):
            positions = self._position_ids[joint_indices]
            current = data.qpos[positions]
            damping = (0.008 if rest is not None else 0.005) ** 2
            force = matrix.T @ error
            if rest is not None:
                force += damping * (rest - current)
            delta = np.linalg.solve(matrix.T @ matrix + damping * np.eye(len(joint_indices)), force)
            data.qpos[positions] = np.clip(current + np.clip(delta, -0.14, 0.14),
                                           limits_low[joint_indices], self._joint_high[joint_indices])

        for frame, root_frame in enumerate(self.root_frames):
            mujoco.mju_mat2Quat(root_frame[3:], torso[frame].ravel())
            data.qpos[root:root + 7] = root_frame
            data.qpos[self._position_ids[index["head"]]] = np.clip(
                head[frame], self._joint_low[index["head"]], self._joint_high[index["head"]]
            )
            for _ in range(16):
                mujoco.mj_kinematics(self.model, data)
                mujoco.mj_comPos(self.model, data)
                foot_error = feet[frame] - data.site_xpos[self._foot_sites]
                rotation = data.site_xmat[self._foot_sites].reshape(2, 3, 3)
                rotation_error = 0.5 * np.cross(rotation.transpose(0, 2, 1),
                                                foot_rotation[frame].transpose(0, 2, 1)).sum(axis=1)
                upper_error = upper[frame] * upper_length - (data.xpos[elbow] - data.xpos[shoulder])
                lower_error = lower[frame] * lower_length - (data.geom_xpos[forearm] - data.xpos[elbow])
                for side in range(2):
                    mujoco.mj_jacSite(self.model, data, jac[0], jac[1], int(self._foot_sites[side]))
                    columns = self._velocity_ids[leg[side]]
                    matrix = np.vstack((jac[0][:, columns], 0.012 * jac[1][:, columns]))
                    error = np.concatenate((foot_error[side], 0.012 * rotation_error[side]))
                    update(leg[side], matrix, error, leg_rest[side])

                    mujoco.mj_jacBody(self.model, data, jac[0], None, int(shoulder[side]))
                    mujoco.mj_jacBody(self.model, data, jac[1], None, int(elbow[side]))
                    mujoco.mj_jacGeom(self.model, data, jac[2], None, int(forearm[side]))
                    columns = self._velocity_ids[arm[side]]
                    matrix = np.vstack(((jac[1] - jac[0])[:, columns], (jac[2] - jac[1])[:, columns]))
                    error = np.concatenate((upper_error[side], lower_error[side]))
                    update(arm[side], matrix, error)

            mujoco.mj_kinematics(self.model, data)
            sole_rotations = data.geom_xmat[self._sole_geoms].reshape(-1, 3, 3)
            half_height = (np.abs(sole_rotations[:, 2, :]) * self.model.geom_size[self._sole_geoms]).sum(axis=1)
            bottom = data.geom_xpos[self._sole_geoms, 2] - half_height
            root_frame[2] += max(0.0, -float(bottom.min()))
            traj.append(data.qpos[self._position_ids].copy())
        return np.stack(traj)

    def _source_motion(self):
        return sample_motion(self.dt)

    def _index(self, step):
        return min(step, len(self._trajectory) - 1)

    def _reference(self, step):
        return self._trajectory[self._index(step)]

    def _foot_error(self, step):
        return self.foot_frames[self._index(step)] - self.data.site_xpos[self._foot_sites]

    def _balance_error(self, position, xy_velocity):
        target = self.root_frames[self._index(self._steps), :2]
        previous = self.root_frames[max(0, self._steps - 1), :2]
        return np.linalg.norm(position[:2] - target), np.linalg.norm(xy_velocity - (target - previous) / self.dt)

    def _orientation_reward(self, rotation):
        pose = self.root_frames[self._index(self._steps), 3:]
        mujoco.mju_quat2Mat(self._reference_rotation, pose)
        similarity = np.sum(self._reference_rotation.reshape(3, 3) * rotation)
        return 0.3 + 0.1 * similarity

    def _observation(self):
        return np.concatenate(
            (super()._observation(), 10.0 * self._foot_error(self._steps + 1).ravel()), dtype=np.float32,
        )

    def _reward(self, action, position, xy_velocity, rotation, fallen):
        motion_reward = super()._reward(action, position, xy_velocity, rotation, fallen)
        error = self._foot_error(self._steps) * [1, 1, 2]
        return motion_reward + 1.6 * np.exp(-650.0 * np.mean(np.square(error)))

    def step(self, action):
        if self.assist:
            # A bounded virtual pelvis harness for the first stage of contact training.
            target = self.root_frames[self._index(self._steps + 1)]
            velocity = (target[:3] - self.root_frames[self._steps, :3]) / self.dt
            root = self.data.qpos[self._root_qpos:self._root_qpos + 7]
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY,
                                     self._trunk_id, self._velocity, 0)
            mujoco.mju_subQuat(self._angular_error, target[3:], root[3:])
            rotation = self.data.xmat[self._trunk_id].reshape(3, 3)
            force = 235 * (target[:3] - root[:3]) + 13 * (velocity - self._velocity[3:])
            torque = 7 * (rotation @ self._angular_error) - 0.32 * self._velocity[:3]
            self.data.xfrc_applied[self._trunk_id] = self.assist * np.concatenate(
                (np.clip(force, -15.0, 15.0), np.clip(torque, -1.6, 1.6))
            )
        return super().step(action)


gym.register(id="MicrobanMotto-v0", entry_point=MicrobanMocapEnv)
