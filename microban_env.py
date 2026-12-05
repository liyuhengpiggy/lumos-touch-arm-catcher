from pathlib import Path
from time import perf_counter, sleep

import gymnasium as gym
import mujoco
import mujoco.viewer
import numpy as np


MODELS = Path(__file__).resolve().parent / "models"
SCENE = MODELS / "mjcf" / "scene.xml"
URDF = MODELS / "urdf" / "robot.urdf"

# Standing joint angles from the upstream Microban neutral pose, in degrees.
NEUTRAL_DEG = {
    "head": 0,
    "right_shoulder_pitch": 10,
    "right_shoulder_roll": -10,
    "right_elbow": -20,
    "right_hip_yaw": 0,
    "right_hip_roll": -5,
    "right_hip_pitch": -10,
    "right_knee": 0,
    "right_ankle_pitch": 0,
    "right_ankle_roll": 5,
    "left_shoulder_pitch": 10,
    "left_shoulder_roll": 10,
    "left_elbow": -20,
    "left_hip_yaw": 0,
    "left_hip_roll": 5,
    "left_hip_pitch": -10,
    "left_knee": 0,
    "left_ankle_pitch": 0,
    "left_ankle_roll": -5,
}


class MicrobanEnv(gym.Env):
    """Flat-ground forward velocity tracking with the Rhoban Microban model."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}
    FRAME_SKIP = 10
    PHYSICS_DT = 0.002
    ACTION_SCALE = 0.50  # rad
    KP = 3.0  # Nm/rad
    KD = 0.055  # Nm s/rad, in addition to MJCF joint damping
    TORQUE_LIMIT = 0.64  # Nm, approximate XL330 current-limited torque

    def __init__(self, target_speed=0.18, episode_steps=500, render_mode=None):
        super().__init__()
        if not np.isfinite(target_speed) or target_speed < 0:
            raise ValueError("target_speed must be finite and nonnegative")
        if episode_steps < 1:
            raise ValueError("episode_steps must be positive")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render mode: {render_mode}")
        self.target_speed = target_speed
        self.episode_steps = episode_steps
        self.render_mode = render_mode
        # Python handles Windows Unicode paths. MuJoCo reads the original files from its VFS.
        scene_dir = SCENE.parent
        assets = {"robot.xml": (scene_dir / "robot.xml").read_bytes()}
        assets.update({
            path.relative_to(scene_dir).as_posix(): path.read_bytes()
            for path in (scene_dir / "assets").glob("*.stl")
        })
        self.model = mujoco.MjModel.from_xml_string(SCENE.read_text(encoding="utf-8"), assets=assets)
        self.model.opt.timestep = self.PHYSICS_DT
        self.data = mujoco.MjData(self.model)
        self.dt = self.model.opt.timestep * self.FRAME_SKIP

        joint_ids = self.model.actuator_trnid[:, 0]
        self.joint_names = tuple(self.model.joint(int(joint)).name for joint in joint_ids)
        self._position_ids = self.model.jnt_qposadr[joint_ids]
        self._velocity_ids = self.model.jnt_dofadr[joint_ids]
        self._joint_low, self._joint_high = self.model.jnt_range[joint_ids].T
        self._home = np.deg2rad([NEUTRAL_DEG[name] for name in self.joint_names])
        self._trunk_id = self.model.body("trunk").id
        root = self.model.joint("trunk_freejoint")
        self._root_position = slice(root.qposadr.item(), root.qposadr.item() + 3)
        self._sole_geoms = [
            self.model.geom(f"{side}_foot_collision_{index}").id
            for side in ("left", "right")
            for index in range(1, 7)
        ]
        self._body_velocity = np.zeros(6)
        self._last_action = np.zeros(self.model.nu)

        self.action_space = gym.spaces.Box(-1.0, 1.0, (self.model.nu,), np.float32)
        # Height, body-frame up and velocities, heading, command, joints and previous action.
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, (13 + 3 * self.model.nu,), np.float32
        )
        self._renderer = None
        self._viewer = None
        self._last_frame = 0.0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self._steps = 0
        self._last_action.fill(0)
        noise = self.np_random.uniform(-0.01, 0.01, size=self.model.nu)
        self.data.qpos[self._position_ids] = np.clip(
            self._home + noise, self._joint_low, self._joint_high
        )

        # Place the lowest corner of either sole just above the floor.
        mujoco.mj_kinematics(self.model, self.data)
        sole_rotation = self.data.geom_xmat[self._sole_geoms].reshape(-1, 3, 3)
        vertical_half_extent = (
            np.abs(sole_rotation[:, 2, :]) * self.model.geom_size[self._sole_geoms]
        ).sum(axis=1)
        bottom = self.data.geom_xpos[self._sole_geoms, 2] - vertical_half_extent
        self.data.qpos[self._root_position][2] += 0.001 - float(bottom.min())
        mujoco.mj_forward(self.model, self.data)
        if self.render_mode == "human":
            self.render()
        return self._observation(), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError(f"Expected a finite action of shape {self.action_space.shape}")
        action = np.clip(action, -1.0, 1.0)
        target = np.clip(self._joint_targets(action), self._joint_low, self._joint_high)
        position = self.data.qpos[self._root_position]
        old_xy = position[:2].copy()
        for _ in range(self.FRAME_SKIP):
            error = target - self.data.qpos[self._position_ids]
            torque = self.KP * error - self.KD * self.data.qvel[self._velocity_ids]
            self.data.ctrl[:] = np.clip(torque, -self.TORQUE_LIMIT, self.TORQUE_LIMIT)
            mujoco.mj_step(self.model, self.data)
        # Update Cartesian quantities at the integrated state for reward and observation.
        mujoco.mj_forward(self.model, self.data)
        self._steps += 1

        xy_velocity = (position[:2] - old_xy) / self.dt
        rotation = self.data.xmat[self._trunk_id].reshape(3, 3)
        upright = float(rotation[2, 2])
        fallen = bool(position[2] < 0.105 or upright < 0.65)
        reward = self._reward(action, position, xy_velocity, rotation, fallen)
        self._last_action[:] = action
        info = {
            "x_position": float(position[0]),
            "y_position": float(position[1]),
            "x_velocity": float(xy_velocity[0]),
            "height": float(position[2]),
            "upright": upright,
        }
        if self.render_mode == "human":
            self.render()
        return self._observation(), float(reward), fallen, self._steps >= self.episode_steps, info

    def _joint_targets(self, action):
        return self._home + self.ACTION_SCALE * action

    def _reward(self, action, position, xy_velocity, rotation, fallen):
        x_velocity, y_velocity = xy_velocity
        speed_error = x_velocity - self.target_speed
        tracking = np.exp(-((speed_error / 0.16) ** 2))
        action_change = np.mean(np.square(action - self._last_action))
        effort = np.mean(np.square(self.data.ctrl / self.TORQUE_LIMIT))
        return (
            2.0 * tracking + 0.35 + 0.25 * rotation[2, 2] + 0.2 * rotation[0, 0]
            - 0.45 * abs(y_velocity) - 0.08 * action_change - 0.04 * effort
            - float(fallen)
        )

    def _observation(self):
        rotation = self.data.xmat[self._trunk_id].reshape(3, 3)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_BODY,
            self._trunk_id, self._body_velocity, 1,
        )
        return np.concatenate(
            (
                [self.data.qpos[self._root_position][2]],
                rotation[2],
                0.2 * self._body_velocity[:3],
                self._body_velocity[3:],
                rotation[:2, 0],
                [self.target_speed],
                self.data.qpos[self._position_ids] - self._home,
                0.1 * self.data.qvel[self._velocity_ids],
                self._last_action,
            ),
            dtype=np.float32,
        )

    def _set_camera(self, camera):
        camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        camera.trackbodyid = self._trunk_id
        camera.lookat[:] = self.data.xpos[self._trunk_id]
        camera.distance = 0.62
        camera.azimuth = 150
        camera.elevation = -16

    @property
    def viewer_is_running(self):
        return self._viewer is not None and self._viewer.is_running()

    def render(self):
        if self.render_mode == "human":
            if self._viewer is None:
                self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
                with self._viewer.lock():
                    self._set_camera(self._viewer.cam)
                    self._viewer.opt.geomgroup[3] = 0  # hide collision boxes
                    self._viewer.opt.sitegroup[3] = 0
            if self.viewer_is_running:
                sleep(max(0.0, self.dt - (perf_counter() - self._last_frame)))
                self._viewer.sync()
                self._last_frame = perf_counter()
        elif self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, width=640, height=480)
                self._camera = mujoco.MjvCamera()
                self._set_camera(self._camera)
                self._scene_options = mujoco.MjvOption()
                self._scene_options.geomgroup[3] = 0
                self._scene_options.sitegroup[3] = 0
            self._renderer.update_scene(self.data, self._camera, self._scene_options)
            return self._renderer.render()

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


gym.register(id="MicrobanWalk-v0", entry_point=MicrobanEnv)
