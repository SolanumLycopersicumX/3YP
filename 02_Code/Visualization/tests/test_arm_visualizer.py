import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from arm_visualizer import ArmVisualizer


class FakeConfig:
    def __init__(self, step_size, use_gui, **kwargs):
        self.step_size = step_size
        self.use_gui = use_gui
        for key, value in kwargs.items():
            setattr(self, key, value)


class FakeEnv:
    def __init__(self, config, render_mode):
        self.config = config
        self.render_mode = render_mode
        self.y = 0.0
        self.z = 0.0
        self.closed = False

    def reset(self):
        self.y = 0.0
        self.z = 0.0
        return np.array([self.y, self.z], dtype=float)

    def step(self, action):
        if action == 0:
            self.y += self.config.step_size
        elif action == 1:
            self.y -= self.config.step_size
        elif action == 2:
            self.z += self.config.step_size
        elif action == 3:
            self.z -= self.config.step_size
        return np.array([self.y, self.z], dtype=float), 0.0, False, False, {}

    def render(self):
        return np.zeros((12, 16, 3), dtype=np.uint8)

    def close(self):
        self.closed = True


class FailingEnv:
    def __init__(self, config, render_mode):
        raise RuntimeError("pybullet unavailable")


class StepFailingEnv(FakeEnv):
    def step(self, action):
        raise RuntimeError("step failed")


def _write_minimal_urdf(path: Path, name: str) -> None:
    path.write_text(
        f"""<?xml version="1.0"?>
<robot name="{name}">
  <link name="base_link">
    <visual>
      <geometry>
        <box size="0.05 0.05 0.05"/>
      </geometry>
    </visual>
    <collision>
      <geometry>
        <box size="0.05 0.05 0.05"/>
      </geometry>
    </collision>
  </link>
  <link name="tip_link">
    <visual>
      <origin xyz="0 0 0.1"/>
      <geometry>
        <box size="0.03 0.03 0.03"/>
      </geometry>
    </visual>
    <collision>
      <origin xyz="0 0 0.1"/>
      <geometry>
        <box size="0.03 0.03 0.03"/>
      </geometry>
    </collision>
  </link>
  <joint name="fixed_tip" type="fixed">
    <parent link="base_link"/>
    <child link="tip_link"/>
    <origin xyz="0 0 0.1"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )


class TestArmVisualizer(unittest.TestCase):
    def test_fake_env_updates_trajectory_and_frame(self):
        visualizer = ArmVisualizer(env_cls=FakeEnv, cfg_cls=FakeConfig, step_size=0.1)

        visualizer.reset()
        frame = visualizer.step(2)

        self.assertEqual(frame.arm_rgb.shape, (12, 16, 3))
        self.assertEqual(frame.arm_rgb.dtype, np.uint8)
        self.assertEqual(frame.trajectory_yz[-1], (0.0, 0.1))

    def test_missing_default_so101_urdf_uses_kuka_fallback_model(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            missing_urdf = Path(temp_dir) / "missing.urdf"
            with patch("arm_visualizer.default_so101_urdf_path", return_value=missing_urdf):
                visualizer = ArmVisualizer(env_cls=FakeEnv, cfg_cls=FakeConfig, step_size=0.1)

        visualizer.reset()
        config = visualizer.env.config

        self.assertIsNone(config.urdf_path)
        self.assertEqual(config.arm_model, "KUKA iiwa")

    def test_passes_so101_urdf_and_camera_controls_to_pybullet_config(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            urdf_path = Path(temp_dir) / "so101.urdf"
            urdf_path.write_text("<robot name='so101'></robot>", encoding="utf-8")
            visualizer = ArmVisualizer(
                env_cls=FakeEnv,
                cfg_cls=FakeConfig,
                step_size=0.1,
                urdf_path=urdf_path,
                camera_yaw=120.0,
                camera_pitch=-20.0,
                camera_distance=1.4,
                camera_target=(0.1, 0.2, 0.3),
            )

            visualizer.reset()
            config = visualizer.env.config

            self.assertEqual(config.urdf_path, str(urdf_path))
            self.assertEqual(config.camera_yaw, 120.0)
            self.assertEqual(config.camera_pitch, -20.0)
            self.assertEqual(config.camera_distance, 1.4)
            self.assertEqual(config.camera_target, (0.1, 0.2, 0.3))
            self.assertEqual(config.arm_model, "SO-101")

    def test_fallback_without_env_still_tracks_actions(self):
        visualizer = ArmVisualizer(env_cls=FailingEnv, cfg_cls=FakeConfig, step_size=0.03)

        visualizer.reset()
        frame = visualizer.step(0)

        self.assertIsNone(frame.arm_rgb)
        self.assertEqual(frame.trajectory_yz[-1], (0.03, 0.0))
        self.assertEqual(frame.status["arm_mode"], "fallback")

    def test_loader_failure_uses_fallback_frame(self):
        visualizer = ArmVisualizer()

        with patch("arm_visualizer.load_pybullet_env", side_effect=ImportError("missing pybullet")):
            frame = visualizer.reset()

        self.assertIsNone(frame.arm_rgb)
        self.assertEqual(frame.status["arm_mode"], "fallback")
        self.assertIn("missing pybullet", frame.status["error"])

    def test_invalid_action_raises_without_changing_trajectory(self):
        visualizer = ArmVisualizer(env_cls=FakeEnv, cfg_cls=FakeConfig, step_size=0.1)
        visualizer.reset()
        trajectory_len = len(visualizer.trajectory_yz)

        with self.assertRaises(ValueError):
            visualizer.step(99)

        self.assertEqual(len(visualizer.trajectory_yz), trajectory_len)

    def test_step_failure_degrades_to_fallback_frame(self):
        visualizer = ArmVisualizer(env_cls=StepFailingEnv, cfg_cls=FakeConfig, step_size=0.1)
        visualizer.reset()

        frame = visualizer.step(2)

        self.assertIsNone(frame.arm_rgb)
        self.assertEqual(frame.status["arm_mode"], "fallback")
        self.assertIn("step failed", frame.status["error"])
        self.assertIsNone(visualizer.env)

    def test_real_pybullet_envs_keep_bodies_in_their_own_clients(self):
        try:
            import pybullet as pb
        except ImportError:
            self.skipTest("pybullet is not installed")

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            first_urdf = temp_path / "first.urdf"
            second_urdf = temp_path / "second.urdf"
            _write_minimal_urdf(first_urdf, "first_robot")
            _write_minimal_urdf(second_urdf, "second_robot")

            first = ArmVisualizer(urdf_path=first_urdf)
            second = ArmVisualizer(urdf_path=second_urdf)
            self.addCleanup(first.close)
            self.addCleanup(second.close)

            first.reset()
            second.reset()

            def body_names(client_id):
                names = []
                for body_index in range(pb.getNumBodies(physicsClientId=client_id)):
                    body_id = pb.getBodyUniqueId(body_index, physicsClientId=client_id)
                    name = pb.getBodyInfo(body_id, physicsClientId=client_id)[1].decode("utf-8")
                    if name not in {"", "plane"}:
                        names.append(name)
                return names

            self.assertEqual(body_names(first.env._client), ["first_robot"])
            self.assertEqual(body_names(second.env._client), ["second_robot"])


if __name__ == "__main__":
    unittest.main()
