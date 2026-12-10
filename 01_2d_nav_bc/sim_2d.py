"""Minimal 2D top-down robot navigation environment for Behavior Cloning."""

from __future__ import annotations

import math
import numpy as np
from PIL import Image, ImageDraw


class Nav2DEnv:
    """2D robot (x, y, theta) navigating to a goal (gx, gy) in [-1, +1]^2."""

    def __init__(self, img_size: int = 128, dt: float = 0.1) -> None:
        self.img_size = img_size
        self.dt = dt
        self.max_v = 0.35
        self.max_w = 2.5
        self.goal_radius = 0.08

        self.rx = 0.0
        self.ry = 0.0
        self.theta = 0.0
        self.gx = 0.5
        self.gy = 0.5

    def reset(self, rng: np.random.Generator) -> np.ndarray:
        while True:
            self.rx = float(rng.uniform(-0.8, 0.8))
            self.ry = float(rng.uniform(-0.8, 0.8))
            self.gx = float(rng.uniform(-0.8, 0.8))
            self.gy = float(rng.uniform(-0.8, 0.8))
            if math.hypot(self.gx - self.rx, self.gy - self.ry) >= 0.45:
                break
        self.theta = float(rng.uniform(-math.pi, math.pi))
        return self.render()

    def distance_to_goal(self) -> float:
        return math.hypot(self.gx - self.rx, self.gy - self.ry)

    def expert_action(self) -> tuple[float, float]:
        """Proportional controller returning (linear_x in [0, 1], angular_z in [-1, 1])."""
        dx = self.gx - self.rx
        dy = self.gy - self.ry
        dist = math.hypot(dx, dy)
        target_angle = math.atan2(dy, dx)
        angle_err = math.atan2(
            math.sin(target_angle - self.theta),
            math.cos(target_angle - self.theta),
        )

        angular_z = float(np.clip(2.0 * angle_err / math.pi, -1.0, 1.0))
        alignment = max(0.0, math.cos(angle_err))
        linear_x = float(np.clip(2.0 * dist * alignment, 0.0, 1.0))
        return linear_x, angular_z

    def step(self, linear_x: float, angular_z: float) -> tuple[np.ndarray, bool]:
        lin = float(np.clip(linear_x, -1.0, 1.0))
        ang = float(np.clip(angular_z, -1.0, 1.0))

        self.theta += ang * self.max_w * self.dt
        self.theta = math.atan2(math.sin(self.theta), math.cos(self.theta))
        self.rx = float(np.clip(self.rx + lin * self.max_v * math.cos(self.theta) * self.dt, -0.92, 0.92))
        self.ry = float(np.clip(self.ry + lin * self.max_v * math.sin(self.theta) * self.dt, -0.92, 0.92))

        done = self.distance_to_goal() < self.goal_radius
        return self.render(), done

    def _to_px(self, x: float, y: float) -> tuple[float, float]:
        # World x in [-1, 1] -> left to right; y in [-1, 1] -> top to bottom
        px = (x + 1.0) * 0.5 * (self.img_size - 1)
        py = (y + 1.0) * 0.5 * (self.img_size - 1)
        return px, py

    def render(self) -> np.ndarray:
        """Return (3, H, W) uint8 RGB top-down map image."""
        s = self.img_size
        img = Image.new("RGB", (s, s), (245, 245, 245))
        draw = ImageDraw.Draw(img)

        # Map border
        draw.rectangle([1, 1, s - 2, s - 2], outline=(180, 180, 180), width=2)

        # Red goal circle
        gx_px, gy_px = self._to_px(self.gx, self.gy)
        r_goal = max(4, s // 18)
        draw.ellipse(
            [gx_px - r_goal, gy_px - r_goal, gx_px + r_goal, gy_px + r_goal],
            fill=(220, 45, 45),
            outline=(140, 20, 20),
            width=1,
        )

        # Blue oriented robot triangle (long nose shows heading theta)
        rx_px, ry_px = self._to_px(self.rx, self.ry)
        nose_len = s * 0.085
        back_len = s * 0.055
        side_angle = 2.45

        p_nose = (
            rx_px + nose_len * math.cos(self.theta),
            ry_px + nose_len * math.sin(self.theta),
        )
        p_left = (
            rx_px + back_len * math.cos(self.theta + side_angle),
            ry_px + back_len * math.sin(self.theta + side_angle),
        )
        p_right = (
            rx_px + back_len * math.cos(self.theta - side_angle),
            ry_px + back_len * math.sin(self.theta - side_angle),
        )
        draw.polygon([p_nose, p_left, p_right], fill=(35, 105, 225), outline=(15, 50, 130))

        # Bright yellow dot on the nose tip for extra heading clarity
        r_tip = max(2, s // 48)
        draw.ellipse(
            [p_nose[0] - r_tip, p_nose[1] - r_tip, p_nose[0] + r_tip, p_nose[1] + r_tip],
            fill=(250, 210, 40),
        )

        arr = np.asarray(img, dtype=np.uint8)  # (H, W, 3)
        return np.transpose(arr, (2, 0, 1))    # (3, H, W)
