"""Multi-object 2D navigation environment with natural language commands (Mini-VLA)."""

from __future__ import annotations

import math
import numpy as np
from PIL import Image, ImageDraw


OBJECTS = [
    {
        "id": 0,
        "name": "kirmizi_daire",
        "commands": [
            "kirmizi daireye git",
            "kirmizi topa ilerle",
            "kirmiziyi bul",
            "kirmizi hedefe sur",
        ],
    },
    {
        "id": 1,
        "name": "yesil_kare",
        "commands": [
            "yesil kareye git",
            "yesil kutuya ilerle",
            "yesili bul",
            "yesil hedefe sur",
        ],
    },
    {
        "id": 2,
        "name": "mor_elmas",
        "commands": [
            "mor elmasa git",
            "mor baklavaya ilerle",
            "moru bul",
            "mor hedefe sur",
        ],
    },
]


class Nav2DVLAEnv:
    """2D top-down map with 3 objects (red circle, green square, purple diamond) + language goal."""

    def __init__(self, img_size: int = 128, dt: float = 0.1) -> None:
        self.img_size = img_size
        self.dt = dt
        self.max_v = 0.35
        self.max_w = 2.5
        self.goal_radius = 0.10

        self.rx = 0.0
        self.ry = 0.0
        self.theta = 0.0
        self.obj_pos: list[tuple[float, float]] = [(0.5, 0.5), (-0.5, 0.5), (0.0, -0.5)]
        self.target_id = 0
        self.command = OBJECTS[0]["commands"][0]

    def reset(
        self,
        rng: np.random.Generator,
        target_id: int | None = None,
        command: str | None = None,
    ) -> tuple[np.ndarray, str, int]:
        # Sample 4 well-separated points: robot + 3 objects
        pts: list[tuple[float, float]] = []
        while len(pts) < 4:
            cand = (float(rng.uniform(-0.78, 0.78)), float(rng.uniform(-0.78, 0.78)))
            if all(math.hypot(cand[0] - p[0], cand[1] - p[1]) >= 0.42 for p in pts):
                pts.append(cand)

        self.rx, self.ry = pts[0]
        self.obj_pos = pts[1:]
        self.theta = float(rng.uniform(-math.pi, math.pi))

        self.target_id = int(rng.integers(0, 3)) if target_id is None else int(target_id)
        if command is None:
            cmds = OBJECTS[self.target_id]["commands"]
            self.command = cmds[int(rng.integers(0, len(cmds)))]
        else:
            self.command = command

        return self.render(), self.command, self.target_id

    def goal_pos(self) -> tuple[float, float]:
        return self.obj_pos[self.target_id]

    def distance_to_goal(self) -> float:
        gx, gy = self.goal_pos()
        return math.hypot(gx - self.rx, gy - self.ry)

    def expert_action(self) -> tuple[float, float]:
        gx, gy = self.goal_pos()
        dx = gx - self.rx
        dy = gy - self.ry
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
        px = (x + 1.0) * 0.5 * (self.img_size - 1)
        py = (y + 1.0) * 0.5 * (self.img_size - 1)
        return px, py

    def render(self) -> np.ndarray:
        """Return (3, H, W) uint8 RGB image with 3 objects + oriented blue robot."""
        s = self.img_size
        img = Image.new("RGB", (s, s), (245, 245, 245))
        draw = ImageDraw.Draw(img)
        draw.rectangle([1, 1, s - 2, s - 2], outline=(180, 180, 180), width=2)

        r = max(5, s // 17)

        # Object 0: Red Circle
        x0, y0 = self._to_px(*self.obj_pos[0])
        draw.ellipse([x0 - r, y0 - r, x0 + r, y0 + r], fill=(220, 45, 45), outline=(140, 20, 20), width=1)

        # Object 1: Green Square
        x1, y1 = self._to_px(*self.obj_pos[1])
        draw.rectangle([x1 - r, y1 - r, x1 + r, y1 + r], fill=(35, 175, 70), outline=(15, 105, 40), width=1)

        # Object 2: Purple Diamond
        x2, y2 = self._to_px(*self.obj_pos[2])
        d = r * 1.15
        draw.polygon(
            [(x2, y2 - d), (x2 + d, y2), (x2, y2 + d), (x2 - d, y2)],
            fill=(145, 55, 215),
            outline=(85, 25, 135),
        )

        # Blue oriented robot triangle + yellow nose
        rx_px, ry_px = self._to_px(self.rx, self.ry)
        nose_len = s * 0.085
        back_len = s * 0.055
        side_angle = 2.45
        p_nose = (rx_px + nose_len * math.cos(self.theta), ry_px + nose_len * math.sin(self.theta))
        p_left = (rx_px + back_len * math.cos(self.theta + side_angle), ry_px + back_len * math.sin(self.theta + side_angle))
        p_right = (rx_px + back_len * math.cos(self.theta - side_angle), ry_px + back_len * math.sin(self.theta - side_angle))
        draw.polygon([p_nose, p_left, p_right], fill=(35, 105, 225), outline=(15, 50, 130))

        r_tip = max(2, s // 48)
        draw.ellipse([p_nose[0] - r_tip, p_nose[1] - r_tip, p_nose[0] + r_tip, p_nose[1] + r_tip], fill=(250, 210, 40))

        arr = np.asarray(img, dtype=np.uint8)
        return np.transpose(arr, (2, 0, 1))
