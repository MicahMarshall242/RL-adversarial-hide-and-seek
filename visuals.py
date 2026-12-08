"""
Pygame renderer for the hide & seek world. Everything is drawn procedurally (no image files).

 - grass world with soft colour variation, tufts and flowers
 - walls and ice drawn as merged organic blobs
 - food = chicken drumsticks, traps = jaw traps
 - hider = blue token with "H", seeker = red token with "S" (small triangle shows facing)
 - fog of war for human players, plus an HUD with energy bars
The static terrain is drawn once per map and cached; only items that change are redrawn each frame.
"""
from __future__ import annotations

import math
import os

import numpy as np
import numpy.typing as npt
import pygame

from gridworld import DIRS, FOOD, HIDER, ICE, SEEKER, TRAP, WALL, Cell, HideSeekEnv

Color = tuple[int, int, int]
Palette = dict[str, Color]                 # keys: fill, edge, hi, lo

WALL_COL: Palette = dict(fill=(112, 118, 130), edge=(50, 54, 64), hi=(152, 158, 170), lo=(88, 92, 104))
ICE_COL: Palette = dict(fill=(172, 226, 247), edge=(96, 158, 200), hi=(238, 250, 255), lo=(140, 200, 230))
AGENT_COL: dict[str, tuple[Color, Color]] = {HIDER: ((64, 124, 232), (24, 56, 130)), SEEKER: ((228, 64, 64), (120, 24, 24))}
FOG: Color = (12, 14, 18)
HUD_BG: Color = (28, 32, 38)


class Renderer:
    def __init__(self, env: HideSeekEnv, mode: str) -> None:
        if mode == "rgb_array":
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        pygame.init()
        self.mode: str = mode
        self.n: int = env.cfg.size
        self.cell: int = max(8, min(28, 900 // self.n))
        self.world_px: int = self.n * self.cell
        self.bar: int = 64
        self.W: int = max(self.world_px, 460)
        self.ox: int = (self.W - self.world_px) // 2
        size = (self.W, self.world_px + self.bar)
        self.screen: pygame.Surface
        if mode == "human":
            # SCALED stretches the fixed-size picture to fit the screen (keeps aspect ratio), so fullscreen just works
            self.screen = pygame.display.set_mode(size, pygame.FULLSCREEN | pygame.SCALED)
            pygame.display.set_caption("Hide & Seek")
        else:
            self.screen = pygame.Surface(size)
        self.font: pygame.font.Font = pygame.font.Font(None, 24)
        self.font_small: pygame.font.Font = pygame.font.Font(None, 21)
        self.letter_font: pygame.font.Font = pygame.font.Font(None, max(14, int(self.cell * 1.1)))
        self._make_sprites()
        self._map_id: int | None = None
        self._static: pygame.Surface | None = None

    # ------------------------------------------------------------------ sprites
    def _make_sprites(self) -> None:
        S = 128
        # chicken drumstick, drawn pointing right then rotated so the bone points down-left
        d = pygame.Surface((S, S), pygame.SRCALPHA)
        bone, bone_edge = (248, 242, 226), (150, 140, 120)
        pygame.draw.rect(d, bone_edge, (70, 51, 42, 20))
        pygame.draw.circle(d, bone_edge, (114, 50), 13)
        pygame.draw.circle(d, bone_edge, (114, 72), 13)
        pygame.draw.rect(d, bone, (72, 55, 40, 12))
        pygame.draw.circle(d, bone, (114, 52), 9)
        pygame.draw.circle(d, bone, (114, 70), 9)
        pygame.draw.ellipse(d, (108, 54, 16), (6, 22, 86, 78))
        pygame.draw.ellipse(d, (208, 124, 48), (11, 27, 76, 68))
        pygame.draw.ellipse(d, (170, 90, 30), (30, 60, 52, 30))
        pygame.draw.ellipse(d, (240, 176, 100), (22, 34, 38, 22))
        d = pygame.transform.rotate(d, 225)
        d = d.subsurface(d.get_bounding_rect()).copy()
        scale = self.cell * 1.1 / max(d.get_size())
        self.food: pygame.Surface = pygame.transform.smoothscale(d, (max(4, int(d.get_width() * scale)), max(4, int(d.get_height() * scale))))

        # jaw trap
        t = pygame.Surface((S, S), pygame.SRCALPHA)
        c = (S // 2, S // 2)
        pygame.draw.circle(t, (46, 30, 22), c, 60)
        pygame.draw.circle(t, (24, 15, 11), c, 46)
        for i in range(10):
            a = 2 * math.pi * i / 10
            p1 = (c[0] + 60 * math.cos(a - 0.2), c[1] + 60 * math.sin(a - 0.2))
            p2 = (c[0] + 60 * math.cos(a + 0.2), c[1] + 60 * math.sin(a + 0.2))
            tip = (c[0] + 24 * math.cos(a), c[1] + 24 * math.sin(a))
            pygame.draw.polygon(t, (210, 210, 220), (p1, p2, tip))
            pygame.draw.polygon(t, (110, 110, 124), (p1, p2, tip), 3)
        pygame.draw.circle(t, (150, 40, 30), c, 9)
        tsz = max(6, int(self.cell * 0.92))
        self.trap: pygame.Surface = pygame.transform.smoothscale(t, (tsz, tsz))

        self.letters: dict[str, pygame.Surface] = {}
        for name, ch in ((HIDER, "H"), (SEEKER, "S")):
            self.letters[name] = self.letter_font.render(ch, True, (255, 255, 255))

    # ------------------------------------------------------------------ static terrain
    @staticmethod
    def _noise(rng: np.random.Generator, k: int, size: int, c0: Color, c1: Color) -> pygame.Surface:
        t = rng.random((k, k, 1))
        arr = (np.array(c0) * (1 - t) + np.array(c1) * t).astype(np.uint8)
        return pygame.transform.smoothscale(pygame.surfarray.make_surface(arr), (size, size))

    def _build_static(self, env: HideSeekEnv) -> None:
        n, px = self.n, self.world_px
        rng = np.random.default_rng(env.map_id * 7919 + 13)
        # grass: blend two noise layers in numpy, so no alpha surfaces are needed
        a = pygame.surfarray.array3d(self._noise(rng, max(3, n // 6), px, (70, 150, 62), (106, 178, 86))).astype(np.float32)
        b = pygame.surfarray.array3d(self._noise(rng, n, px, (78, 156, 66), (100, 174, 82))).astype(np.float32)
        surf = pygame.surfarray.make_surface((a * 0.57 + b * 0.43).astype(np.uint8))
        self._tufts(surf, rng)
        base = env.base_grid
        self._blobs(surf, rng, [(int(x[0]), int(x[1])) for x in np.argwhere(base == ICE)], ICE_COL, sparkle=True)
        self._blobs(surf, rng, [(int(x[0]), int(x[1])) for x in np.argwhere(base == WALL)], WALL_COL, sparkle=False)
        self._static, self._map_id = surf, env.map_id

    def _tufts(self, surf: pygame.Surface, rng: np.random.Generator) -> None:
        cell, px, n = self.cell, self.world_px, self.n
        for _ in range(int(n * n * 1.6)):
            x, y = rng.uniform(0, px), rng.uniform(0, px)
            col = (58, 128, 50) if rng.random() < 0.5 else (122, 194, 98)
            h = cell * rng.uniform(0.16, 0.32)
            for dx in (-0.4, 0.0, 0.4):
                pygame.draw.line(surf, col, (x, y), (x + dx * h * 1.3, y - h), 1)
        flowers = [(255, 255, 255), (255, 226, 96), (255, 170, 200), (200, 170, 255)]
        for _ in range(int(n * n * 0.1)):
            x, y = rng.uniform(2, px - 2), rng.uniform(2, px - 2)
            pygame.draw.circle(surf, flowers[int(rng.integers(len(flowers)))], (x, y), max(1, cell // 9))

    def _blobs(self, surf: pygame.Surface, rng: np.random.Generator, cells: list[Cell], pal: Palette,
               sparkle: bool) -> None:
        if not cells:
            return
        cell = self.cell
        info: dict[Cell, tuple[float, float, float]] = {}     # cell -> (centre x, centre y, radius)
        for (r, c) in cells:
            info[(r, c)] = ((c + 0.5 + rng.uniform(-0.1, 0.1)) * cell, (r + 0.5 + rng.uniform(-0.1, 0.1)) * cell,
                            cell * rng.uniform(0.62, 0.8))
        ow = max(2, cell // 9)

        def shapes(target: pygame.Surface, grow: float, color: Color, dx: float = 0.0, dy: float = 0.0) -> None:
            for (r, c), (cx, cy, rad) in info.items():
                pygame.draw.circle(target, color, (cx + dx, cy + dy), rad + grow)
                for nb in ((r, c + 1), (r + 1, c)):
                    if nb in info:
                        cx2, cy2, rad2 = info[nb]
                        width = max(2, int(2 * (min(rad, rad2) * 0.9 + grow)))
                        pygame.draw.line(target, color, (cx + dx, cy + dy), (cx2 + dx, cy2 + dy), width)

        shapes(surf, ow, (44, 96, 46), cell * 0.12, cell * 0.17)      # solid dark-green drop shadow
        shapes(surf, ow, pal["edge"])
        shapes(surf, 0, pal["fill"])
        for (r, c), (cx, cy, rad) in info.items():
            if rng.random() < 0.55:
                pygame.draw.circle(surf, pal["hi"], (cx - rad * 0.28, cy - rad * 0.3), max(1, rad * rng.uniform(0.2, 0.4)))
            if rng.random() < 0.5:
                ang, dist = rng.uniform(0, 2 * math.pi), rad * rng.uniform(0.1, 0.55)
                pygame.draw.circle(surf, pal["lo"], (cx + dist * math.cos(ang), cy + dist * math.sin(ang)),
                                   max(1, rad * rng.uniform(0.1, 0.22)))
            if sparkle and rng.random() < 0.3:
                s = max(2, cell * 0.16)
                pygame.draw.line(surf, (255, 255, 255), (cx - s, cy), (cx + s, cy), 1)
                pygame.draw.line(surf, (255, 255, 255), (cx, cy - s), (cx, cy + s), 1)

    # ------------------------------------------------------------------ frame
    def draw(self, env: HideSeekEnv, fog_for: str | None = None,
             caption: str | None = None) -> npt.NDArray[np.uint8] | None:
        if self._map_id != env.map_id:
            self._build_static(env)
        assert self._static is not None            # built above for this map
        cell, n = self.cell, self.n
        world = self._static.copy()

        for r, c in np.argwhere(env.grid == TRAP):
            world.blit(self.trap, (c * cell + (cell - self.trap.get_width()) // 2,
                                   r * cell + (cell - self.trap.get_height()) // 2))
        for r, c in np.argwhere(env.grid == FOOD):
            world.blit(self.food, (c * cell + (cell - self.food.get_width()) // 2,
                                   r * cell + (cell - self.food.get_height()) // 2))

        if fog_for:
            R = env.cfg.view_range[fog_for]
            fr, fc = env.state[fog_for]["pos"]
        for name in (SEEKER, HIDER):
            st = env.state[name]
            r, c = st["pos"]
            if fog_for and name != fog_for and max(abs(r - fr), abs(c - fc)) > R:
                continue
            self._agent(world, name, r, c, st["facing"], st["stall"] > 0)

        if fog_for:
            x0, x1 = max(0, fc - R) * cell, min(n, fc + R + 1) * cell
            y0, y1 = max(0, fr - R) * cell, min(n, fr + R + 1) * cell
            px = self.world_px
            for rect in ((0, 0, px, y0), (0, y1, px, px - y1), (0, y0, x0, y1 - y0), (x1, y0, px - x1, y1 - y0)):
                pygame.draw.rect(world, FOG, rect)
            pygame.draw.rect(world, (250, 244, 200), (x0, y0, x1 - x0, y1 - y0), 2)

        self.screen.fill(HUD_BG)
        self.screen.blit(world, (self.ox, 0))
        self._hud(env, fog_for, caption)
        if self.mode == "human":
            pygame.display.flip()
            return None
        frame: npt.NDArray[np.uint8] = np.transpose(pygame.surfarray.array3d(self.screen), (1, 0, 2))
        return frame

    def _agent(self, world: pygame.Surface, name: str, r: int, c: int, facing: int, stalled: bool) -> None:
        cell = self.cell
        cx, cy, rad = (c + 0.5) * cell, (r + 0.5) * cell, cell * 0.44
        fill, edge = AGENT_COL[name]
        shadow = pygame.Surface((int(cell * 1.2), int(cell * 0.6)), pygame.SRCALPHA)
        pygame.draw.ellipse(shadow, (0, 0, 0, 80), shadow.get_rect())
        world.blit(shadow, (cx - shadow.get_width() / 2, cy + rad * 0.55))
        dr, dc = DIRS[facing]
        px, py = dc, dr
        tip = (cx + px * (rad + cell * 0.24), cy + py * (rad + cell * 0.24))
        b1 = (cx + px * rad * 0.8 - py * cell * 0.16, cy + py * rad * 0.8 + px * cell * 0.16)
        b2 = (cx + px * rad * 0.8 + py * cell * 0.16, cy + py * rad * 0.8 - px * cell * 0.16)
        pygame.draw.polygon(world, edge, (tip, b1, b2))
        pygame.draw.circle(world, edge, (cx, cy), rad + 2)
        pygame.draw.circle(world, fill, (cx, cy), rad)
        letter = self.letters[name]
        world.blit(letter, (cx - letter.get_width() / 2, cy - letter.get_height() / 2 + 1))
        if stalled:
            pygame.draw.circle(world, (255, 212, 60), (cx, cy), rad + 4, 3)

    def _energy_bar(self, x: int, y: int, w: int, label: str, value: int, maxv: int) -> None:
        self.screen.blit(self.font_small.render(f"{label}  {value}/{maxv}", True, (230, 232, 236)), (x, y))
        by, bh = y + 18, 12
        pygame.draw.rect(self.screen, (60, 66, 74), (x, by, w, bh), border_radius=3)
        frac = max(0.0, min(1.0, value / maxv))
        col = (226, 80, 70) if frac <= 0.25 else (240, 190, 60) if frac <= 0.5 else (96, 200, 100)
        if frac > 0:
            pygame.draw.rect(self.screen, col, (x, by, max(3, int(w * frac)), bh), border_radius=3)
        if maxv <= 30:
            for i in range(1, maxv):
                xx = x + w * i / maxv
                pygame.draw.line(self.screen, (40, 44, 50), (xx, by), (xx, by + bh - 1), 1)

    def _hud(self, env: HideSeekEnv, fog_for: str | None, caption: str | None) -> None:
        y0 = self.world_px + 6
        maxe = env.cfg.max_energy
        bw = 150
        if fog_for and not env.show_both_energy:
            self._energy_bar(12, y0, bw, "Your energy", env.state[fog_for]["energy"], maxe)
        else:
            self._energy_bar(12, y0, bw, "Hider energy", env.state[HIDER]["energy"], maxe)
            self._energy_bar(12 + bw + 20, y0, bw, "Seeker energy", env.state[SEEKER]["energy"], maxe)
        step = self.font.render(f"step {env.t}/{env.cfg.max_steps}", True, (230, 232, 236))
        self.screen.blit(step, (self.W - step.get_width() - 12, y0 + 4))
        if caption:
            self.screen.blit(self.font_small.render(caption, True, (190, 196, 204)), (12, y0 + 40))

    def close(self) -> None:
        pygame.quit()