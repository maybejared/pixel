from pathlib import Path
import sys

import numpy as np
import pygame

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import app

SIZE = 1078, 1300
CELL_W, CELL_H = 7, 10
COLS, ROWS = SIZE[0] // CELL_W, SIZE[1] // CELL_H
FPS, LOOP = 30, 20
TAU = 2 * np.pi
RAMP = " .,:;!|/()rcnuvxzQO0%8B$@"
GLYPHS = RAMP + "*+o~\\-'"
GRID_Y, GRID_X = np.indices((ROWS, COLS))
X, Y = (GRID_X + 0.5) * CELL_W, (GRID_Y + 0.5) * CELL_H
GROUND = 839


class MaleniaScene:
    star_tint = (0.72, 0.26, 0.20)
    mote_tint = (136, 44, 25)

    def __init__(self):
        layers = pygame.image.load(Path(__file__).with_name("malenia_layers.png"))
        channels = pygame.surfarray.array3d(layers)
        metal = channels[..., 1].astype(float) / 255
        steel = (metal[..., None] * [209, 214, 224]).astype(np.uint8)
        armor = pygame.surfarray.make_surface(steel)
        reduced = pygame.transform.smoothscale(armor, (COLS, ROWS))
        self.armor = pygame.surfarray.array3d(reduced).transpose(1, 0, 2)
        rng = np.random.default_rng(41)
        self.grain = rng.random((ROWS, COLS))
        self.variation = rng.uniform(0, TAU, (ROWS, COLS))
        self.stars = (self.grain > 0.981) & (Y < GROUND)
        self.star_speed = rng.integers(3, 23, (ROWS, COLS))
        self.depth = np.sort(rng.random(940) ** 0.82)
        self.grass_x = rng.uniform(-60, SIZE[0] + 50, len(self.depth))
        self.grass_y = GROUND + (SIZE[1] + 60 - GROUND) * self.depth
        self.grass_height = rng.uniform(0.48, 1.20, len(self.depth)) * (11 + 135 * self.depth**1.6)
        self.grass_lean = rng.uniform(-31, 23, len(self.depth))
        self.grass_step = np.linspace(0, 1, 17)
        self.motes = rng.uniform(0, 1, (192, 4))
        self.mote_speed = rng.integers(1, 4, len(self.motes))
        self.mote_rate = rng.integers(5, 12, len(self.motes))
        reduced = pygame.transform.smoothscale(layers, (COLS, ROWS))
        self.cloth = pygame.surfarray.array3d(reduced)[..., 0].T / 255
        self.cape_freedom = np.clip((Y - 315) / 690, 0, 1)
        self.cape_freedom *= 0.42 + 0.58 * np.clip(np.abs(X - 530) / 420, 0, 1)

    def plot(self, glyph, ink, x, y, marks, color):
        col, row = np.floor(x / CELL_W).astype(int), np.floor(y / CELL_H).astype(int)
        visible = (col >= 0) & (col < COLS) & (row >= 0) & (row < ROWS)
        glyph[row[visible], col[visible]] = marks[visible]
        ink[row[visible], col[visible]] = color[visible]

    def material(self, glyph, ink, light, color, phase):
        visible = light > 0.085
        density = light[visible] ** 0.62 * (len(RAMP) - 1)
        shimmer = 1.6 * np.sin(self.variation[visible] + 11 * phase)
        texture = 5.0 * (self.grain[visible] - 0.5)
        glyph[visible] = np.clip((density + shimmer + texture).astype(int), 1, len(RAMP) - 1)
        ink[visible] = np.clip(color[visible] * (0.72 + 0.55 * self.grain[visible, None]), 0, 255)

    def field(self, glyph, ink, phase, wind):
        breeze = np.sin(0.011 * self.grass_x - 3 * phase + self.depth * 4)
        bend = self.grass_lean + (6 + 40 * self.depth) * (0.55 * breeze - 0.61 * wind)
        step = self.grass_step[None, :]
        xs = self.grass_x[:, None] + bend[:, None] * step**2
        ys = self.grass_y[:, None] - self.grass_height[:, None] * step
        slope = (2 * bend / self.grass_height)[:, None] * step
        marks = np.where(slope < -0.38, GLYPHS.index("\\"), GLYPHS.index("|"))
        marks = np.where(slope > 0.38, GLYPHS.index("/"), marks)
        marks[:, -1] = GLYPHS.index("'")
        light = 0.31 + 0.68 * self.depth[:, None] + 0.16 * step + breeze[:, None] * 0.08
        green = light[..., None] * np.array([53, 68, 48])
        self.plot(glyph, ink, xs, ys, marks, green)

    def drift(self, glyph, ink, cycle, foreground):
        initial_x, initial_y, sway, spin = self.motes.T
        select = (spin > 0.70) == foreground
        x = SIZE[0] + 45 - (SIZE[0] + 90) * ((initial_x + self.mote_speed * cycle) % 1)
        angle = TAU * (self.mote_rate * cycle + sway)
        y = initial_y * SIZE[1] + (7 + 21 * sway) * np.sin(angle)
        shapes = np.array([GLYPHS.index(mark) for mark in ".o~-'"])
        marks = shapes[((cycle * self.mote_rate + spin) * len(shapes)).astype(int) % len(shapes)]
        light = 0.28 + 0.45 * np.cos(angle + spin)**2 + 0.15 * foreground
        tint = light[:, None] * self.mote_tint
        self.plot(glyph, ink, x[select], y[select], marks[select], tint[select])

    def cape(self, glyph, ink, phase, wind):
        ripple = 0.011 * X - 0.013 * Y + 4 * phase
        shift_x = self.cape_freedom * (2.5 * np.sin(ripple) + 3.1 * (wind - 0.5))
        shift_y = self.cape_freedom * (2.0 * np.cos(ripple) + 0.65 * np.sin(2 * ripple + phase))
        source_x = np.clip(GRID_X + shift_x, 0, COLS - 1)
        source_y = np.clip(GRID_Y + shift_y, 0, ROWS - 1)
        left, top = source_x.astype(int), source_y.astype(int)
        right, bottom = np.minimum(left + 1, COLS - 1), np.minimum(top + 1, ROWS - 1)
        dx, dy = source_x - left, source_y - top
        upper = (1 - dx) * self.cloth[top, left] + dx * self.cloth[top, right]
        lower = (1 - dx) * self.cloth[bottom, left] + dx * self.cloth[bottom, right]
        cloth = (1 - dy) * upper + dy * lower
        light = np.clip(cloth * (1.28 + 0.24 * np.cos(ripple)), 0, 1)
        self.material(glyph, ink, light, light[..., None] ** 0.72 * [235, 30, 16], phase)

    def frame(self, t):
        cycle = t / LOOP
        phase = TAU * cycle
        wind = 0.5 - 0.5 * np.cos(3 * phase)
        glyph = np.zeros((ROWS, COLS), dtype=np.intp)
        ink = np.zeros((ROWS, COLS, 3), dtype=np.uint8)
        star = 0.55 + 0.45 * np.cos(self.variation + self.star_speed * phase)
        glyph[self.stars] = np.where(star[self.stars] > 0.79, GLYPHS.index("+"), GLYPHS.index("."))
        ink[self.stars] = (26 + 85 * star[self.stars, None]) * self.star_tint
        self.field(glyph, ink, phase, wind)
        self.drift(glyph, ink, cycle, foreground=False)
        self.cape(glyph, ink, phase, wind)

        armor_light = self.armor.max(axis=2) / 205
        reflected = np.sin(0.12 * X + 0.075 * Y + 3 * phase)
        tone = np.clip(armor_light * (1.01 + 0.17 * reflected), 0, 1)
        armor_color = self.armor * (1.40 + 0.20 * reflected[..., None])
        self.material(glyph, ink, tone, armor_color, phase)
        self.drift(glyph, ink, cycle, foreground=True)
        return glyph, ink, wind


class Renderer:
    def __init__(self):
        self.scene = MaleniaScene()
        self.output = pygame.Surface(SIZE)
        font = pygame.font.SysFont("menlo,dejavusansmono,monospace", 10)
        self.hud = pygame.font.SysFont("menlo,dejavusansmono,monospace", 16)
        self.atlas = np.empty((len(GLYPHS), CELL_W, CELL_H), dtype=np.uint16)
        for index, char in enumerate(GLYPHS):
            cell = pygame.Surface((CELL_W, CELL_H))
            stamp = font.render(char, True, "white")
            cell.blit(stamp, stamp.get_rect(center=cell.get_rect().center))
            self.atlas[index] = pygame.surfarray.array3d(cell)[..., 0]

    def draw(self, t):
        t %= LOOP
        glyph, ink, wind = self.scene.frame(t)
        alpha = self.atlas[glyph.T].transpose(0, 2, 1, 3)
        colors = ink.transpose(1, 0, 2)[:, None, :, None, :]
        pixels = (alpha[..., None] * colors // 255).astype(np.uint8)
        pygame.surfarray.blit_array(self.output, pixels.reshape(*SIZE, 3))
        glow = pygame.transform.smoothscale(self.output, (SIZE[0] // 4, SIZE[1] // 4))
        glow = pygame.transform.gaussian_blur(glow, 2)
        self.output.blit(pygame.transform.smoothscale(glow, SIZE), (0, 0), special_flags=pygame.BLEND_ADD)
        status = f"wind {wind:>4.0%}     letters {np.count_nonzero(glyph):,}"
        self.output.blit(self.hud.render(status, True, (150, 162, 148)), (23, SIZE[1] - 35))
        timer = self.hud.render(f"• t {t:05.2f}s", True, (215, 181, 130))
        self.output.blit(timer, (SIZE[0] - timer.get_width() - 23, 18))
        return self.output


def main():
    app.run(Renderer, "Malenia", FPS, LOOP, Path(__file__).with_name("malenia_capture"))


if __name__ == "__main__":
    main()
