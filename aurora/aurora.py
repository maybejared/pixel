import math
from pathlib import Path
import sys

import numpy as np
import pygame

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import app

COLS, ROWS = 100, 76
CELL_W, CELL_H = 10, 16
WIDTH, HEIGHT = COLS * CELL_W, ROWS * CELL_H
FPS, LOOP = 30, 20
HORIZON = 44
GLYPHS = " .:i|1~-*+^"
X = np.linspace(-1, 1, COLS)
Y = np.arange(ROWS)[:, None]
RNG = np.random.default_rng(5)
GRAIN = RNG.random((ROWS, COLS))
STAR_Y = RNG.integers(0, HORIZON - 1, 220)
STAR_X = RNG.integers(0, COLS, 220)
STAR_PHASE = RNG.uniform(0, math.tau, 220)
STAR_RATE = RNG.integers(1, 6, 220)
RIDGE = 42 - 0.9 * X + 0.65 * np.sin(4 * X) + 0.35 * np.sin(21 * X)
TREES = 44 - RNG.choice([0, 0.8, 1.5, 2], COLS) * (
    np.sin(20 * X) + 0.6 * np.sin(46 * X) > -0.35
)


def smooth(value):
    value = np.clip(value, 0, 1)
    return value * value * (3 - 2 * value)


def activity(phase):
    return min(1.0, 0.23 + 0.67 * pulse(phase, 0.2, 3.4)
               + 0.62 * pulse(phase, 2.65, 2.5) + 0.76 * pulse(phase, 4.10, 5.5))


def pulse(phase, center, sharpness):
    return math.exp(sharpness * (math.cos(phase - center) - 1))


def curtains(t):
    phase = math.tau * t / LOOP
    strength = activity(phase)
    light = np.zeros((ROWS, COLS, 3))
    for index, (level, height, gain) in enumerate(((20, 16, 0.8), (32, 18, 1.0), (40, 7, 0.55))):
        wave = 2.65 * X + phase * (1 - 2 * (index % 2)) + index
        fold = np.sin(1.85 * X - phase + index * 2)
        bend = np.tanh(6 * fold)
        amplitude = 3.8 if index < 2 else 0.65
        hem = level + amplitude * (0.8 * np.sin(wave) + 0.45 * bend)
        above = hem - Y
        fine = (0.5 + 0.5 * np.sin(68 * X + 4 * np.sin(wave) - 3 * phase)) ** 4
        rays = 0.30 + 0.70 * (0.5 + 0.5 * np.sin(19 * X + 4 * fold + phase)) ** 5
        flare = rays * (0.65 + 1.1 * np.exp(-5 * fold**2))
        normalized = above / (height * (0.6 + 0.55 * rays))
        body = (0.25 + 0.75 * np.exp(-2.6 * np.maximum(normalized, 0)))
        body *= smooth(above / 1.4) * (1 - smooth((normalized - 0.35) / 0.65))
        body *= (0.3 + fine + flare) * flare
        crown = smooth((normalized - 0.25) / 0.6)
        surge = pulse(phase, 4.10, 18) * np.exp(-((X + 0.15 - 0.5 * index) / 0.40) ** 2)
        red = crown * smooth((np.cos(5 * X + phase + index) - 0.65) / 0.35)
        tint = np.array([0.04, 0.82, 0.57]) + crown[..., None] * [0.16, -0.44, 0.20]
        tint += red[..., None] * [0.75, -0.15, -0.28] + (crown * surge)[..., None] * [3.0, 0.2, 1.3]
        edge = np.exp(-((above - 0.15) / 0.69) ** 2)
        light += strength * gain * (
            body[..., None] * (1.35 + 1.5 * surge[:, None]) * tint
            + edge[..., None] * (1.4 + surge[:, None]) * [0.17, 0.96, 1.07]
        )
    return 1 - np.exp(-light)


def frame(t):
    phase = math.tau * t / LOOP
    light = curtains(t)
    sky = np.clip(Y / HORIZON, 0, 1)
    background = np.broadcast_to(
        np.array([8, 17, 38]) + sky[..., None] ** 1.6 * [9, 31, 36],
        (ROWS, COLS, 3),
    ).copy()
    glyph = np.where(GRAIN > 0.53, 1, 0)
    glyph[GRAIN > 0.89] = 2
    ink = np.broadcast_to([43, 65, 95], background.shape).copy()
    lit = light.max(axis=2)
    active = lit > 0.075
    glyph[active] = np.clip((lit[active] * 10 + 1).astype(int), 1, 5)
    ink[active] = np.clip(ink[active] + 360 * light[active], 0, 255)
    blink = 0.5 + 0.5 * np.sin(STAR_PHASE + STAR_RATE * phase)
    glyph[STAR_Y, STAR_X] = np.where(blink > 0.67, 8 + (blink > 0.84), 1)
    ink[STAR_Y, STAR_X] = (72 + 150 * blink[:, None]) * np.array([0.85, 0.94, 1])
    background += 174 * light

    ridge = (Y >= RIDGE) & (Y < HORIZON)
    trees = (Y >= TREES) & (Y < HORIZON + 1)
    background[ridge] = [13, 28, 39]
    glyph[ridge] = 6
    ink[ridge] = [36, 59, 75]
    background[trees] = [5, 14, 22]
    glyph[trees] = 10
    ink[trees] = [21, 39, 53]

    depth = (Y[HORIZON:] - HORIZON + 4) / (ROWS - HORIZON + 4)
    world_x = X / depth
    world_z = 2.5 / depth
    drift = 0.55 * np.sin(phase)
    roughness = (
        np.sin(3.8 * world_z + 2 * np.sin(1.3 * world_x) + drift)
        + 0.68 * np.sin(6.5 * world_x + 0.7 * world_z)
        + 0.40 * np.sin(12 * world_x - 5 * world_z - drift)
    )
    snow = smooth((roughness - 0.1) / 0.65)
    column = np.clip(np.arange(COLS) + 1.7 * np.sin(world_z + 4 * X + phase), 0, COLS - 1)
    left = column.astype(int)
    fraction = (column - left)[..., None]
    reflected_row = np.clip(HORIZON - 1 - 1.25 * (Y[HORIZON:] - HORIZON), 0, HORIZON).astype(int)
    right = np.minimum(left + 1, COLS - 1)
    reflection = light[reflected_row, left] * (1 - fraction) + light[reflected_row, right] * fraction
    reflection *= (1 - 0.70 * snow[..., None]) * (1 - 0.36 * depth[..., None])
    background[HORIZON:] = [9, 24, 42] + snow[..., None] * [32, 56, 79] + 136 * reflection
    glyph[HORIZON:] = np.where(snow > 0.5, np.where(GRAIN[HORIZON:] > 0.5, 7, 6), 2)
    visible = reflection.max(axis=2) > 0.085
    glyph[HORIZON:][visible] = np.where(GRAIN[HORIZON:][visible] > 0.62, 5, 4)
    frost = (GRAIN[HORIZON:] > 0.997) & (snow > 0.4)
    glyph[HORIZON:][frost] = 9
    ink[HORIZON:] = [30, 54, 81] + snow[..., None] * [52, 70, 84] + 280 * reflection
    ink[HORIZON:][frost] = [174, 218, 242]
    background[HORIZON:HORIZON + 2] //= 2
    ink[HORIZON:HORIZON + 2] //= 2
    return glyph, np.clip(ink, 0, 255).astype(np.uint8), np.clip(background, 0, 255).astype(np.uint8)


class Renderer:
    def __init__(self):
        font = pygame.font.SysFont("menlo,dejavusansmono,monospace", 15)
        self.hud = pygame.font.SysFont("menlo,dejavusansmono,monospace", 16)
        self.atlas = np.zeros((len(GLYPHS), CELL_W, CELL_H), dtype=np.uint16)
        for index, char in enumerate(GLYPHS):
            cell = pygame.Surface((CELL_W, CELL_H))
            stamp = font.render(char, True, "white")
            cell.blit(stamp, stamp.get_rect(center=cell.get_rect().center))
            self.atlas[index] = pygame.surfarray.array3d(cell)[..., 0]
        self.output = pygame.Surface((WIDTH, HEIGHT))
        self.base = pygame.Surface((WIDTH, HEIGHT))

    def draw(self, t):
        t %= LOOP
        glyph, ink, background = frame(t)
        base = pygame.surfarray.make_surface(background.transpose(1, 0, 2))
        base = pygame.transform.smoothscale(base, (COLS * 3, ROWS * 3))
        base = pygame.transform.gaussian_blur(base, 1)
        pygame.transform.smoothscale(base, (WIDTH, HEIGHT), self.base)
        pixels = pygame.surfarray.array3d(self.base).reshape(COLS, CELL_W, ROWS, CELL_H, 3)
        alpha = self.atlas[glyph.T][..., None].transpose(0, 2, 1, 3, 4)
        color = ink.transpose(1, 0, 2)[:, None, :, None, :].astype(np.uint16)
        pixels = (pixels * (255 - alpha) + alpha * color) // 255
        pygame.surfarray.blit_array(self.output, pixels.reshape(WIDTH, HEIGHT, 3))
        phase = math.tau * t / LOOP
        stars = np.count_nonzero(glyph[:HORIZON] == 8) + np.count_nonzero(glyph[:HORIZON] == 9)
        status = f"aurora {activity(phase):.0%}     stars {stars}"
        for index, line in enumerate((status, f"letters {np.count_nonzero(glyph):,}")):
            label = self.hud.render(line, True, (175, 203, 222))
            self.output.blit(label, (22, HEIGHT - 54 + 22 * index))
        timer = self.hud.render(f"• t {t:05.2f}s", True, (161, 237, 208))
        self.output.blit(timer, (WIDTH - 22 - timer.get_width(), 18))
        return self.output


def main():
    app.run(Renderer, "Aurora", FPS, LOOP, Path(__file__).with_name("aurora_capture"))


if __name__ == "__main__":
    main()
