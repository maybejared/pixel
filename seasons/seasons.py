from pathlib import Path
import sys

import numpy as np
import pygame

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import app

COLS, ROWS = 136, 120
CELL_W, CELL_H = 6, 8
SIZE = COLS * CELL_W, ROWS * CELL_H
FPS, LOOP = 30, 32
TAU = 2 * np.pi
Y, X = np.indices((ROWS, COLS))
LAND = 88 + 2 * np.sin(X / 26) - 0.033 * X
SHADOW = np.exp(-((X - 125 + (Y - 89) * 2.4) / (19 + (Y - 88).clip(0) * 0.85))**4)
RAMP = " .,:;-+=*ox%#@"
GLYPHS = RAMP + "|/~"
PALETTES = np.array([
    # Sky, haze, mountain, lake, shore, bark, canopy, flower.
    [(105, 154, 133), (255, 227, 182), (81, 122, 103), (35, 151, 153),
     (52, 113, 72), (102, 71, 60), (105, 177, 86), (255, 161, 188)],
    [(93, 152, 99), (250, 242, 157), (69, 111, 74), (19, 156, 156),
     (80, 129, 49), (102, 79, 54), (90, 155, 57), (247, 219, 116)],
    [(123, 144, 102), (255, 232, 151), (82, 115, 80), (21, 146, 161),
     (218, 187, 70), (67, 44, 27), (210, 76, 13), (255, 183, 51)],
    [(24, 40, 68), (171, 201, 224), (88, 115, 147), (52, 78, 110),
     (124, 155, 179), (84, 76, 85), (137, 170, 198), (215, 237, 250)],
], dtype=float)
SEASONS = ("SPRING", "SUMMER", "AUTUMN", "WINTER")


def smooth(value):
    value = np.clip(value, 0, 1)
    return value * value * (3 - 2 * value)


def timeline(t):
    position = (t % LOOP) / (LOOP / 4)
    current = int(position)
    blend = smooth((position - current - 0.35) / 0.65)
    weights = np.zeros(4)
    weights[current] = 1 - blend
    weights[(current + 1) % 4] = blend
    return weights


def curve(start, control, end, steps):
    t = np.linspace(0, 1, steps)[:, None]
    return (1 - t)**2 * start + 2 * (1 - t) * t * control + t**2 * end


class Scene:
    def __init__(self):
        rng = np.random.default_rng(17)
        self.grain = rng.random((ROWS, COLS))
        self.grass = rng.random((1100, 5))
        self.weather = rng.random((4, 420, 5))
        self.tree, tips = self.make_tree(rng)
        crown = np.full_like(self.grain, -np.inf)
        for cx, cy, width, height in ((5, 19, 28, 16), (34, 7, 26, 21),
                                       (61, 2, 34, 19), (89, 8, 27, 18),
                                       (115, 17, 29, 20), (133, 5, 20, 23),
                                       (28, 24, 21, 13), (75, 12, 30, 15)):
            distance = ((X - cx) / width)**2 + ((Y - cy) / height)**2
            crown = np.maximum(crown, 1 - distance)
        turbulence = 0.18 * np.sin(X / 6 + Y / 8) + 0.12 * np.sin(X / 3 - Y / 4)
        self.crown = crown + turbulence
        self.fronds = np.column_stack((np.r_[rng.uniform(4, 59, 43), rng.uniform(102, 120, 9)],
                                       rng.uniform(13, 29, 52),
                                       rng.uniform(8, 41, 52), rng.random(52)))
        roots = tips[rng.integers(len(tips), size=4200)]
        scatter = rng.normal(0, 1, (len(roots), 2)) * [3.7, 2.5]
        self.leaves = roots + scatter
        self.leaf_traits = rng.random((len(roots), 4))

    @staticmethod
    def make_tree(rng):
        tree = pygame.Surface((COLS, ROWS))
        pygame.draw.polygon(tree, (115, 0, 0), [(15, 94), (22, 86), (26, 59),
                            (25, 38), (20, 22), (19, 12), (27, 9), (35, 35),
                            (34, 58), (33, 81), (39, 93), (30, 91), (25, 95)])
        pygame.draw.lines(tree, (184, 0, 0), False,
                          [(23, 88), (28, 71), (30, 53), (28, 33), (23, 17)], 2)
        tips = []
        limbs = [
            ((29, 54), (43, 39), (86, 32), 5),
            ((30, 43), (36, 24), (70, 14), 4),
            ((26, 34), (16, 23), (-5, 25), 4),
            ((25, 27), (27, 13), (46, 5), 4),
            ((31, 48), (54, 25), (105, 22), 5),
            ((28, 37), (54, 12), (88, 7), 4),
        ]
        for start, control, end, width in limbs:
            branch = curve(np.array(start), np.array(control), np.array(end), 32)
            for index, point in enumerate(branch):
                diameter = max(1, int(width * (1 - index / len(branch)) + 1))
                pygame.draw.circle(tree, (148, 0, 0), point, diameter // 2 + 1)
            for point in branch[7::3]:
                dx, dy = rng.uniform(4, 17), rng.uniform(5, 16)
                end = point + [dx, -dy]
                twig = curve(point, point + [dx * 0.65, -2], end, 12)
                pygame.draw.aalines(tree, (134, 0, 0), False, twig.tolist())
                tips.extend(twig[4::2])
                droop = int(rng.integers(2, 12))
                tips.extend(end + [j * 0.16, j] for j in range(droop))
        bark = pygame.surfarray.array3d(tree)[..., 0].T
        shifted = np.zeros_like(bark)
        shifted[:, 17:] = bark[:, ::-1][:, :-17]
        tips = np.array(tips)
        tips[:, 0] = COLS + 16 - tips[:, 0]
        return shifted / 255, tips

    def plot(self, x, y, color, chars):
        x, y = np.rint(x).astype(int), np.rint(y).astype(int)
        visible = (x >= 0) & (x < COLS) & (y >= 0) & (y < ROWS)
        self.ink[y[visible], x[visible]] = color[visible]
        self.glyph[y[visible], x[visible]] = np.asarray(chars)[visible]

    def shade(self, mask, color, density):
        self.glyph[mask] = np.clip((density[mask] * (len(RAMP) - 1)).astype(int), 0, len(RAMP) - 1)
        self.ink[mask] = np.clip(np.broadcast_to(color, (*X.shape, 3))[mask], 0, 255)

    def landscape(self, palette, phase, winter):
        sky, haze, mountain, lake, shore, _, _, _ = palette
        mist = np.exp(-((Y - 56) / 37)**2) * (0.58 + 0.33 * X / COLS)
        cloud = np.sin(X / 20 + 0.4 * np.sin(2 * phase) + Y / 7)
        cloud *= np.cos(Y / 5 - X / 44)
        self.shade(Y < 64, sky + (haze - sky) * mist[..., None],
                   0.43 + mist * 0.27 + cloud * 0.11 + self.grain * 0.15)
        for height, depth in ((35, 0.98), (46, 0.80), (55, 0.50)):
            ridge = height + 6 * np.sin(X / (16 + height / 6) + height)
            ridge += 4 * np.sin(X / 9 + height) + 1.6 * np.cos(X / 3.9)
            slopes = (Y >= ridge) & (Y < 65)
            self.shade(slopes, mountain * depth, 0.55 + 0.23 * self.grain)
        water = (Y >= 62) & (Y < LAND)
        ripple = np.sin(2.7 * Y + 0.09 * X + np.sin(X / 13 - 6 * phase) * 2 + 7 * phase)
        reflection = np.exp(-((X - 40 + 5 * ripple) / (9 + (Y - 62).clip(0) / 2))**2)
        glint = (0.5 + 0.5 * ripple)**7 * reflection
        self.shade(water, lake + glint[..., None] * haze * 0.84,
                   0.41 + 0.20 * self.grain + 0.12 * ripple + 0.45 * glint)
        streak = water & (ripple > 0.65) & (glint < 0.32)
        self.glyph[streak] = GLYPHS.index("~")
        bank = Y >= LAND
        trail = np.exp(-((X - 81 - (Y - 90) * 0.9) / (5 + (Y - 83).clip(0) * 0.3))**2)
        shade = 0.48 + 0.42 * self.grain + 0.28 * trail + 0.14 * np.sin(X / 8 - Y / 5)
        snow = smooth((winter - 0.12 - 0.45 * self.grain - 0.14 * np.sin(X / 8 + Y / 4)) / 0.35)
        shade *= 1.2 - SHADOW * (0.87 - 0.52 * winter)
        ground = shore * shade[..., None] + snow[..., None] * [70, 76, 80]
        self.shade(bank, ground, 0.42 + 0.34 * self.grain + 0.18 * snow)
        edge = bank & (Y < LAND + 1.3)
        self.shade(edge, shore * 1.13, 0.63 + self.grain * 0.23)

    def vegetation(self, palette, weights, phase):
        spring, summer, autumn, winter = weights
        shore, bark, canopy, flower = palette[4:]
        x, y, lean, size, seed = self.grass.T
        ground_x = x * (COLS - 1)
        ground_y = 92 + y * (ROWS - 93)
        height = (1 + size * (2 + y * 4)) * (1 - 0.87 * winter)
        wind = np.sin(ground_x / 17 - 6 * phase + y * 3)
        active = seed > winter * 0.86
        shade = 1 - SHADOW[ground_y.astype(int), ground_x.astype(int)] * (0.84 - 0.49 * winter)
        color = ((0.73 + 0.54 * seed) * shade)[active, None] * shore
        for fraction in (0.3, 0.7, 1.0):
            marks = np.where(wind[active] + lean[active] > 0.55, "/", "|")
            self.plot((ground_x + fraction**2 * wind * height * 0.6)[active],
                      (ground_y - height * fraction)[active], color,
                      [GLYPHS.index(mark) for mark in marks])
        blooms = (seed < 0.14 * spring) & (y > 0.2)
        self.plot(ground_x[blooms], (ground_y - height)[blooms],
                  np.broadcast_to(flower, (blooms.sum(), 3)), np.full(blooms.sum(), GLYPHS.index("*")))

        self.shade(self.tree > 0, bark * (0.32 + self.tree[..., None] * 1.60),
                   self.tree * 0.97 + self.grain * 0.39)
        frost = (self.tree > 0) & (np.roll(self.tree, 1, axis=0) == 0) & (self.grain < winter * 0.79)
        self.shade(frost, flower * (0.28 + 0.55 * winter), self.grain * 0.17 + winter * 0.57)
        foliage = 0.80 * spring + summer + 0.93 * autumn
        ripple = np.sin(X / 9 + Y / 8 - 5 * phase)
        texture = self.crown + ripple * 0.035 + self.grain * 0.22
        canopy_mask = texture > 1.02 - 0.93 * foliage + 0.65 * winter**4
        light = smooth(0.22 + 0.39 * np.sin(X / 10 - Y / 8)
                       + 0.39 * np.cos(X / 18 + Y / 9) + 0.27 * self.grain)
        color = canopy * (0.28 + 0.58 * light[..., None]) + flower * light[..., None] * 0.53
        self.shade(canopy_mask, color, 0.39 + 0.49 * light + 0.18 * self.grain)
        strand_x, strand_y, length, seed = self.fronds.T
        step = np.linspace(0, 1, 27)
        active = seed < foliage
        sx, sy = strand_x[active, None], strand_y[active, None]
        frond = length[active, None] * (0.55 + 0.45 * foliage)
        bend = 2.6 * step**2 * np.sin(sx / 10 - phase * 6)
        y = sy + frond * step
        colors = np.broadcast_to(canopy * 0.55 + flower * 0.44, (*y.shape, 3))
        marks = np.broadcast_to(np.where((np.arange(len(step)) % 4 == 0) | (step > 0.74),
                                             GLYPHS.index(","), GLYPHS.index("|")), y.shape)
        self.plot((sx + bend).ravel(), y.ravel(), colors.reshape(-1, 3), marks.ravel())

        x, y = self.leaves.T
        seed, light, shape, offset = self.leaf_traits.T
        available = 0.66 * spring + 0.98 * summer + 0.58 * autumn
        active = seed < available
        wind = np.sin(7 * phase + x / 14 + y / 11)
        color = canopy + (flower - canopy) * smooth((light - 0.48) / 0.42)[:, None] * (0.8 * spring + 0.6 * autumn + 0.28)
        color *= 0.56 + 0.93 * offset[:, None]
        color = np.clip(color, 0, 255)
        marks = np.array([GLYPHS.index(char) for char in ";ox*+"])
        self.plot((x + wind * (0.6 + shape * 1.4))[active], (y + wind * 0.76)[active],
                  color[active], marks[(shape[active] * len(marks)).astype(int)])

    def swing(self, phase):
        sway = np.sin(13 * phase) + 0.25 * np.sin(7 * phase)
        for anchor, top in ((70, 22), (93, 22)):
            y = np.linspace(top, 80, 85)
            x = anchor + (y - top) / (80 - top) * sway * 3.5
            self.plot(x, y, np.tile([195, 171, 128], (len(y), 1)),
                      np.full(len(y), GLYPHS.index("|")))
        x = np.arange(69, 95) + sway * 3.5
        self.plot(x, np.full(len(x), 80), np.tile([201, 155, 102], (len(x), 1)),
                  np.full(len(x), GLYPHS.index("=")))

    def particles(self, weights, cycle):
        settings = (
            ((255, 171, 207), ".,*", 0.48),
            ((209, 230, 129), ".+*", 0.17),
            ((252, 143, 52), ",o~", 0.70),
            ((218, 238, 255), ".+*", 1.00),
        )
        for index, (tint, symbols, density) in enumerate(settings):
            start_x, start_y, seed, drift, depth = self.weather[index].T
            speed = 1 + (depth * (3 - (index == 1))).astype(int)
            vertical = (start_y + cycle * speed) % 1
            x = ((start_x + cycle * (index + 1) + 0.027 * np.sin(TAU * (9 * cycle + drift))) % 1) * COLS
            y = vertical * ROWS
            brightness = np.minimum(weights[index] * density * 5 - seed * 4, 1)
            brightness *= np.sin(np.pi * vertical)**0.55
            brightness *= 0.55 + 0.45 * np.cos(TAU * (depth + 17 * cycle))**2
            active = (brightness > 0.10) & (seed < density)
            colors = brightness[:, None] * np.array(tint)
            marks = np.array([GLYPHS.index(char) for char in symbols])
            self.plot(x[active], y[active], colors[active], marks[(depth[active] * len(marks)).astype(int)])

    def frame(self, t):
        cycle = (t % LOOP) / LOOP
        phase = TAU * cycle
        weights = timeline(t)
        palette = np.tensordot(weights, PALETTES, axes=1)
        self.glyph = np.zeros((ROWS, COLS), dtype=np.intp)
        self.ink = np.zeros((ROWS, COLS, 3), dtype=np.uint8)
        self.landscape(palette, phase, weights[3])
        self.vegetation(palette, weights, phase)
        self.swing(phase)
        self.particles(weights, cycle)
        return self.glyph, self.ink, weights


class Renderer:
    def __init__(self):
        self.scene = Scene()
        self.output = pygame.Surface(SIZE)
        self.output.fill((7, 10, 17))
        font = pygame.font.SysFont("menlo,dejavusansmono,monospace", 8)
        self.hud = pygame.font.SysFont("menlo,dejavusansmono,monospace", 14)
        self.atlas = np.zeros((len(GLYPHS), CELL_W, CELL_H), dtype=np.uint16)
        for i, char in enumerate(GLYPHS):
            cell = pygame.Surface((CELL_W, CELL_H))
            stamp = font.render(char, True, "white")
            cell.blit(stamp, stamp.get_rect(center=cell.get_rect().center))
            self.atlas[i] = pygame.surfarray.array3d(cell)[..., 0]

    def draw(self, t):
        glyph, ink, weights = self.scene.frame(t)
        alpha = self.atlas[glyph.T].transpose(0, 2, 1, 3)
        colors = ink.transpose(1, 0, 2)[:, None, :, None, :]
        pixels = (alpha[..., None] * colors // 255).reshape(*SIZE, 3)
        pixels += np.array([5, 8, 13], dtype=np.uint16)
        pygame.surfarray.blit_array(self.output, pixels.clip(0, 255).astype(np.uint8))
        glow = pygame.transform.smoothscale(self.output, (SIZE[0] // 4, SIZE[1] // 4))
        glow = pygame.transform.gaussian_blur(glow, 2)
        glow = pygame.transform.smoothscale(glow, SIZE)
        self.output.blit(glow, (0, 0), special_flags=pygame.BLEND_ADD)
        self.output.blit(glow, (0, 0), special_flags=pygame.BLEND_ADD)
        for index, label in enumerate(SEASONS):
            level = 72 + 155 * weights[index]
            caption = self.hud.render(label, True, (level, level, level))
            self.output.blit(caption, (24 + 82 * index, SIZE[1] - 30))
        return self.output


def main():
    app.run(Renderer, "Seasons", FPS, LOOP, Path(__file__).with_name("seasons_capture"))


if __name__ == "__main__":
    main()
