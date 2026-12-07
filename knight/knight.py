import math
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
BRONZE = (113, 78, 50)
RIM = (215, 170, 106)
LIGHT = (158, 114, 68)
DARK = (55, 42, 35)
STEEL = (143, 163, 165)


def plate(surface, points, color, rim=RIM):
    pygame.draw.polygon(surface, color, points)
    pygame.draw.aalines(surface, rim, True, points)


def draw_guardian(size):
    armor = pygame.Surface(size)
    plate(armor, [(511, 796), (593, 811), (583, 959), (548, 1092), (550, 1148),
                  (455, 1150), (455, 1121), (485, 1083), (490, 968)], DARK, BRONZE)
    plate(armor, [(618, 799), (686, 807), (714, 945), (709, 1058), (739, 1128),
                  (728, 1154), (639, 1157), (632, 1129), (648, 1080), (615, 968)], BRONZE)
    for x, y, shift in ((543, 844, -1), (655, 844, 1)):
        plate(armor, [(x - 36, y), (x + 35, y - 4), (x + 30, y + 99),
                      (x + 10, y + 136), (x - 35, y + 112)], LIGHT)
        plate(armor, [(x - 33, y + 143), (x + 13, y + 126), (x + 36, y + 153),
                      (x + 11, y + 184), (x - 35, y + 174)], BRONZE)
        ankle = x + shift * 21
        plate(armor, [(x - 29, y + 176), (x + 17, y + 181), (ankle + 25, y + 265),
                      (ankle - 18, y + 266)], DARK)
        pygame.draw.line(armor, LIGHT, (x - 10, y + 183), (ankle - 7, y + 260), 9)
        for band in range(3):
            boot_y = y + 274 + band * 8
            pygame.draw.line(armor, LIGHT, (ankle - 28, boot_y), (ankle + 28, boot_y - 4), 4)

    plate(armor, [(677, 419), (742, 436), (754, 511), (781, 561), (825, 568),
                  (842, 603), (821, 633), (770, 629), (732, 599), (682, 520)], BRONZE)
    plate(armor, [(718, 493), (756, 496), (794, 569), (789, 603),
                  (757, 599), (730, 563), (705, 535)], DARK, LIGHT)
    plate(armor, [(761, 556), (797, 568), (814, 565), (819, 588), (793, 609), (773, 601)], LIGHT)
    for x in range(806, 839, 11):
        plate(armor, [(x, 574), (x + 10, 579), (x + 9, 609), (x, 611)], DARK, LIGHT)
    plate(armor, [(501, 438), (473, 467), (447, 522), (449, 596), (492, 621), (519, 534)], BRONZE)

    plate(armor, [(522, 392), (569, 367), (643, 368), (689, 387), (723, 450), (703, 545),
                  (678, 612), (688, 670), (661, 710), (545, 712), (510, 673),
                  (520, 616), (483, 530), (479, 465)], DARK)
    plate(armor, [(531, 414), (580, 400), (630, 398), (682, 421), (706, 465), (681, 541),
                  (652, 590), (610, 624), (558, 600), (531, 556), (507, 489)], BRONZE)
    plate(armor, [(537, 431), (581, 412), (600, 436), (593, 542), (610, 605),
                  (556, 567), (526, 510), (518, 469)], LIGHT)
    plate(armor, [(635, 411), (679, 431), (695, 470), (678, 519), (660, 543),
                  (638, 532), (621, 479)], DARK, LIGHT)
    pygame.draw.lines(armor, RIM, False, [(537, 491), (573, 508), (608, 541),
                                         (638, 520), (675, 488)], 4)
    plate(armor, [(608, 453), (620, 477), (608, 508), (595, 477)], DARK, RIM)
    for y in (595, 623, 651):
        plate(armor, [(539, y), (610, y + 19), (671, y + 2), (674, y + 23),
                      (610, y + 43), (535, y + 27)], BRONZE)
    plate(armor, [(521, 672), (609, 689), (680, 672), (686, 705), (605, 722),
                  (516, 707)], DARK, LIGHT)
    pygame.draw.circle(armor, RIM, (608, 701), 13, 3)
    for offset in (0, 31, 62, 93):
        plate(armor, [(523 - offset // 6, 712 + offset), (603, 723 + offset),
                      (594, 758 + offset), (510 - offset // 5, 755 + offset)], BRONZE)
        plate(armor, [(619, 722 + offset), (684 + offset // 6, 706 + offset),
                      (692 + offset // 6, 747 + offset), (623, 757 + offset)], DARK, LIGHT)

    plate(armor, [(478, 416), (528, 386), (555, 400), (566, 430), (536, 465),
                  (480, 479), (449, 459)], LIGHT)
    plate(armor, [(658, 386), (709, 390), (748, 416), (774, 459), (740, 487),
                  (688, 463), (662, 439)], BRONZE)
    for x, y in ((477, 453), (517, 437), (705, 434), (744, 455), (548, 463), (665, 463)):
        pygame.draw.circle(armor, RIM, (x, y), 5)

    plate(armor, [(551, 258), (568, 233), (605, 217), (641, 224), (674, 249), (687, 291),
                  (675, 347), (654, 374), (604, 389), (563, 371), (542, 324)], BRONZE)
    plate(armor, [(550, 270), (574, 239), (605, 220), (611, 244), (583, 297),
                  (555, 304)], LIGHT)
    plate(armor, [(552, 297), (590, 286), (646, 288), (683, 303), (671, 335),
                  (647, 354), (583, 355), (556, 339)], DARK, LIGHT)
    plate(armor, [(554, 307), (593, 302), (642, 304), (675, 311), (670, 321),
                  (638, 315), (594, 315), (557, 320)], (12, 16, 18), LIGHT)
    pygame.draw.lines(armor, RIM, False, [(558, 302), (593, 297), (642, 299), (669, 305)], 3)
    plate(armor, [(568, 339), (615, 355), (659, 340), (649, 369), (601, 382),
                  (579, 369)], BRONZE)
    for x in (589, 602, 615, 628, 641):
        pygame.draw.line(armor, DARK, (x, 350), (x, 366), 3)
    pygame.draw.line(armor, RIM, (607, 225), (611, 286), 4)

    draw_shield(armor)
    return armor


def draw_shield(surface):
    center = (460, 678)
    pygame.draw.circle(surface, DARK, center, 125)
    pygame.draw.circle(surface, RIM, center, 125, 8)
    pygame.draw.circle(surface, BRONZE, center, 113)
    pygame.draw.circle(surface, LIGHT, center, 109, 5)
    for angle in range(0, 360, 30):
        a = math.radians(angle)
        dx, dy = math.cos(a), math.sin(a)
        rivet = (round(center[0] + 116 * dx), round(center[1] + 116 * dy))
        tip = (round(center[0] + 89 * dx), round(center[1] + 89 * dy))
        root = (round(center[0] + 47 * dx), round(center[1] + 47 * dy))
        pygame.draw.circle(surface, LIGHT, rivet, 4)
        pygame.draw.aaline(surface, LIGHT, root, tip)
    cx, cy = center
    plate(surface, [(cx, cy - 76), (cx + 18, cy - 20), (cx + 76, cy),
                    (cx + 18, cy + 20), (cx, cy + 76), (cx - 18, cy + 20),
                    (cx - 76, cy), (cx - 18, cy - 20)], DARK, RIM)
    pygame.draw.circle(surface, STEEL, center, 18)
    pygame.draw.circle(surface, DARK, (cx + 4, cy + 4), 8)


class Scene:
    def __init__(self):
        armor = draw_guardian(SIZE)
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
        tint = light[:, None] * [129, 161, 146]
        self.plot(glyph, ink, x[select], y[select], marks[select], tint[select])

    def cape(self, glyph, ink, phase, wind):
        below = np.clip((Y - 397) / 650, 0, 1)
        tether = below**0.82
        travel = 0.009 * (X - 490) + 0.010 * Y + 4 * phase
        wave = 35 * np.sin(travel) + 13 * np.sin(2 * travel + 0.6)
        shifted = X + tether * (41 * wind + wave)
        left = 489 - 425 * below**0.71 + 48 * below**2
        right = 651 - 197 * below + 37 * np.sin(np.pi * below)
        extent = np.clip((shifted - left) / (right - left), 0, 1)
        hem = 1044 + 39 * np.sin(0.017 * shifted - 0.7) + 29 * np.sin(travel) * tether
        start = 392 + 0.24 * np.abs(shifted - 544)
        edge = np.minimum.reduce((shifted - left, right - shifted, hem - Y, Y - start))
        mask = np.clip(edge / 12, 0, 1)
        folds = 0.25 + 0.65 * (0.5 + 0.5 * np.sin(32 * extent + tether * np.sin(travel)))**2
        folds += 0.11 * np.sin(66 * extent - 0.004 * Y)
        lower_trim = np.exp(-((hem - Y - 16) / 6)**2)
        side_trim = np.exp(-((shifted - left - 14) / 6)**2)
        trim = 0.48 * lower_trim + 0.45 * side_trim
        light = np.clip((folds + 0.52 * trim) * mask, 0, 1)
        color = light[..., None] ** 0.72 * [54, 175, 179]
        color += (trim * mask)[..., None] * [160, 112, 53]
        self.material(glyph, ink, light, color, phase)

    def sword(self, glyph, ink, cycle, phase):
        along = (Y - 641) / 493
        across = X - (823 + 38 * along)
        width = np.clip((1.025 - along) / 0.14, 0, 1) * 23
        on_blade = (along >= 0) & (along < 1) & (np.abs(across) < width)
        face = 0.40 + 0.20 * (across < 2) + 0.39 * np.exp(-((np.abs(across) - width + 3) / 5)**2)
        glint_at = ((5 * cycle + 0.78) % 1) / 0.27
        glint = np.exp(-((along - glint_at) / 0.053)**2)
        blade = on_blade * np.clip(face + 0.49 * glint, 0, 1)
        color = blade[..., None] ** 0.58 * [164, 206, 220]
        color += (on_blade * glint)[..., None] * [78, 42, 25]
        self.material(glyph, ink, blade, color, phase)

        handle = (Y > 554) & (Y < 640) & (np.abs(X - 818) < 10)
        guard = (np.abs(X - 823) < 56) & (np.abs(Y - 638 + 0.004 * (X - 823)**2) < 7)
        pommel = (X - 818)**2 + (Y - 552)**2 < 15**2
        metal = guard * 0.72 + pommel * 0.63 + handle * (0.29 + 0.13 * np.cos(Y * 0.51))
        color = metal[..., None] ** 0.55 * [231, 175, 95]
        self.material(glyph, ink, metal, color, phase)

    def frame(self, t):
        cycle = t / LOOP
        phase = TAU * cycle
        wind = 0.5 - 0.5 * np.cos(3 * phase)
        glyph = np.zeros((ROWS, COLS), dtype=np.intp)
        ink = np.zeros((ROWS, COLS, 3), dtype=np.uint8)
        star = 0.55 + 0.45 * np.cos(self.variation + self.star_speed * phase)
        glyph[self.stars] = np.where(star[self.stars] > 0.79, GLYPHS.index("+"), GLYPHS.index("."))
        ink[self.stars] = (26 + 85 * star[self.stars, None]) * [0.75, 0.87, 1.0]
        self.field(glyph, ink, phase, wind)
        self.drift(glyph, ink, cycle, foreground=False)
        self.cape(glyph, ink, phase, wind)
        self.sword(glyph, ink, cycle, phase)

        armor_light = self.armor.max(axis=2) / 205
        reflected = np.sin(0.12 * X + 0.075 * Y + 3 * phase)
        tone = np.clip(armor_light * (1.01 + 0.17 * reflected), 0, 1)
        armor_color = self.armor * (1.40 + 0.20 * reflected[..., None])
        self.material(glyph, ink, tone, armor_color, phase)
        self.drift(glyph, ink, cycle, foreground=True)
        return glyph, ink, wind


class Renderer:
    def __init__(self):
        self.scene = Scene()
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
    app.run(Renderer, "Knight", FPS, LOOP, Path(__file__).with_name("knight_capture"))


if __name__ == "__main__":
    main()
