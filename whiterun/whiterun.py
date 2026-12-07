from pathlib import Path
import sys

import numpy as np
import pygame

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import app, village
from engine.village import CELL_W, COLS, FPS, LOOP, ROWS, SIZE, U, V, smooth, surface_mask

CROP = pygame.Rect(52 * CELL_W, 0, SIZE[0] - 52 * CELL_W, SIZE[1])


class Scene(village.Scene):
    def __init__(self):
        self.directory = Path(__file__).resolve().parent
        image = pygame.image.load(self.directory / "whiterun.png")
        self.crop = CROP
        self.center = 0.52
        self.sun_u = (CROP.left + 0.40 * CROP.width) / SIZE[0]
        self.sun_slope = 0.083
        red, green, blue = self.prepare(pygame.transform.smoothscale(image, (COLS, ROWS)), 0.68)
        chroma = smooth((np.minimum(red, green) - blue - 0.07) / 0.28)
        canopy = surface_mask([
            [(0, 0), (0.94, 0), (0.87, 0.13), (0.78, 0.12), (0.73, 0.26),
             (0.66, 0.34), (0.56, 0.57), (0.39, 0.51), (0.31, 0.31),
             (0.23, 0.34), (0.17, 0.27), (0, 0.20)],
        ])
        left_tree = surface_mask([
            [(0.31, 0.15), (0.38, 0.14), (0.43, 0.24), (0.47, 0.40),
             (0.46, 0.50), (0.41, 0.58), (0.33, 0.55), (0.29, 0.43), (0.31, 0.32)],
        ])
        green_leaves = smooth((green - blue - 0.035) / 0.10)
        green_leaves *= smooth((green - red + 0.025) / 0.07)
        self.left_leaves = left_tree * green_leaves
        self.foliage = np.maximum(chroma * canopy, self.left_leaves)
        self.gold = self.foliage * np.maximum(
            smooth((red - green + 0.025) / 0.19), self.left_leaves
        )
        self.roofs = surface_mask([
            [(0.73, 0.36), (0.77, 0.09), (0.83, 0.12), (0.90, 0.30), (0.82, 0.31)],
            [(0.83, 0.25), (0.96, 0), (1, 0), (0.96, 0.15), (0.89, 0.30)],
            [(0.65, 0.24), (0.69, 0.20), (0.73, 0.24), (0.73, 0.25), (0.65, 0.25)],
            [(0.58, 0.50), (0.60, 0.34), (0.64, 0.35), (0.66, 0.47), (0.61, 0.46)],
            [(0.018, 0.48), (0.11, 0.29), (0.18, 0.29), (0.12, 0.48)],
        ])
        self.street = surface_mask([
            [(0, 0.73), (0.21, 0.70), (0.29, 0.77), (0.42, 0.67), (0.48, 0.62),
             (0.51, 0.56), (0.55, 0.57), (0.57, 0.63), (0.67, 0.68),
             (0.71, 0.76), (0.79, 0.70), (1, 0.73), (1, 1), (0, 1)],
        ])
        self.snow_cover()
        for depth, polygon in (
            (0.45, [(0, 0.11), (0.23, 0.32), (0.22, 0.62), (0.16, 0.72), (0, 0.74)]),
            (0.58, [(0.73, 0.42), (0.78, 0.12), (0.88, 0.12), (1, 0), (1, 0.76),
                    (0.76, 0.70), (0.64, 0.62)]),
            (0.23, [(0.56, 0.55), (0.60, 0.34), (0.65, 0.35), (0.65, 0.24),
                    (0.69, 0.20), (0.73, 0.25), (0.74, 0.48), (0.63, 0.59), (0.63, 0.63)]),
            (0.89, [(0, 0.73), (0.15, 0.69), (0.23, 0.71), (0.29, 0.77),
                    (0.20, 0.77), (0.08, 0.85), (0, 0.96)]),
            (0.89, [(1, 0.72), (0.84, 0.69), (0.75, 0.71), (0.70, 0.76),
                    (0.81, 0.78), (0.93, 0.86), (1, 0.96)]),
        ):
            mask = surface_mask([polygon]).astype(bool)
            self.depth[mask] = np.maximum(depth, self.depth[mask])
        gap_center = 0.663 - 0.21 * V
        gap_width = 0.077 + 0.037 * np.sin(V * 6)
        edge = np.abs(U - gap_center) / gap_width
        silhouette = 0.12 * np.sin(U * 79 + V * 52) + 0.09 * np.cos(U * 126 - V * 61)
        opening = 1 - smooth((edge + silhouette - 0.77) / 0.33)
        opening *= 1 - smooth((V - 0.30) / 0.15)
        opening *= smooth((self.value - 0.23) / 0.27) * (self.depth < 0.20)
        self.finish(opening, green, blue)
        self.torches = [(0.31, 0.678), (0.668, 0.668), (0.486, 0.565), (0.242, 0.414)]
        self.torch_light = [
            self.light_masks(x, y, y + 0.052, 0.082 if i < 2 else 0.050)
            for i, (x, y) in enumerate(self.torches)
        ]
        self.eaves = ((0.744, 0.355), (0.636, 0.463))
        self.window_light = []
        for x, y, width, height, foot in (
            (0.247, 0.438, 0.025, 0.039, 0.74),
            (0.800, 0.374, 0.013, 0.020, 0.71),
            (0.853, 0.338, 0.014, 0.020, 0.74),
            (0.919, 0.555, 0.027, 0.047, 0.76),
        ):
            panes = (np.abs(U - x) < width) & (np.abs(V - y) < height)
            panes = panes * smooth((red - blue - 0.13) / 0.30) * smooth((red - 0.28) / 0.40)
            pool, halo = self.light_masks(x, y, foot, 0.071)
            self.window_light.append((panes, pool, halo))


class Renderer(village.Renderer):
    def __init__(self):
        super().__init__(Scene())


def main():
    app.run(Renderer, "Whiterun", FPS, LOOP, Path(__file__).with_name("whiterun_capture"))


if __name__ == "__main__":
    main()
