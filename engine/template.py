from pathlib import Path
import sys

import numpy as np
import pygame

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import app

SIZE = 640, 640
FPS, LOOP = 30, 10
X, Y = np.indices(SIZE) / SIZE[0]


class Renderer:
    def __init__(self):
        self.output = pygame.Surface(SIZE)

    def draw(self, t):
        phase = 2 * np.pi * t / LOOP
        wave = 0.5 + 0.5 * np.sin(9 * np.hypot(X - 0.5, Y - 0.5) - phase)
        pixels = np.stack((wave * 90, wave * 160 + 40, 255 - wave * 120), axis=2)
        pygame.surfarray.blit_array(self.output, pixels.astype(np.uint8))
        return self.output


def main():
    app.run(Renderer, "TITLE", FPS, LOOP, Path(__file__).with_name("NAME_capture"))


if __name__ == "__main__":
    main()
