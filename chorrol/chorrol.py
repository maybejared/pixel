from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import app, village
from engine.village import FPS, LOOP

DIRECTORY = Path(__file__).resolve().parent
PROFILE = {
    "image": "chorrol.jpg",
    "foliage": [
        [(.31, 0), (.81, 0), (.81, .22), (.70, .34), (.61, .21), (.44, .12), (.32, .16)],
        [(0, .42), (.22, .38), (.21, .76), (.36, .75), (.42, .83), (.26, .9), (0, .91)],
        [(.77, .48), (.89, .49), (.89, .71), (1, .83), (1, .91), (.79, .88)],
    ],
    "roofs": [
        [(.28, .19), (.35, .13), (.43, .15), (.45, .31), (.35, .28)],
        [(.90, 0), (1, 0), (1, .16), (.93, .14)],
    ],
    "ground": [
        [(.45, .77), (.57, .76), (.68, .79), (.79, .86), (1, .93), (1, 1), (0, 1),
         (0, .91), (.23, .85), (.39, .82)],
    ],
    "sky": [[(.40, .12), (.60, .11), (.74, .23), (.69, .36), (.58, .36), (.50, .30)]],
    "sun": (.72, -.30),
    "torches": [(.22, .61), (.14, .74), (.85, .74)],
}


class Renderer(village.Renderer):
    def __init__(self):
        super().__init__(village.PhotoScene(DIRECTORY, PROFILE))


def main():
    app.run(Renderer, "Chorrol", FPS, LOOP, DIRECTORY / "chorrol_capture")


if __name__ == "__main__":
    main()
