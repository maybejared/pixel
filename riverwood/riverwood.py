from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import app, village
from engine.village import FPS, LOOP

DIRECTORY = Path(__file__).resolve().parent
PROFILE = {
    "image": "riverwood.jpg",
    "foliage": [
        [(0, 0), (.21, 0), (.17, .17), (0, .21)],
        [(.23, 0), (.85, 0), (.77, .13), (.58, .19), (.46, .32),
         (.36, .42), (.28, .39), (.24, .31)],
        [(0, .66), (.27, .61), (.41, .59), (.44, .74), (.32, .90), (.13, 1), (0, .87)],
        [(.54, .63), (.65, .63), (.74, .82), (.87, 1), (.63, 1)],
    ],
    "roofs": [
        [(0, .21), (.15, .20), (.19, .11), (.30, .37), (.18, .33), (0, .31)],
        [(.48, .38), (.59, .22), (.67, .24), (.61, .36)],
        [(.59, .14), (.78, .15), (1, .02), (1, .39), (.84, .44), (.62, .42)],
    ],
    "ground": [
        [(.38, .55), (.50, .56), (.56, .68), (.67, .82), (.82, 1), (0, 1),
         (0, .85), (.17, .77), (.31, .68)],
    ],
    "sky": [[(.11, 0), (.23, 0), (.22, .18), (.16, .14)],
            [(.43, 0), (.59, 0), (.60, .16), (.52, .30), (.43, .29)]],
    "sun": (.55, -.12),
    "torches": [(.19, .47)],
    "conifers": True,
}


class Renderer(village.Renderer):
    def __init__(self):
        super().__init__(village.PhotoScene(DIRECTORY, PROFILE))


def main():
    app.run(Renderer, "Riverwood", FPS, LOOP, DIRECTORY / "riverwood_capture")


if __name__ == "__main__":
    main()
