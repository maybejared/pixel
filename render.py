import argparse
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame

ROOT = Path(__file__).resolve().parent
GIF_WIDTH, GIF_FPS, GIF_COLORS = 240, 8, 64


def find_scenes():
    scenes = {
        script.parent.name.lower(): script
        for script in ROOT.glob("*/*.py")
        if script.parent.name != "engine" and 'if __name__ == "__main__":' in script.read_text()
    }
    return dict(sorted(scenes.items()))


def load(path):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path.parent


def render(name, path):
    module, directory = load(path)
    renderer = module.Renderer()
    frames = round(module.LOOP * module.FPS)
    width, height = renderer.draw(0.0).get_size()
    ffmpeg = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(module.FPS),
            "-i",
            "-",
            "-vf",
            "crop=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(directory / "preview.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    for index in range(frames):
        ffmpeg.stdin.write(
            pygame.image.tobytes(renderer.draw(index / module.FPS), "RGB")
        )
        print(f"\r{name}: {index + 1}/{frames}", end="", flush=True)
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise SystemExit(f"ffmpeg failed for {name}")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(directory / "preview.mp4"),
            "-vf",
            f"fps={GIF_FPS},scale={GIF_WIDTH}:-1:flags=lanczos,split[a][b];"
            f"[a]palettegen=max_colors={GIF_COLORS}:stats_mode=diff[p];"
            "[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle",
            str(directory / "preview.gif"),
        ],
        check=True,
    )
    print(f"\r{name}: {directory / 'preview.gif'}")


def main():
    parser = argparse.ArgumentParser(
        description="Render one loop to preview.mp4 and preview.gif."
    )
    scenes = find_scenes()
    parser.add_argument("scenes", nargs="*", choices=[*scenes, "all"], metavar="scene")
    parser.add_argument("--list", action="store_true", help="print scene names and scripts")
    args = parser.parse_args()
    if args.list:
        for name, path in scenes.items():
            print(f"{name}\t{path}")
        return
    if not args.scenes:
        parser.error("name a scene or 'all'")
    pygame.init()
    for name in scenes if "all" in args.scenes else args.scenes:
        render(name, scenes[name])


if __name__ == "__main__":
    main()
