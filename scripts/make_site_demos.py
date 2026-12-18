"""Make the pymetrix.org demo images from desktop captures.

    python scripts/make_site_demos.py CAPTURES [--commit SHA]

CAPTURES holds one folder per story slug (capital-flows, gdp-nowcasting, ...) with 01.png to 06.png, captured from
the desktop app at 1600x1000 (each demo opened with File -> Examples -> Open demo project..., the result maximised). For every
slide in site/pymetrix.org/demos/stories.json this keeps the original PNG (the page's full-size view) and writes
WebP copies 800 and 1600 pixels wide (after the slide's "crop", [x, y, width, height] in capture pixels, if it has
one). --commit records the revision the captures were taken from in each story's capture_commit. Needs Pillow.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site" / "pymetrix.org"
CONTENT = SITE / "demos" / "stories.json"
SIZE = (1600, 1000)
WIDTHS = (800, 1600)


def main() -> None:
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("captures", type=Path)
    parser.add_argument("--commit", help="the revision the captures were taken from")
    args = parser.parse_args()
    content = json.loads(CONTENT.read_text(encoding="utf-8"))
    problems = []
    for story in content["stories"]:
        for number, slide in enumerate(story["slides"], 1):
            source = args.captures / story["slug"] / f"{number:02d}.png"
            if not source.is_file():
                problems.append(f"missing {source}")
                continue
            with Image.open(source) as image:
                if image.size != SIZE:
                    problems.append(f"{source}: {image.size[0]}x{image.size[1]}, not {SIZE[0]}x{SIZE[1]}")
                    continue
                target = SITE / slide["image"]
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target.with_suffix(".png"))
                picture = image.convert("RGB")
                if "crop" in slide:
                    x, y, w, h = slide["crop"]
                    picture = picture.crop((x, y, x + w, y + h))
                for width in WIDTHS:  # never enlarged: a narrower crop is saved at its own width
                    scaled = picture if width >= picture.width else picture.resize(
                        (width, round(picture.height * width / picture.width)), Image.Resampling.LANCZOS)
                    scaled.save(target.parent / f"{target.name}-{width}.webp", "WEBP", quality=88, method=6)
        if args.commit:
            story["capture_commit"] = args.commit
    if problems:
        raise SystemExit("\n".join(problems))
    if args.commit:
        CONTENT.write_text(json.dumps(content, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
