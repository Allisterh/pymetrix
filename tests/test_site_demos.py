"""The demo stories on pymetrix.org (site/pymetrix.org/demos/stories.json, images made by scripts/make_site_demos.py):
each names a demo the app has, by its title in the app, opens on a title slide (the demo and its method, with a drawn
motif), has six slides with alternative text, and every image the page asks for is there."""

import json
from importlib import import_module
from pathlib import Path

demos = import_module("pymetrix.demos")  # the module: pymetrix.demos the attribute is its demos() function

SITE = Path(__file__).resolve().parents[1] / "site" / "pymetrix.org"
CONTENT = json.loads((SITE / "demos" / "stories.json").read_text(encoding="utf-8"))


def test_each_story_is_a_demo_named_as_the_app_names_it():
    stories = CONTENT["stories"]
    assert [s["slug"] for s in stories] == ["capital-flows", "gdp-nowcasting", "debt-sustainability", "canada-qpm",
                                            "consumption", "forecast-round", "zero-lower-bound", "new-keynesian",
                                            "treasury-curve", "forecast-comparison"]
    for story in stories:
        assert story["demo"] in demos.demos(), story["demo"]
        assert story["demo_name"] == demos.title(story["demo"])  # "Try this demo" names it as File -> Examples -> Open demo project...


def test_each_story_opens_on_a_title_slide():
    page = (SITE / "index.html").read_text(encoding="utf-8")
    for story in CONTENT["stories"]:
        intro = story["intro"]
        assert intro["kicker"] and intro["headline"] and intro["method"], story["slug"]
        assert len(intro["points"]) == 3 and all(intro["points"]), story["slug"]
        assert f"    {intro['graphic']}: function (g)" in page, intro["graphic"]  # a motif the page draws


def test_each_slide_has_its_images_and_words():
    for story in CONTENT["stories"]:
        assert len(story["slides"]) == 6, story["slug"]
        for number, slide in enumerate(story["slides"], 1):
            assert slide["image"] == f"demos/{story['slug']}/{number:02d}"
            for suffix in (".png", "-800.webp", "-1600.webp"):
                assert (SITE / (slide["image"] + suffix)).is_file(), slide["image"] + suffix
            assert slide["title"] and slide["caption"] and slide["alt"]
            if "crop" in slide:
                x, y, w, h = slide["crop"]
                assert 0 <= x and 0 <= y and x + w <= 1600 and y + h <= 1000
        assert "crop" not in story["slides"][-1]  # the last slide shows the Script panel: the whole window


def test_the_page_reads_the_content_file():
    page = (SITE / "index.html").read_text(encoding="utf-8")
    assert 'fetch("demos/stories.json")' in page
    for element in ("preview", "story", "story-prev", "story-next", "story-close", "story-count", "story-try", "pause",
                    "story-intro", "story-body", "intro-headline", "intro-method", "intro-points", "intro-art"):
        assert f'id="{element}"' in page, element
