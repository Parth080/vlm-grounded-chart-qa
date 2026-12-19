"""Synthetic chart fixtures. Generated on the fly, so tests ship no third-party images."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw


def draw_bar_chart(path: Path, values: list[float], size=(320, 240), color=(52, 101, 164)) -> Path:
    """Draw a minimal bar chart: axes plus one bar per value."""
    w, h = size
    im = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(im)
    left, bottom, top = 30, h - 25, 15
    d.line([(left, top), (left, bottom), (w - 10, bottom)], fill="black", width=2)
    peak = max(values) or 1
    slot = (w - left - 20) / len(values)
    for i, v in enumerate(values):
        x0 = left + 10 + i * slot
        y0 = bottom - (bottom - top) * v / peak
        d.rectangle([x0, y0, x0 + slot * 0.6, bottom - 1], fill=color)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path


def write_table(path: Path, values: list[float]) -> Path:
    """Write a ChartQA-style data table: one category column and one value column."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = ["Characteristic,Value", *(f"Item {i},{v}" for i, v in enumerate(values))]
    path.write_text("\n".join(rows) + "\n")
    return path


def write_fake_chartqa(root: Path, layout: dict[str, dict[str, list[float]]]) -> Path:
    """Write a ChartQA-shaped tree: layout[split][imgname] = bar values.

    Each image gets one human and one machine question.
    """
    for split, charts in layout.items():
        human, augmented = [], []
        for imgname, values in charts.items():
            draw_bar_chart(root / split / "png" / imgname, values)
            write_table(root / split / "tables" / f"{Path(imgname).stem}.csv", values)
            human.append(
                {
                    "imgname": imgname,
                    "query": f"What is the first value in {imgname}?",
                    "label": str(values[0]),
                }
            )
            augmented.append(
                {
                    "imgname": imgname,
                    "query": f"How many bars in {imgname}?",
                    "label": str(len(values)),
                }
            )
        (root / split / f"{split}_human.json").write_text(json.dumps(human))
        (root / split / f"{split}_augmented.json").write_text(json.dumps(augmented))
    return root


@pytest.fixture
def fake_chartqa(tmp_path: Path) -> Path:
    return write_fake_chartqa(
        tmp_path / "chartqa",
        {
            "train": {"a.png": [3, 7, 2], "b.png": [10, 4]},
            "val": {"c.png": [5, 5, 9, 1]},
            "test": {"d.png": [8, 2, 6]},
        },
    )
