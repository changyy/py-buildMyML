"""v3: big images + box annotations → tiles CSVs for `run` (tiny, CPU)."""
import csv
import os

import numpy as np
import pytest
from PIL import Image

from buildmyml.cli import main
from buildmyml.tiles import grid, read_objects

from test_run import write_csv


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("BUILDMYML_CACHE", str(tmp_path / "cache"))


def make_scenes(folder, n=6, size=320, seed=0):
    """Light noisy 'ice' with dark 12×20 'seals' (big = class b, small = class a); the last image has none."""
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(folder, "img"), exist_ok=True)
    rows = []
    for i in range(n):
        x = np.clip(200 + rng.normal(0, 15, (size, size, 3)), 0, 255)
        k = 0 if i == n - 1 else int(rng.integers(3, 7))
        for _ in range(k):
            big = rng.random() < 0.5
            h, w = (14, 24) if big else (8, 14)
            cx, cy = rng.integers(20, size - 20, 2)
            x[cy - h // 2: cy + h // 2, cx - w // 2: cx + w // 2] = 40
            rows.append([f"img/{i}.png", cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2, "b" if big else "a"])
        if k == 0:
            rows.append([f"img/{i}.png", "", "", "", "", ""])
        Image.fromarray(x.astype(np.uint8)).save(os.path.join(folder, "img", f"{i}.png"))
    p = os.path.join(folder, "objects.csv")
    write_csv(p, ["image", "x0", "y0", "x1", "y1", "kind"], rows)
    return p, rows


def test_read_objects_and_grid(tmp_path):
    p, rows = make_scenes(str(tmp_path))
    objs = read_objects(p, "image", box=["x0", "y0", "x1", "y1"], class_col="kind")
    assert len(objs) == 6 and objs["img/5.png"] == []
    assert sum(len(v) for v in objs.values()) == sum(1 for r in rows if r[1] != "")
    g = grid(300, 200, 128)
    assert (300 - 128, 200 - 128) in g and len(g) == 6   # last row / column aligned to the edge


def test_tiles_then_run(tmp_path, capsys):
    p, rows = make_scenes(str(tmp_path))
    out = str(tmp_path / "tiles")
    main(["tiles", p, "--images", str(tmp_path), "--out", out, "--box", "x0,y0,x1,y1", "--class-col", "kind",
          "--size", "48", "--per-object", "3", "--negatives", "6", "--count-size", "64", "--empty-cells", "2",
          "--crop", "32"])
    text = capsys.readouterr().out
    assert "[切塊] 6 張圖" in text and "buildmyml run" in text
    det = list(csv.DictReader(open(os.path.join(out, "detect.csv"))))
    n_obj = sum(1 for r in rows if r[1] != "")
    assert sum(r["has_object"] == "1" for r in det) == 3 * n_obj
    assert sum(r["has_object"] == "0" for r in det) == 6 * 6
    assert Image.open(os.path.join(out, det[0]["image"])).size == (48, 48)
    cnt = list(csv.DictReader(open(os.path.join(out, "count.csv"))))
    # every object whose centre is inside the 64-grid (5×5 cells cover 0..320) is counted exactly once
    assert sum(int(r["count"]) for r in cnt) == n_obj
    crops = list(csv.DictReader(open(os.path.join(out, "crops.csv"))))
    assert len(crops) == n_obj and {r["class"] for r in crops} == {"a", "b"}
    main(["run", os.path.join(out, "detect.csv"), "--target", "has_object", "--drop", "source", "--steps", "40",
          "--eval-every", "20", "--batch", "32", "--device", "cpu", "--runs", str(tmp_path / "runs"), "--name", "det"])
    text = capsys.readouterr().out
    assert "[圖片]" in text and "CNN" in text


def test_tiles_needs_boxes_for_crops(tmp_path):
    p, _ = make_scenes(str(tmp_path), n=2)
    with pytest.raises(SystemExit):
        main(["tiles", p, "--images", str(tmp_path), "--out", str(tmp_path / "t"), "--point", "x0,y0", "--crop", "32"])


def test_count_scans_whole_images(tmp_path, capsys):
    p, rows = make_scenes(str(tmp_path), n=4)
    out = str(tmp_path / "tiles")
    main(["tiles", p, "--images", str(tmp_path), "--out", out, "--box", "x0,y0,x1,y1", "--size", "32",
          "--count-size", "64", "--empty-cells", "3"])
    for kind, target in (("detect", "has_object"), ("count", "count")):
        main(["run", os.path.join(out, f"{kind}.csv"), "--target", target, "--drop", "source", "--steps", "30",
              "--eval-every", "15", "--batch", "32", "--device", "cpu", "--models", "linear",
              "--runs", str(tmp_path / "runs"), "--name", kind])
        curve = [l for l in capsys.readouterr().out.splitlines() if l.strip()[:1].isdigit() and " | " in l]
        if kind == "count":   # a regression curve shows MAE, not percentages
            assert curve and not any("%" in l for l in curve)
    capsys.readouterr()
    imgs = str(tmp_path / "img")
    main(["count", str(tmp_path / "runs" / "detect"), imgs, "--truth", p, "--box", "x0,y0,x1,y1",
          "--out", str(tmp_path / "cd"), "--figures", "1", "--device", "cpu", "--hard-negatives", "--threshold", "0.05"])
    text = capsys.readouterr().out
    assert "[數量] 4 張" in text and "找到" in text and "> 0.99：預測" in text
    got = list(csv.DictReader(open(tmp_path / "cd" / "counts.csv")))
    assert len(got) == 4 and {"count", "true", "found", "fp_groups"} <= set(got[0])
    assert os.path.exists(tmp_path / "cd" / "0_count.png")
    fps = sum(int(r["fp_groups"]) for r in got)
    if fps:   # a weak 30-step model at threshold 0.05 nearly always has some
        hard = list(csv.DictReader(open(tmp_path / "cd" / "hard_negatives.csv")))
        assert len(hard) == fps and all(r["has_object"] == "0" for r in hard)
        assert Image.open(tmp_path / "cd" / hard[0]["image"]).size == (32, 32)
    main(["count", str(tmp_path / "runs" / "count"), imgs, "--truth", p, "--box", "x0,y0,x1,y1", "--device", "cpu"])
    text = capsys.readouterr().out
    assert "每格幾個" in text and "MAE" in text and "每格四捨五入再加總" in text
