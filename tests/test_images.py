"""v2: image-path columns, fixed-length string outputs, --val / --limit, make captcha (tiny, CPU)."""
import base64
import json
import os

import numpy as np
import pytest
from PIL import Image

from buildmyml import load
from buildmyml.cli import main
from buildmyml.serve import Registry, handle_mcp
from buildmyml.table import Column, chars_shape, infer

from test_run import events, write_csv


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("BUILDMYML_CACHE", str(tmp_path / "cache"))


def make_images(folder, n, seed):
    """32×32 white images with two dark blocks: the left one's row says the 1st character (A/B/C), the right one's
    the 2nd (X/Y). Label = e.g. 'BY'; `left` = the 1st character alone (a 3-class column)."""
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(folder, "img"), exist_ok=True)
    rows = []
    for i in range(n):
        a, b = rng.integers(0, 3), rng.integers(0, 2)
        x = np.full((32, 32), 255, np.uint8)
        x[2 + 10 * a: 8 + 10 * a, 2:12] = 0
        x[4 + 14 * b: 12 + 14 * b, 18:30] = 0
        x = np.clip(x.astype(int) + rng.integers(-20, 20, x.shape), 0, 255).astype(np.uint8)
        Image.fromarray(x).save(os.path.join(folder, "img", f"{i:04d}.png"))
        rows.append([f"img/{i:04d}.png", "ABC"[a] + "XY"[b], "ABC"[a]])
    write_csv(os.path.join(folder, "labels.csv"), ["image", "code", "left"], rows)
    return os.path.join(folder, "labels.csv")


@pytest.fixture
def image_sets(tmp_path):
    return make_images(str(tmp_path / "train"), 240, 0), make_images(str(tmp_path / "val"), 60, 1)


def test_infer_image_column_and_fixed_length_strings():
    c = infer(Column("image", [f"img/{i}.png" for i in range(50)]), 50)
    assert c.type == "image"
    t = infer(Column("code", [f"{a}{b}Q" for a in "ABCDEFGHIJ" for b in "0123456789"]), 100)
    assert t.type == "text" and "長度都是 3" in t.reason
    assert chars_shape(["AB", "CD", "A"]) is None and chars_shape(["AB", "BA"]) == (2, ["A", "B"])


def test_image_ladder_saves_a_model_that_predicts_paths_and_data_uris(image_sets, tmp_path, capsys):
    train, val = image_sets
    runs = tmp_path / "runs"
    main(["run", train, "--val", val, "--target", "code", "--type", "code:text", "--drop", "left", "--device", "cpu",
          "--steps", "150",
          "--batch", "32", "--eval-every", "50", "--runs", str(runs), "--name", "img"])
    out = capsys.readouterr().out
    assert "[0] 基準線：每個位置都猜 train 最常見的字" in out
    assert "[2] 線性模型" in out and "[3] MLP 512×2" in out and "[4] CNN" in out
    assert "train = labels.csv 的 240 列 / val = --val 檔案的 60 列" in out
    ev = events(runs / "img")
    steps = {e["name"]: e for e in ev if e["kind"] == "step"}
    assert steps["CNN"]["curve"][-1]["step"] == 150 and "val_char" in steps["CNN"]["curve"][-1]
    chosen = next(e for e in ev if e["kind"] == "chosen")
    r = json.load(open(runs / "img" / "model" / "recipe.json", encoding="utf-8"))
    assert r["arch"]["kind"] == "image" and r["arch"]["shape"] == [1, 32, 32]
    assert r["targets"][0]["kind"] == "chars" and r["targets"][0]["classes"] == ["A", "B", "C", "X", "Y"]
    assert r["encoders"][0]["invert"] is True          # white background → strokes = 1

    # the saved model scores val exactly as training measured it
    main(["predict", str(runs / "img"), val, "-o", str(tmp_path / "p.csv")])
    text = capsys.readouterr().out
    assert f"整串正確率 {chosen['score']:.1%}" in text and "答案 code" in text

    m = load(str(runs / "img"))
    vdir = os.path.dirname(val)
    path = os.path.join(vdir, "img", "0000.png")
    uri = "data:image/png;base64," + base64.b64encode(open(path, "rb").read()).decode()
    res, notes, _ = m.predict([{"image": "img/0000.png"}, {"image": uri}], base_dir=vdir)
    assert res[0]["code"] == res[1]["code"] and len(res[0]["code"]) == 2
    assert 0 < res[0]["code_prob"] <= 1 and len(res[0]["code_chars"]) == 2

    reg = Registry([str(runs / "img")])
    d = reg.describe("img")
    assert d["columns"]["image"]["type"] == "image" and d["outputs"][0]["alphabet"] == "ABCXY"
    call = handle_mcp(reg, {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                            "params": {"name": "predict", "arguments": {"model": "img", "rows": [{"image": uri}]}}})
    assert call["result"]["structuredContent"]["results"][0]["code"] == res[1]["code"]


def test_image_with_a_class_output(image_sets, tmp_path, capsys):
    train, val = image_sets
    main(["run", train, "--val", val, "--target", "left", "--drop", "code", "--device", "cpu", "--steps", "60",
          "--batch", "32", "--eval-every", "30", "--runs", str(tmp_path / "runs"), "--name", "cls"])
    out = capsys.readouterr().out
    assert "3 類分類" in out and "[選定]" in out
    res, _, _ = load(str(tmp_path / "runs" / "cls")).predict([{"image": "img/0001.png"}],
                                                             base_dir=os.path.dirname(val))
    assert res[0]["left"] in ("A", "B", "C")


def test_missing_image_file_is_a_clear_error(tmp_path, capsys):
    p = tmp_path / "t.csv"
    write_csv(p, ["image", "y"], [[f"nope/{i}.png", i % 2] for i in range(20)])
    with pytest.raises(SystemExit):
        main(["run", str(p), "--target", "y", "--device", "cpu", "--runs", str(tmp_path / "runs")])
    assert "打不開第一張圖" in capsys.readouterr().out


def test_limit_and_val_on_a_table(tmp_path, capsys):
    from test_run import table as _t  # noqa: F401
    rng = np.random.default_rng(0)
    rows = [[round(x, 3), int(x > 0)] for x in rng.normal(size=200)]
    write_csv(tmp_path / "a.csv", ["x", "y"], rows[:150])
    write_csv(tmp_path / "b.csv", ["x", "y"], rows[150:])
    main(["run", str(tmp_path / "a.csv"), "--val", str(tmp_path / "b.csv"), "--limit", "100", "--target", "y",
          "--cv", "off", "--runs", str(tmp_path / "runs"), "--name", "lv"])
    out = capsys.readouterr().out
    assert "--limit：只用前 100 列" in out and "train = a.csv 的 100 列 / val = --val 檔案的 50 列" in out


def test_make_captcha_is_reproducible(tmp_path):
    pytest.importorskip("captcha")
    from buildmyml.makedata import make_captcha
    a = make_captcha(str(tmp_path / "a"), 12, seed=3, say=lambda *_: None, workers=2)
    b = make_captcha(str(tmp_path / "b"), 12, seed=3, say=lambda *_: None, workers=1)
    assert a["fingerprint"] == b["fingerprint"]
    lines = open(tmp_path / "a" / "labels.csv", encoding="utf-8").read().splitlines()
    assert lines[0] == "image,text" and len(lines) == 13 and lines[1].startswith("images/000000.png,")
