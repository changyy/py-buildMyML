"""End to end on small synthetic tables (CPU, a few seconds each)."""
import json
import os

import numpy as np
import pytest

from buildmyml.cli import main
from buildmyml.data import Encoder, split
from buildmyml.table import Column, infer


def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join("" if v is None else str(v) for v in r) + "\n")


@pytest.fixture
def table(tmp_path):
    """y depends on x1 and grp; `after` is recorded after the fact (perfect leak)."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(300):
        x1 = rng.normal()
        grp = rng.choice(["a", "b", "c"])
        y = int(x1 + (grp == "a") * 1.5 + rng.normal() * 0.3 > 0.5)
        age = None if i % 10 == 0 else round(rng.uniform(1, 80))
        rows.append([i, round(x1, 3), grp, age, y, y, round(x1 * 2 + 1, 3)])
    p = tmp_path / "t.csv"
    write_csv(p, ["row_id", "x1", "grp", "age", "y", "after", "z"], rows)
    return str(p)


def events(run_dir):
    with open(os.path.join(run_dir, "events.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def test_split_is_reproducible_80_20():
    tr, va = split(1309)
    assert len(tr) == 1047 and len(va) == 262
    tr2, _ = split(1309)
    assert (tr == tr2).all()


def test_encoder_uses_train_statistics_only():
    c = infer(Column("v", ["1", "2", "3", None, "100"]), 5)
    e = Encoder(c, np.array([0, 1, 2]))
    assert e.median == 2.0 and e.flag is False  # the missing row is not in train
    X = e.transform()
    assert X.shape == (5, 1) and abs(X[:3, 0].mean()) < 1e-9


def test_boolean_encodes_yes_as_one():
    c = infer(Column("b", ["1", "1", "1", "0"]), 4)
    e = Encoder(c, np.arange(4))
    assert e.names == ["b=1"] and e.transform()[:, 0].tolist() == [1, 1, 1, 0]


def test_run_reports_every_step_and_drops_a_leak(table, tmp_path, capsys):
    main(["run", table, "--target", "y", "--cv", "off", "--runs", str(tmp_path / "runs"), "--name", "r"])
    out = capsys.readouterr().out
    assert "[0] 基準線" in out and "[1] 單一欄位規則" in out and "線性模型" in out
    assert "可能是資料洩漏：after" in out
    ev = events(tmp_path / "runs" / "r")
    feats = next(e for e in ev if e["kind"] == "features")
    assert "after" not in feats["columns"] and "row_id" not in feats["columns"]
    steps = {e["name"]: e for e in ev if e["kind"] == "step"}
    assert steps["線性模型"]["val"] > steps["基準線"]["val"] + 0.1
    assert os.path.exists(tmp_path / "runs" / "r" / "report.md")


def test_computed_feature_and_regression_target(table, tmp_path, capsys):
    main(["run", table, "--target", "z", "--features", "grp", "--feature", "x1sq = x1 * x1 + x1",
          "--cv", "off", "--runs", str(tmp_path / "runs"), "--name", "reg"])
    out = capsys.readouterr().out
    assert "回歸" in out and "MAE" in out and "x1sq" in out
    steps = [e for e in events(tmp_path / "runs" / "reg") if e["kind"] == "step"]
    assert steps[-1]["val"] < steps[0]["val"]  # MAE lower than guessing the mean


def test_two_targets_get_one_head_each(table, tmp_path, capsys):
    main(["run", table, "--target", "y, grp", "--drop", "after", "--cv", "off",
          "--runs", str(tmp_path / "runs"), "--name", "multi"])
    out = capsys.readouterr().out
    assert "y：train" in out and "grp：train" in out and "四個都對" in out


def test_predictions_are_compared(table, tmp_path, capsys):
    runs = str(tmp_path / "runs")
    main(["guess", "p", "--runs", runs])
    path = os.path.join(runs, "p", "predictions.md")
    text = open(path, encoding="utf-8").read().replace("| 基準線 | |", "| 基準線 | 0–100% |")
    open(path, "w", encoding="utf-8").write(text)
    main(["run", table, "--target", "y", "--cv", "off", "--runs", runs, "--name", "p"])
    out = capsys.readouterr().out
    assert "[預測 vs 實測]" in out and "✔" in out


def test_inspect_with_target_checks_leaks_without_training(table, capsys):
    main(["inspect", table, "--target", "y"])
    out = capsys.readouterr().out
    assert "可能是資料洩漏：after" in out and "線性模型" not in out


def test_bad_column_names_fail_clearly(table, tmp_path):
    with pytest.raises(SystemExit) as e:
        main(["run", table, "--target", "nope", "--runs", str(tmp_path / "runs")])
    assert e.value.code == 2


def test_imbalanced_target_uses_balanced_accuracy_and_balance_weights(tmp_path, capsys):
    """5% minority: majority-only guessing is 95% accurate but 50% balanced; --balance raises minority recall."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(1000):
        rare = int(rng.random() < 0.05)
        rows.append([round(rng.normal() + rare * 1.2, 3), round(rng.normal(), 3), rare])
    p = tmp_path / "rare.csv"
    write_csv(p, ["a", "b", "rare"], rows)
    main(["run", str(p), "--target", "rare", "--cv", "off", "--runs", str(tmp_path / "runs"), "--name", "plain"])
    out = capsys.readouterr().out
    assert "類別不平衡" in out and "平均認出率" in out and "每一類認出率" in out
    steps = {e["name"]: e for e in events(tmp_path / "runs" / "plain") if e["kind"] == "step"}
    assert abs(steps["基準線"]["val"] - 0.5) < 1e-9
    main(["run", str(p), "--target", "rare", "--cv", "off", "--balance", "--runs", str(tmp_path / "runs"), "--name", "bal"])
    out = capsys.readouterr().out
    assert "--balance：訓練時每一類的權重" in out
    bal = {e["name"]: e for e in events(tmp_path / "runs" / "bal") if e["kind"] == "step"}
    assert bal["線性模型"]["val"] > steps["線性模型"]["val"]


def test_unstable_curve_is_not_called_overfitting():
    from buildmyml.ladder import diagnose_curve
    c = lambda s, tr, va, vl: {"step": s, "train": tr, "val": va, "val_loss": vl, "train_loss": vl}
    curve = [c(500, 0.88, 0.90, 0.25), c(1000, 0.92, 0.92, 0.20), c(1500, 0.96, 0.96, 0.12), c(2000, 0.92, 0.92, 0.21)]
    names = [d[0] for d in diagnose_curve(curve, 0.5, True)]
    assert "分數不穩" in names and "過擬合" not in names


def test_imbalance_in_val_file_only_switches_to_balanced_accuracy(tmp_path, capsys):
    rng = np.random.default_rng(1)
    def rows(n, share):
        out = []
        for _ in range(n):
            rare = int(rng.random() < share)
            out.append([round(rng.normal() + rare * 1.5, 3), rare])
        return out
    write_csv(tmp_path / "tr.csv", ["a", "rare"], rows(600, 0.3))
    write_csv(tmp_path / "va.csv", ["a", "rare"], rows(400, 0.05))
    main(["run", str(tmp_path / "tr.csv"), "--target", "rare", "--val", str(tmp_path / "va.csv"), "--cv", "off",
          "--runs", str(tmp_path / "runs"), "--name", "v"])
    out = capsys.readouterr().out
    assert "只佔 val 的" in out and "train 和 val 的比例不一樣" in out and "平均認出率" in out
