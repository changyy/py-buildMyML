"""Save the chosen model with everything needed to use it, and use it on new rows.

runs/<name>/model/
  model.pt      weights (torch state_dict, CPU)
  recipe.json   how to turn a raw row into the model's numbers: column types, the expressions for computed columns,
                every statistic taken from train (medians, means, standard deviations, category levels), the outputs

New rows go through exactly the steps used in training, with train's statistics. Nothing is re-fitted on new data.
"""
import json
import os

import numpy as np

from . import data
from ._version import __version__
from .table import Column

FORMAT = 1


def save(run_dir, model, name, hidden, encs, targets, inputs, info, extra, arch=None):
    import torch
    d = os.path.join(run_dir, "model")
    os.makedirs(d, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, os.path.join(d, "model.pt"))
    recipe = {
        "format": FORMAT, "buildmyml": __version__, "model": name, "hidden": list(hidden),
        "arch": arch or {"kind": "table"},
        "width": int(sum(len(e.names) for e in encs)),
        "inputs": list(inputs), "encoders": [e.state() for e in encs], "targets": [t.state() for t in targets],
        "trained_on": {"file": os.path.basename(info["file"]), "sha256": info["sha256"]}, **extra,
    }
    with open(os.path.join(d, "recipe.json"), "w", encoding="utf-8") as f:
        json.dump(recipe, f, ensure_ascii=False, indent=1)
    return d


class Model:
    """A trained model: `Model(run_dir).predict(rows)` → one dict per row."""

    def __init__(self, run_dir):
        import torch
        from .ladder import build
        d = os.path.join(run_dir, "model")
        path = os.path.join(d, "recipe.json")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{run_dir}：沒有 model/recipe.json（用 buildMyML 1.1 以後的 run 練出來的才有）")
        with open(path, encoding="utf-8") as f:
            self.recipe = r = json.load(f)
        if r.get("format", 1) > FORMAT:
            raise ValueError(f"{run_dir} 是較新版 buildMyML 存的（format {r['format']}），請更新 buildMyML")
        self.run_dir = run_dir
        self.arch = r.get("arch") or {"kind": "table"}
        self.targets = [data.Target.from_state(s) for s in r["targets"]]
        out = sum(t.width for t in self.targets)
        if self.arch["kind"] == "image":
            from . import vision
            self.encoders = [vision.ImageEncoder.from_state(s) for s in r["encoders"]]
            self.net = vision.build(self.arch["model"], self.arch["shape"], out)
        else:
            self.encoders = [data.Encoder.from_state(s) for s in r["encoders"]]
            self.net = build(r["width"], r["hidden"], out)
        self.net.load_state_dict(torch.load(os.path.join(d, "model.pt"), map_location="cpu", weights_only=True))
        self.net.eval()

    # ---------- raw rows → columns ----------

    def columns(self, rows, base_dir=None):
        """rows: list of {column: value} (strings or numbers; missing = None or absent) → prepared columns + notes.
        Image columns: a file path (relative to base_dir, default the current folder) or a data URI."""
        r = self.recipe
        names = list(r["source_columns"])
        for row in rows:
            names += [k for k in row if k not in names]
        notes = []
        absent = [c for c in r["source_columns"] if all(c not in row for row in rows)]
        needed = set(r["needs"])
        miss = [c for c in absent if c in needed]
        if miss:
            notes.append(f"沒有欄位 {', '.join(miss)}：全部當缺值（用訓練時的補值方式）")
        cols = {}
        for c in names:
            vals = []
            for row in rows:
                v = row.get(c)
                if v is not None and not isinstance(v, str):
                    v = repr(v) if isinstance(v, float) else str(v)
                vals.append(None if v is None or v.strip() == "" else v.strip())
            cols[c] = Column(c, vals)
        types = {c: t for c, t in r["types"].items() if c in cols or c in r["features"]}
        data.prepare_columns(cols, len(rows), types, [f"{k} = {v}" for k, v in r["features"].items()])
        if self.arch["kind"] == "image":
            from .vision import resolve
            for e in self.encoders:
                if e.name in cols:
                    cols[e.name].values = resolve(cols[e.name].values, base_dir or os.getcwd())
        return cols, notes

    def matrix(self, cols):
        if self.arch["kind"] == "image":
            import torch
            e = self.encoders[0]
            if e.name not in cols:
                raise ValueError(f"需要圖片欄位 {e.name}（圖檔路徑或 data:image/png;base64,…）")
            return e.prep(torch.from_numpy(e.pixels(cols[e.name].values))), []
        X = np.concatenate([e.transform(cols[e.name]) for e in self.encoders], 1)
        notes = []
        for e in self.encoders:
            u = e.unseen(cols[e.name])
            if u:
                where = "「其他」" if e.other else f"基準「{e.ref}」"
                notes.append(f"{e.name}：train 沒出現過的 {'、'.join(list(u)[:5])}（{sum(u.values())} 列）當成{where}")
        return X, notes

    # ---------- predict ----------

    def predict(self, rows, explain=False, base_dir=None):
        """→ (results, notes, cols). results: one dict per row with the prediction(s) and probabilities."""
        import torch
        cols, notes = self.columns(rows, base_dir)
        X, more = self.matrix(cols)
        with torch.no_grad():
            if self.arch["kind"] == "image":
                z = torch.cat([self.net(X[i:i + 500]) for i in range(0, len(X), 500)]).numpy()
            else:
                z = self.net(torch.tensor(X, dtype=torch.float32)).numpy()
        out = [{} for _ in rows]
        j = 0
        for t in self.targets:
            zz = z[:, j:j + t.width]
            j += t.width
            for i in range(len(rows)):
                if t.kind == "chars":
                    zz3 = zz[i].reshape(t.length, len(t.classes))
                    e = np.exp(zz3 - zz3.max(1, keepdims=True))
                    p = e / e.sum(1, keepdims=True)
                    k = p.argmax(1)
                    out[i][t.name] = "".join(t.classes[j] for j in k)
                    out[i][f"{t.name}_prob"] = round(float(np.prod(p[np.arange(t.length), k])), 4)  # 整串都對的機率
                    out[i][f"{t.name}_chars"] = [round(float(x), 4) for x in p[np.arange(t.length), k]]
                elif t.kind == "classify" and t.width == 1:
                    p = float(1 / (1 + np.exp(-zz[i, 0])))
                    out[i][t.name] = t.classes[int(p > 0.5)]
                    out[i][f"{t.name}_prob"] = round(p, 4)      # probability of classes[1]
                elif t.kind == "classify":
                    e = np.exp(zz[i] - zz[i].max())
                    p = e / e.sum()
                    k = int(p.argmax())
                    out[i][t.name] = t.classes[k]
                    out[i][f"{t.name}_prob"] = round(float(p[k]), 4)
                else:
                    out[i][t.name] = round(float(zz[i, 0] * t.std + t.mean), 6)
        if explain:
            for i, why in enumerate(self.explain(X)):
                if why is not None:
                    out[i]["_explain"] = why
        return out, notes + more, cols

    def explain(self, X):
        """Linear model with one output only: each input number × its weight = how far it pushed this row."""
        if self.arch["kind"] != "table" or self.recipe["hidden"] or len(self.targets) != 1 or self.targets[0].width != 1:
            return [None] * len(X)
        lin = self.net[-1]
        w, b = lin.weight.detach().numpy()[0], float(lin.bias.detach().numpy()[0])
        names = [n for e in self.encoders for n in e.names]
        res = []
        for x in X:
            parts = sorted(((n, float(v * wi)) for n, v, wi in zip(names, x, w) if abs(v * wi) >= 0.005),
                           key=lambda kv: -abs(kv[1]))
            res.append({"bias": round(b, 3), "parts": [(n, round(c, 3)) for n, c in parts]})
        return res

    def score(self, cols, results):
        """If the new rows also have the answer column(s): how often the model is right (or the MAE)."""
        out = {}
        for t in self.targets:
            if t.name not in cols:
                continue
            y = t.encode(cols[t.name])
            if t.kind == "chars":
                m = (y >= 0).all(1)
                if m.any():
                    pred = np.array([r[t.name] for r in results])[m]
                    truth = np.array(cols[t.name].values, dtype=object)[m]
                    out[t.name] = ("整串正確率", float(np.mean(pred == truth)), int(m.sum()))
            elif t.kind == "classify":
                m = y >= 0
                if m.any():
                    pred = np.array([t.classes.index(r[t.name]) for r in results])
                    out[t.name] = ("正確率", float((pred[m] == y[m]).mean()), int(m.sum()))
            else:
                m = ~np.isnan(y)
                if m.any():
                    pred = np.array([r[t.name] for r in results])
                    out[t.name] = ("MAE", float(np.abs(pred[m] - y[m]).mean()), int(m.sum()))
        return out


def load(run_dir):
    """`buildmyml.load("runs/titanic").predict([{"sex": "female", "pclass": 3, "age": 8}])`"""
    return Model(run_dir)


def parse_row(spec):
    """'sex=female, age=8, pclass=3' → {'sex': 'female', 'age': '8', 'pclass': '3'}"""
    import re
    row = {}
    for part in re.split(r",(?=[^,=]+=)", spec):  # 逗號後面接「欄位=」才算下一欄：值裡可以有逗號（Doe, Miss. Jane）
        if not part.strip():
            continue
        if "=" not in part:
            raise ValueError(f"--row 要寫成 欄位=值, 欄位=值：{part.strip()}")
        k, v = part.split("=", 1)
        row[k.strip()] = v.strip()
    return row
