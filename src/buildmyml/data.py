"""資料準備：讀表、算衍生欄位、判斷型態、切分、轉成模型的數字（每個決定都回報）。"""
import os

import numpy as np

from . import expr
from .known import lookup
from .table import Column, chars_shape, infer, read_table, sha256_file

SEED = 42
VAL_FRAC = 0.2
RARE = 5               # train 裡出現不到 5 次的類別併成「其他」
MISSING_FLAG_FRAC = 0.01  # 缺值超過 train 的 1% 才加「是否缺值」欄


class DataError(ValueError):
    pass


def split(n, seed=SEED, val_frac=VAL_FRAC):
    """固定 seed 打亂，前 80% train、後 20% val。"""
    idx = np.random.default_rng(seed).permutation(n)
    k = int(round(n * (1 - val_frac)))
    return idx[:k], idx[k:]


def kfold(n, k=5, seed=SEED):
    idx = np.random.default_rng(seed).permutation(n)
    folds = np.array_split(idx, k)
    for i in range(k):
        yield np.concatenate([f for j, f in enumerate(folds) if j != i]), folds[i]


def parse_types(specs):
    out = {}
    for s in specs or []:
        for part in s.split(","):
            if ":" not in part:
                raise DataError(f"--type 要寫成 欄位:型態，例如 pclass:category：{part}")
            k, v = (x.strip() for x in part.split(":", 1))
            if v not in ("number", "category", "boolean", "text", "date", "id", "image"):
                raise DataError(f"--type {k}:{v}：型態要是 number / category / boolean / text / date / id / image")
            out[k] = v
    return out


def split_list(specs):
    return [c.strip() for s in specs or [] for c in s.split(",") if c.strip()]


def row_values(cols, n):
    """給運算式用：數字欄位 → float，其他 → 字串，缺值 None。"""
    conv = {}
    for name, c in cols.items():
        conv[name] = c.floats() if c.type == "number" else c.values
    return [{name: conv[name][i] for name in cols} for i in range(n)]


def _read(path, sep, limit=None):
    cols = read_table(path, sep)
    n = len(next(iter(cols.values())).values) if cols else 0
    if n == 0:
        raise DataError(f"{path}：沒有資料列")
    if limit and limit < n:
        for c in cols.values():
            c.values = c.values[:limit]
        n = limit
    return cols, n


def load(path, sep=None, types=None, derived=(), val=None, limit=None):
    """讀檔 → (cols, info)。derived = ['名稱 = 運算式', ...]，依序算出新欄位（後面的可以用前面的）。
    val = 另一個檔案當驗證集（欄位要一樣）：train 是 path 的列（limit = 只用前幾列），val 接在後面。
    圖片欄位的相對路徑換成以各自 CSV 所在資料夾為準的完整路徑。"""
    cols, n = _read(path, sep, limit)
    sha = sha256_file(path)
    n_train, val_info = n, None
    if val:
        vcols, nv = _read(val, sep)
        if list(vcols) != list(cols):
            raise DataError(f"--val {val} 的欄位跟 {path} 不一樣：{', '.join(vcols)} ≠ {', '.join(cols)}")
        for k, c in cols.items():
            c.values = c.values + vcols[k].values
        n += nv
        val_info = {"file": val, "rows": nv, "sha256": sha256_file(val)}
    prepare_columns(cols, n, types, derived)
    for c in cols.values():
        if c.type == "image":
            from .vision import resolve
            base = os.path.dirname(os.path.abspath(path))
            vbase = os.path.dirname(os.path.abspath(val)) if val else base
            c.values = resolve(c.values[:n_train], base) + resolve(c.values[n_train:], vbase)
    return cols, {"file": path, "rows": n, "train_rows": n_train, "sha256": sha, "known": lookup(sha), "val": val_info,
                  "limit": limit}


def prepare_columns(cols, n, types=None, derived=()):
    """判斷型態（types 可以指定）、依序算出運算式欄位。訓練和之後拿模型預測新資料都走這一段。"""
    types = types or {}
    for c in cols.values():
        infer(c, n, types.get(c.name))
    for spec in derived:
        try:
            name, tree, src, names = expr.parse(spec)
        except expr.ExprError as e:
            raise DataError(str(e)) from None
        unknown = sorted(names - set(cols))
        if unknown:
            raise DataError(f"{name} = {src}：沒有欄位 {', '.join(unknown)}（有：{', '.join(cols)}）")
        vals = [expr.to_text(v) for v in expr.evaluate(tree, row_values(cols, n))]
        c = Column(name, vals, derived_from=src)
        cols[name] = infer(c, n, types.get(name))
    unknown = sorted(set(types) - set(cols))
    if unknown:
        raise DataError(f"--type 指定了不存在的欄位：{', '.join(unknown)}")
    return cols


class Encoder:
    """一個輸入欄位 → 一或多個數字。參數（中位數、平均、類別）只用 train 決定。"""

    def __init__(self, col, train_idx):
        self.col, self.name, self.type = col, col.name, col.type
        self.notes = []
        if self.type == "number":
            x = np.array([np.nan if v is None else v for v in col.floats()], dtype=np.float64)
            tr = x[train_idx]
            self.median = float(np.nanmedian(tr)) if np.isfinite(tr).any() else 0.0
            miss_tr = int(np.isnan(tr).sum())
            self.flag = miss_tr > MISSING_FLAG_FRAC * len(tr)
            filled = np.where(np.isnan(x), self.median, x)
            self.mean, self.std = float(filled[train_idx].mean()), float(filled[train_idx].std()) or 1.0
            self.names = [self.name] + ([f"{self.name}_缺值"] if self.flag else [])
            if miss_tr:
                self.notes.append(f"缺值補 train 中位數 {self.median:g}" +
                                  (f"，另加一欄「{self.name}_缺值」" if self.flag else "（缺值很少，不另加欄）"))
            self.notes.append(f"標準化：減 train 平均 {self.mean:.3g}、除以標準差 {self.std:.3g}")
        elif self.type in ("category", "boolean"):
            counts = {}
            for i in train_idx:
                v = col.values[i]
                if v is not None:
                    counts[v] = counts.get(v, 0) + 1
            levels = sorted(counts, key=lambda k: (-counts[k], k))
            if self.type == "boolean":  # 布林：基準一定是「否」，那一欄的意思就是「是」
                levels = sorted(levels, key=lambda k: k.lower() not in ("0", "false", "no", "n", "f"))
            self.ref = levels[0] if levels else None
            rare = [k for k in levels[1:] if counts[k] < RARE] if self.type == "category" else []  # 布林不併
            self.levels = [k for k in levels[1:] if k not in rare]
            self.other = bool(rare) and sum(counts[k] for k in rare) >= RARE
            self.names = [f"{self.name}={k}" for k in self.levels] + ([f"{self.name}=其他"] if self.other else [])
            self.notes.append(f"one-hot：以最常見的「{self.ref}」為基準（全 0），其他 {len(self.names)} 種各一欄"
                              + (f"；train 少於 {RARE} 次的 {len(rare)} 種併成「其他」" if rare else "")
                              + ("；缺值當基準" if col.n_missing else ""))
        elif self.type == "date":
            self.names = [f"{self.name}_年", f"{self.name}_月", f"{self.name}_星期"]
            self.notes.append("拆成年、月、星期幾，再標準化")
            parts = np.array([self._date_parts(v) for v in col.values], dtype=np.float64)
            tr = parts[train_idx]
            self.median = np.nanmedian(tr, axis=0)
            filled = np.where(np.isnan(parts), self.median, parts)
            self.mean, self.std = filled[train_idx].mean(0), filled[train_idx].std(0)
            self.std[self.std == 0] = 1.0
        else:
            raise DataError(f"{self.name} 是 {self.type}，不能直接當輸入")

    STATE = {"number": ("median", "flag", "mean", "std"), "category": ("ref", "levels", "other"),
             "boolean": ("ref", "levels", "other"), "date": ("median", "mean", "std")}

    def state(self):
        """訓練時決定的一切（中位數、平均、類別……），存進 recipe.json；之後新資料照同樣的方式轉換。"""
        st = {"name": self.name, "type": self.type, "names": self.names, "notes": self.notes}
        for k in self.STATE[self.type]:
            v = getattr(self, k)
            st[k] = v.tolist() if isinstance(v, np.ndarray) else v
        return st

    @classmethod
    def from_state(cls, st):
        e = cls.__new__(cls)
        e.col, e.name, e.type, e.names, e.notes = None, st["name"], st["type"], st["names"], st.get("notes", [])
        for k in cls.STATE[e.type]:
            v = st[k]
            setattr(e, k, np.array(v, dtype=np.float64) if e.type == "date" else v)
        return e

    def unseen(self, col):
        """新資料裡 train 沒出現過的類別：{值: 次數}（會當成「其他」或基準）。"""
        if self.type not in ("category", "boolean"):
            return {}
        known = set(self.levels) | {self.ref}
        out = {}
        for v in col.values:
            if v is not None and v not in known:
                out[v] = out.get(v, 0) + 1
        return out

    @staticmethod
    def _date_parts(v):
        import datetime as dt
        if v is None:
            return (np.nan, np.nan, np.nan)
        s = v.replace("/", "-").split(" ")[0].split("T")[0]
        try:
            d = dt.date(*map(int, s.split("-")))
        except (ValueError, TypeError):
            return (np.nan, np.nan, np.nan)
        return (d.year, d.month, d.weekday())

    def transform(self, col=None):
        c = self.col if col is None else col
        if self.type == "number":
            x = np.array([np.nan if v is None else v for v in c.floats()], dtype=np.float64)
            out = [(np.where(np.isnan(x), self.median, x) - self.mean) / self.std]
            if self.flag:
                out.append(np.isnan(x).astype(np.float64))
            return np.stack(out, 1)
        if self.type in ("category", "boolean"):
            idx = {k: j for j, k in enumerate(self.levels)}
            M = np.zeros((len(c.values), len(self.names)))
            for i, v in enumerate(c.values):
                if v is None or v == self.ref:
                    continue
                if v in idx:
                    M[i, idx[v]] = 1
                elif self.other:
                    M[i, -1] = 1
            return M
        parts = np.array([self._date_parts(v) for v in c.values], dtype=np.float64)
        return (np.where(np.isnan(parts), self.median, parts) - self.mean) / self.std


IMBALANCED = 0.2   # 最少的一類佔 train 不到 20%：主要指標改用平均認出率（balanced accuracy）


class Target:
    """一個輸出欄位：分類（類別 / 布林）、一樣長的字串（每個位置一個分類）或回歸（數字）。"""

    def __init__(self, col, train_idx, balance=False, val_idx=None, balanced=None):
        self.col, self.name = col, col.name
        self.val_shares = None
        self.balanced, self.class_weight = False, None
        if col.type in ("category", "boolean"):
            self.kind = "classify"
            counts = {}
            for i in train_idx:
                v = col.values[i]
                if v is not None:
                    counts[v] = counts.get(v, 0) + 1
            self.classes = sorted(counts, key=lambda k: (-counts[k], k))
            if len(self.classes) < 2:
                raise DataError(f"輸出欄位 {self.name} 在 train 裡只有一種值，沒有東西可學")
            if len(self.classes) == 2:  # 二元：正類 = 1 / true / yes，否則 = 少數類
                pos = [k for k in self.classes if k.lower() in ("1", "true", "yes", "y", "t")]
                self.classes = [k for k in self.classes if k not in pos] + pos if pos else self.classes
            self.width = 1 if len(self.classes) == 2 else len(self.classes)
            m = {k: j for j, k in enumerate(self.classes)}
            self.y = np.array([m.get(v, -1) if v is not None else -1 for v in col.values], dtype=np.int64)
            n = np.array([counts[k] for k in self.classes], dtype=np.float64)
            self.shares = n / n.sum()
            self.balanced = bool(self.shares.min() < IMBALANCED)
            if val_idx is not None and len(val_idx):   # val 的比例可能跟 train 不一樣（例如另一個 --val 檔案）
                vy = self.y[np.asarray(val_idx)]
                vy = vy[vy >= 0]
                if len(vy):
                    self.val_shares = np.bincount(vy, minlength=len(self.classes)) / len(vy)
                    self.balanced = self.balanced or bool(self.val_shares.min() < IMBALANCED)
            if balanced is not None:   # k-fold 沿用整體的判斷
                self.balanced = balanced
            if balance:   # 每一類的權重 = 總數 /（類別數 × 這一類的數量）：少數類答錯的代價變大
                self.class_weight = n.sum() / (len(n) * n)
        elif col.type == "text" and chars_shape(col.values):
            self.kind = "chars"
            self.length, alphabet = chars_shape([col.values[i] for i in train_idx])
            self.classes = alphabet
            self.width = self.length * len(self.classes)
            self.y = self._chars(col.values)
        elif col.type == "number":
            self.kind = "regress"
            x = np.array([np.nan if v is None else v for v in col.floats()], dtype=np.float64)
            self.mean, self.std = float(np.nanmean(x[train_idx])), float(np.nanstd(x[train_idx])) or 1.0
            self.y = x
            self.width = 1
        else:
            raise DataError(f"輸出欄位 {self.name} 是 {col.type}：要是類別、布林、數字，或一樣長的字串"
                            "（可以用 --type 或運算式轉換）")

    def _chars(self, values):
        """字串 → (n, 長度) 的字元編號；缺值、長度不對、train 沒看過的字元 → 整列 -1（不算分）。"""
        m = {c: j for j, c in enumerate(self.classes)}
        y = np.full((len(values), self.length), -1, dtype=np.int64)
        for i, v in enumerate(values):
            if v is not None and len(v) == self.length and all(c in m for c in v):
                y[i] = [m[c] for c in v]
        return y

    def state(self):
        st = {"name": self.name, "kind": self.kind, "width": self.width}
        if self.kind == "chars":
            st["classes"], st["length"] = self.classes, self.length
        elif self.kind == "classify":
            st["classes"], st["balanced"] = self.classes, self.balanced
        else:
            st["mean"], st["std"] = self.mean, self.std
        return st

    @classmethod
    def from_state(cls, st):
        t = cls.__new__(cls)
        t.col, t.name, t.kind, t.width = None, st["name"], st["kind"], st["width"]
        t.balanced, t.class_weight = st.get("balanced", False), None
        if t.kind == "chars":
            t.classes, t.length = st["classes"], st["length"]
        elif t.kind == "classify":
            t.classes = st["classes"]
        else:
            t.mean, t.std = st["mean"], st["std"]
        return t

    def encode(self, col):
        """新資料裡如果也有答案：轉成跟訓練時一樣的編號 / 數字，用來打分數。"""
        if self.kind == "chars":
            return self._chars(col.values)
        if self.kind == "classify":
            m = {k: j for j, k in enumerate(self.classes)}
            return np.array([m.get(v, -1) if v is not None else -1 for v in col.values], dtype=np.int64)
        return np.array([np.nan if v is None else v for v in col.floats()], dtype=np.float64)

    def valid(self):
        if self.kind == "chars":
            return (self.y >= 0).all(1)
        return self.y >= 0 if self.kind == "classify" else ~np.isnan(self.y)

    def describe(self):
        if self.kind == "chars":
            k = len(self.classes)
            return (f"{self.length} 個字元的字串：每個位置一個分類、{k} 選 1（{''.join(self.classes)}）；"
                    f"模型輸出 {self.length} × {k} = {self.width} 個數字")
        if self.kind == "classify":
            if self.width == 1:
                text = f"二元分類：{self.classes[0]} / {self.classes[1]}（模型輸出 1 個數字：是「{self.classes[1]}」的機率）"
            else:
                text = f"{len(self.classes)} 類分類：{', '.join(self.classes[:8])}{' …' if len(self.classes) > 8 else ''}"
            if self.balanced:
                vs = self.val_shares
                if self.shares.min() < IMBALANCED or vs is None:
                    j, where, sh = int(self.shares.argmin()), "train", self.shares
                else:
                    j, where, sh = int(vs.argmin()), "val", vs
                text += (f"\n  類別不平衡：「{self.classes[j]}」只佔 {where} 的 {sh[j]:.1%}，全猜多數類的正確率就有 "
                         f"{sh.max():.1%}。主要指標改用平均認出率（每一類各自猜對的比例取平均），正確率另外列")
                if where == "val":
                    text += (f"\n  train 和 val 的比例不一樣：train 裡「{self.classes[j]}」佔 {self.shares[j]:.1%}、val 只有 "
                             f"{vs[j]:.1%}（訓練時看到的比例，跟真的拿去用時不同）")
                if self.class_weight is not None:
                    text += "\n  --balance：訓練時每一類的權重 " + "、".join(
                        f"{k} ×{w:.2f}" for k, w in zip(self.classes, self.class_weight)) + "（少數類答錯的代價變大）"
            return text
        return f"回歸：預測數字（train 平均 {self.mean:.4g}、標準差 {self.std:.4g}）"
