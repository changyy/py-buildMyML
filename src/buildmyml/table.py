"""讀表格、判斷每一欄的型態（附判斷理由）。"""
import csv
import hashlib
import os
import re
from dataclasses import dataclass, field

MISSING = {"", "na", "n/a", "nan", "null", "none", "?"}
BOOL_SETS = [{"0", "1"}, {"true", "false"}, {"yes", "no"}, {"y", "n"}, {"t", "f"}]
DATE_RE = re.compile(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}([ T]\d{1,2}:\d{2}(:\d{2})?)?$")
ID_NAME_RE = re.compile(r"(^|_)(id|key|uuid)$|編號", re.I)
CATEGORY_MAX = 30          # 種類數 ≤ 30
CATEGORY_FRAC = 0.05       # 或 ≤ 列數的 5%
TYPES = ("number", "category", "boolean", "text", "date", "id", "image")
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff")
CHARS_MAX_LEN, CHARS_MAX_ALPHABET = 32, 100   # 固定長度的字串可以當「每個位置一個分類」的輸出


def is_missing(v):
    return v is None or v.strip().lower() in MISSING


def to_float(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x else None  # NaN → None


@dataclass
class Column:
    name: str
    values: list                     # 原始字串（缺值是 None）
    type: str = ""
    reason: str = ""
    n_missing: int = 0
    n_unique: int = 0
    examples: list = field(default_factory=list)
    derived_from: str = ""           # 欄位運算式（若是算出來的）

    def floats(self):
        return [None if v is None else to_float(v) for v in self.values]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_table(path, sep=None):
    """CSV / TSV → {欄名: Column}（保持欄位順序）。缺值統一成 None。"""
    if sep is None:
        sep = "\t" if os.path.splitext(path)[1].lower() in (".tsv", ".tab") else ","
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, delimiter=sep)
        header = next(reader)
        rows = [r for r in reader if any(c.strip() for c in r)]
    cols = {}
    for j, name in enumerate(header):
        name = name.strip() or f"col{j}"
        vals = [None if j >= len(r) or is_missing(r[j]) else r[j].strip() for r in rows]
        cols[name] = Column(name, vals)
    return cols


def infer(col, n_rows, forced=None):
    """決定型態並寫下理由。forced = 使用者用 --type 指定。"""
    vals = [v for v in col.values if v is not None]
    col.n_missing = n_rows - len(vals)
    uniq = {}
    for v in vals:
        uniq[v] = uniq.get(v, 0) + 1
    col.n_unique = len(uniq)
    col.examples = [k for k, _ in sorted(uniq.items(), key=lambda kv: -kv[1])[:5]]
    if forced:
        col.type, col.reason = forced, f"使用者指定 --type {col.name}:{forced}"
        return col
    if not vals:
        col.type, col.reason = "text", "全部是缺值"
        return col
    n = len(vals)
    lower = {v.lower() for v in uniq}
    n_num = sum(to_float(v) is not None for v in vals)
    small = col.n_unique <= CATEGORY_MAX or col.n_unique <= CATEGORY_FRAC * n_rows
    if sum(v.lower().endswith(IMAGE_EXT) or v.startswith("data:image/") for v in vals) >= 0.95 * n:
        exts = sorted({os.path.splitext(v)[1].lower() for v in vals[:200] if not v.startswith("data:")})
        col.type, col.reason = "image", (f"95% 以上的值是圖檔（{' '.join(exts) or 'data URI'}）："
                                         "讀成像素當輸入（相對路徑以 CSV 所在的資料夾為準）")
    elif any(lower <= s for s in BOOL_SETS) and len(lower) == 2:
        col.type, col.reason = "boolean", f"只有兩種值：{' / '.join(sorted(uniq))}"
    elif n_num >= 0.95 * n:
        all_int = all(float(v).is_integer() for v in vals if to_float(v) is not None)
        if all_int and col.n_unique == n and ID_NAME_RE.search(col.name):
            col.type, col.reason = "id", "每一列都不一樣的整數，欄名像編號：預設不當輸入"
        else:
            col.type = "number"
            col.reason = f"{n_num / n:.0%} 的值是數字"
            if all_int and col.n_unique <= 10:
                col.reason += (f"；只有 {col.n_unique} 種整數值，如果是代號而不是數量"
                               f"（例如艙等），用 --type {col.name}:category")
    elif sum(bool(DATE_RE.match(v)) for v in vals) >= 0.95 * n:
        col.type, col.reason = "date", "95% 以上的值是日期格式（YYYY-MM-DD）"
    elif small:
        col.type, col.reason = "category", (f"{col.n_unique} 種值（≤ {CATEGORY_MAX} 種，"
                                            f"或 ≤ 列數的 {CATEGORY_FRAC:.0%}）")
    elif col.n_unique == n and ID_NAME_RE.search(col.name):
        col.type, col.reason = "id", "每一列都不一樣，欄名像編號：預設不當輸入"
    else:
        col.type, col.reason = "text", (f"{col.n_unique:,} 種不同的字串，幾乎每列都不一樣：不直接當輸入，"
                                        "可以用 extract / contains / len 取出特徵")
        fixed = chars_shape(vals)
        if fixed:
            col.reason += (f"；長度都是 {fixed[0]}、共 {len(fixed[1])} 種字元：當輸出時變成 {fixed[0]} 個位置、"
                           f"每個位置 {len(fixed[1])} 選 1")
    return col


def chars_shape(vals):
    """全部一樣長（≤ 32）、字元種類 ≤ 100 的字串 → (長度, 字元表)，否則 None。"""
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    n = len(vals[0])
    if not 1 <= n <= CHARS_MAX_LEN or any(len(v) != n for v in vals):
        return None
    alphabet = sorted(set("".join(vals)))
    return (n, alphabet) if len(alphabet) <= CHARS_MAX_ALPHABET else None
