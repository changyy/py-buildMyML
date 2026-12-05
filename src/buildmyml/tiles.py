"""大圖切小塊（v3）：一張幾千萬像素的照片、裡面幾十個小東西（例如空拍的海豹）→ 一般的 labels.csv，給 `run`。

為什麼要切：整張縮小的話，60 px 的海豹剩 7 px，跟冰縫分不出來；切成小塊就能用原本的解析度。

標註 CSV：一列一個物件（image、框或點、類別）；座標空白的列 = 沒有物件的圖（負例的來源）。三種輸出，各自可選：

  --size 128        有沒有物件：每個物件切 --per-object 塊（物件在塊裡的位置隨機），每張圖再切 --negatives 塊
                    完全沒有物件的；→ OUT/detect.csv（image,has_object,source）
  --count-size 256  每塊有幾個：把圖切成格子，有物件的格子全收、沒有的抽 --empty-cells 格；
                    → OUT/count.csv（image,count,source）；加總格子的數量就是整張的數量
  --crop 64         物件本身：以框的中心切一塊；→ OUT/crops.csv（image,class,w,h,source）

物件算在哪一塊：看中心點在不在塊裡（count、has_object 都一樣），一個物件只會算一次。
"""
import csv
import os
import random

from PIL import Image

Image.MAX_IMAGE_PIXELS = None   # 空拍照片常常超過 Pillow 預設的上限（防惡意大圖）；這裡讀的是自己指定的檔案


def read_objects(path, image_col, box=None, point=None, class_col=None, sep=None):
    """標註 CSV → {圖檔: [{x, y, w, h, cls}]}。box = 4 個欄名（順序不拘：取 x、y 各自的最小最大）；point = 2 個欄名。"""
    sep = sep or ("\t" if path.lower().endswith((".tsv", ".tab")) else ",")
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter=sep):
            img = r[image_col].strip()
            out.setdefault(img, [])
            if box:
                vals = [r[c].strip() for c in box]
                if not all(vals):
                    continue
                x0, x1 = sorted((float(vals[0]), float(vals[2])))
                y0, y1 = sorted((float(vals[1]), float(vals[3])))
                o = {"x": (x0 + x1) / 2, "y": (y0 + y1) / 2, "w": x1 - x0, "h": y1 - y0}
            else:
                vals = [r[c].strip() for c in point]
                if not all(vals):
                    continue
                o = {"x": float(vals[0]), "y": float(vals[1]), "w": 0.0, "h": 0.0}
            o["cls"] = r[class_col].strip() if class_col else ""
            out[img].append(o)
    return out


def inside(o, x, y, s):
    return x <= o["x"] < x + s and y <= o["y"] < y + s


def touches(o, x, y, s, pad=0):
    """物件的框（沒有框就用中心點）跟塊有沒有重疊：負例要完全沒碰到任何物件。"""
    hw, hh = o["w"] / 2 + pad, o["h"] / 2 + pad
    return o["x"] + hw > x and o["x"] - hw < x + s and o["y"] + hh > y and o["y"] - hh < y + s


class Writer:
    """三個 CSV 一起寫；同一個資料夾可以分好幾次寫（例如邊下載邊切），表頭只寫一次。"""

    HEADERS = {"detect": ["image", "has_object", "source"], "count": ["image", "count", "source"],
               "crops": ["image", "class", "w", "h", "source"]}

    def __init__(self, out):
        self.out = out
        self.files = {}

    def row(self, kind, values):
        if kind not in self.files:
            path = os.path.join(self.out, f"{kind}.csv")
            new = not os.path.exists(path)
            f = open(path, "a", encoding="utf-8", newline="")
            w = csv.writer(f)
            if new:
                w.writerow(self.HEADERS[kind])
            self.files[kind] = (f, w)
        self.files[kind][1].writerow(values)

    def close(self):
        for f, _ in self.files.values():
            f.close()
        self.files = {}


def cut_image(path, objects, out, writer, rng, size=None, per_object=1, negatives=0, count_size=None,
              empty_cells=0, crop=None, pool=0, name=None):
    """一張大圖 → 小塊 PNG（OUT/<種類>/<圖名>_….png）+ CSV 列。回傳各種各幾塊。"""
    im = Image.open(path).convert("RGB")
    W, H = im.size
    stem = name or os.path.splitext(os.path.basename(path))[0]
    src = os.path.splitext(os.path.basename(path))[0]   # 沒有副檔名：不會被當成圖片欄位
    made = {"detect_pos": 0, "detect_neg": 0, "count": 0, "crops": 0, "pool": 0}

    def save(kind, tag, box):
        d = os.path.join(out, kind)
        os.makedirs(d, exist_ok=True)
        rel = f"{kind}/{stem}_{tag}.png"
        im.crop(box).save(os.path.join(out, rel))
        return rel

    if size:
        s = size
        for k, o in enumerate(objects):
            for j in range(per_object):   # 物件中心落在塊的中間那一半（不會貼著邊被切掉）
                x = int(min(max(o["x"] - rng.uniform(s * 0.25, s * 0.75), 0), W - s))
                y = int(min(max(o["y"] - rng.uniform(s * 0.25, s * 0.75), 0), H - s))
                writer.row("detect", [save("detect", f"p{k}_{j}", (x, y, x + s, y + s)), 1, src])
                made["detect_pos"] += 1

        def random_empty(n, kind, label):
            got, tries = 0, 0
            while got < n and tries < n * 50:
                tries += 1
                x, y = rng.randrange(0, W - s + 1), rng.randrange(0, H - s + 1)
                if any(touches(o, x, y, s, pad=4) for o in objects):
                    continue
                rel = save(kind, f"n{got}", (x, y, x + s, y + s))
                writer.row(label, [rel, 0, src])
                got += 1
            return got
        made["detect_neg"] += random_empty(negatives, "detect", "detect")
        if pool:   # 候補負例：之後拿來挑「模型會誤判的」難的負例
            made["pool"] += random_empty(pool, "pool", "pool")
    if count_size:
        s = count_size
        cells, empty = [], []
        for y in range(0, H - s + 1, s):
            for x in range(0, W - s + 1, s):
                n = sum(inside(o, x, y, s) for o in objects)
                (cells if n else empty).append((x, y, n))
        cells += rng.sample(empty, min(empty_cells, len(empty)))
        for x, y, n in cells:
            writer.row("count", [save("count", f"c{x}_{y}", (x, y, x + s, y + s)), n, src])
            made["count"] += 1
    if crop:
        s = crop
        for k, o in enumerate(objects):
            x = int(min(max(o["x"] - s / 2, 0), W - s))
            y = int(min(max(o["y"] - s / 2, 0), H - s))
            writer.row("crops", [save("crops", f"o{k}", (x, y, x + s, y + s)), o["cls"], round(o["w"]), round(o["h"]), src])
            made["crops"] += 1
    return made


Writer.HEADERS["pool"] = ["image", "has_object", "source"]


def grid(W, H, s, stride=None):
    """整張圖的格子（掃描用）：stride 預設 = s（不重疊）；最後一列 / 行對齊邊緣，不漏掉邊上的物件。"""
    stride = stride or s
    xs = list(range(0, W - s + 1, stride))
    ys = list(range(0, H - s + 1, stride))
    if xs[-1] != W - s:
        xs.append(W - s)
    if ys[-1] != H - s:
        ys.append(H - s)
    return [(x, y) for y in ys for x in xs]


def tiles(annotations, images, out, image_col="image", box=None, point=None, class_col=None, size=None,
          per_object=1, negatives=0, count_size=None, empty_cells=0, crop=None, seed=0, say=print):
    """`buildmyml tiles`：整份標註 + 一個圖片資料夾。"""
    objs = read_objects(annotations, image_col, box, point, class_col)
    rng = random.Random(seed)
    os.makedirs(out, exist_ok=True)
    w = Writer(out)
    total = {}
    missing = 0
    try:
        for i, (img, objects) in enumerate(sorted(objs.items())):
            p = img if os.path.isabs(img) else os.path.join(images, img)
            if not os.path.exists(p):
                missing += 1
                continue
            made = cut_image(p, objects, out, w, rng, size, per_object, negatives, count_size, empty_cells, crop)
            for k, v in made.items():
                total[k] = total.get(k, 0) + v
            if (i + 1) % 50 == 0:
                say(f"  {i + 1:,} / {len(objs):,} 張")
    finally:
        w.close()
    n_obj = sum(len(v) for v in objs.values())
    say(f"[切塊] {len(objs) - missing:,} 張圖、{n_obj:,} 個物件" + (f"；{missing:,} 張找不到（跳過）" if missing else ""))
    if size:
        say(f"  有沒有物件 {size}×{size}：有 {total.get('detect_pos', 0):,} 塊、沒有 {total.get('detect_neg', 0):,} 塊 → {out}/detect.csv")
    if count_size:
        say(f"  每塊幾個 {count_size}×{count_size}：{total.get('count', 0):,} 塊 → {out}/count.csv")
    if crop:
        say(f"  物件 {crop}×{crop}：{total.get('crops', 0):,} 塊 → {out}/crops.csv")
    return total
