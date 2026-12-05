"""用小塊練出來的模型掃整張大圖、數有幾個（v3，`buildmyml count`）。

兩種模型、兩種數法：
  有沒有物件（二元分類，例如 tiles 的 detect.csv 練的）：窗格每次移半塊（--stride），機率 > --threshold 的窗格是「有」；
      相連（上下左右斜角）的「有」窗格算一個物件。靠很近的兩隻會黏成一個（少算），一隻被兩群窗格蓋到會多算
  每塊有幾個（回歸，例如 count.csv 練的）：不重疊的格子（跟 tiles 切 count 的格子一樣），每格預測的數量加總；
      最右、最下不滿一格的邊不掃（回報沒掃到的比例）

有標註（--truth）就對答案：每張的真實數量、差多少；分類模型另外看每個物件有沒有被某個「有」窗格蓋到（找到幾成），
以及沒蓋到任何物件的「有」群（誤判，可能是沒被標到的物件，要人看）。
"""
import csv
import os
import time

import numpy as np
from PIL import Image

from .tiles import inside, read_objects

Image.MAX_IMAGE_PIXELS = None


def mode_of(model):
    t = model.targets[0]
    if model.arch.get("kind") != "image" or len(model.targets) != 1:
        raise ValueError("count 要一個圖片模型、一個輸出（有沒有物件的二元分類，或每塊幾個的回歸）")
    if t.kind == "classify" and t.width == 1:
        return "detect"
    if t.kind == "regress":
        return "count"
    raise ValueError(f"輸出「{t.name}」是 {t.kind}：count 只接受二元分類（有沒有物件）或回歸（每塊幾個）")


def positions(n, s, stride, edge):
    xs = list(range(0, n - s + 1, stride))
    if edge and xs[-1] != n - s:
        xs.append(n - s)
    return xs


def scan(model, path, stride=None, device="cpu", batch=512):
    """→ (模式, xs, ys, 輸出格子 (len(ys), len(xs)), 圖的大小)。分類是「有」的機率，回歸是數量。"""
    import torch
    mode = mode_of(model)
    e, t = model.encoders[0], model.targets[0]
    w, h = e.size
    if w != h:
        raise ValueError(f"模型的輸入是 {w}×{h}：count 只支援正方形小塊")
    s = w
    stride = stride or (s // 2 if mode == "detect" else s)
    im = Image.open(path).convert("L" if e.mode == "L" else "RGB")
    W, H = im.size
    a = np.asarray(im)
    if a.ndim == 2:
        a = a[:, :, None]
    xs = positions(W, s, stride, edge=mode == "detect")
    ys = positions(H, s, stride, edge=mode == "detect")
    coords = [(x, y) for y in ys for x in xs]
    out = np.empty(len(coords), dtype=np.float64)
    net = model.net.to(device)
    with torch.no_grad():
        for i in range(0, len(coords), batch):
            chunk = coords[i:i + batch]
            xb = np.stack([a[y:y + s, x:x + s] for x, y in chunk]).transpose(0, 3, 1, 2)
            z = net(e.prep(torch.from_numpy(np.ascontiguousarray(xb)).to(device)))[:, 0].float().cpu().numpy()
            out[i:i + len(chunk)] = 1 / (1 + np.exp(-z)) if mode == "detect" else z * t.std + t.mean
    return mode, xs, ys, out.reshape(len(ys), len(xs)), (W, H), s


def groups(mask):
    """相連（8 個方向）的 True 格子 → 每格的群編號（0 = 不是），群數。"""
    lab = np.zeros(mask.shape, dtype=np.int32)
    n = 0
    for i, j in zip(*np.nonzero(mask)):
        if lab[i, j]:
            continue
        n += 1
        stack = [(i, j)]
        lab[i, j] = n
        while stack:
            a, b = stack.pop()
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    u, v = a + da, b + db
                    if 0 <= u < mask.shape[0] and 0 <= v < mask.shape[1] and mask[u, v] and not lab[u, v]:
                        lab[u, v] = n
                        stack.append((u, v))
    return lab, n


def figure(path, out_png, xs, ys, grid, s, mode, threshold, objects, scale=8):
    """縮小的照片：紅框 = 判斷「有」的窗格（回歸：預測 ≥ 0.5 的格子），綠圈 = 標註的物件。"""
    from PIL import ImageDraw
    im = Image.open(path).convert("RGB")
    small = im.resize((im.width // scale, im.height // scale))
    d = ImageDraw.Draw(small)
    hit = grid > threshold if mode == "detect" else grid >= 0.5
    for i, j in zip(*np.nonzero(hit)):
        x, y = xs[j] // scale, ys[i] // scale
        d.rectangle([x, y, x + s // scale, y + s // scale], outline=(255, 40, 40))
    for o in objects:
        x, y, r = o["x"] / scale, o["y"] / scale, max(o["w"], o["h"], 40) / scale / 2 + 2
        d.ellipse([x - r, y - r, x + r, y + r], outline=(40, 255, 40), width=2)
    small.save(out_png)


def count(model, images, out=None, stride=None, threshold=0.5, truth=None, device="cpu", figures=10, say=None,
          hard=False):
    """`buildmyml count`：多張大圖 → 每張的數量（+ 對答案）。truth = {圖檔名: [物件]}（用檔名對）。
    hard：把誤判的窗格（每群最有把握的一格）存成小塊 + OUT/hard_negatives.csv，加進 train 再練一次（難的負例）。"""
    say = say or (lambda m: print(m, flush=True))   # 長時間掃描：每張都馬上印出來（輸出導到檔案時也是）
    rows, fp_rows = [], []
    if out:
        os.makedirs(out, exist_ok=True)
    t0 = time.time()
    tot = {"pred": 0.0, "true": 0, "found": 0, "fp_groups": 0, "windows": 0}
    levels = sorted({threshold, 0.5, 0.9, 0.99})
    by_level = {v: {"pred": 0, "found": 0, "fp": 0} for v in levels}   # 同一次掃描，換門檻再數一次（不用重掃）
    for k, path in enumerate(images):
        t1 = time.time()
        mode, xs, ys, grid, (W, H), s = scan(model, path, stride, device)
        tot["windows"] += grid.size
        name = os.path.basename(path)
        ax, ay = np.array(xs), np.array(ys)

        def cover(lab_, o):   # 中心點落在哪些窗格裡 → 那些窗格的群編號
            jj = np.nonzero((ax <= o["x"]) & (o["x"] < ax + s))[0]
            ii = np.nonzero((ay <= o["y"]) & (o["y"] < ay + s))[0]
            return {int(g) for g in lab_[np.ix_(ii, jj)].ravel() if g}
        objects = truth.get(name) if truth is not None else None
        r = {"image": name}
        if mode == "detect":
            for v in levels:
                lv, nv = groups(grid > v)
                by_level[v]["pred"] += nv
                if objects is not None:
                    hit = set()
                    for o in objects:
                        gs = cover(lv, o)
                        by_level[v]["found"] += bool(gs)
                        hit |= gs
                    by_level[v]["fp"] += nv - len(hit)
            lab, n = groups(grid > threshold)
            r["count"] = n
            r["windows_on"] = int((grid > threshold).sum())
            if objects is not None:
                hit_groups, found = set(), 0
                for o in objects:
                    gs = cover(lab, o)
                    found += bool(gs)
                    hit_groups |= gs
                r["found"] = found
                r["fp_groups"] = n - len(hit_groups)
                tot["found"] += found
                tot["fp_groups"] += r["fp_groups"]
                new = []
                for g in sorted(set(range(1, n + 1)) - hit_groups):   # 誤判的群：最有把握的那一格，給人看
                    cells = np.argwhere(lab == g)
                    i, j = max(cells, key=lambda c: grid[c[0], c[1]])
                    new.append({"image": name, "x": xs[j], "y": ys[i], "size": s, "prob": round(float(grid[i, j]), 4)})
                if hard and out and new:
                    im = Image.open(path).convert("RGB")
                    os.makedirs(os.path.join(out, "hard"), exist_ok=True)
                    stem = os.path.splitext(name)[0]
                    for f in new:
                        f["tile"] = f"hard/{stem}_{f['x']}_{f['y']}.png"
                        im.crop((f["x"], f["y"], f["x"] + s, f["y"] + s)).save(os.path.join(out, f["tile"]))
                fp_rows += new
        else:
            r["count"] = round(float(np.clip(grid, 0, None).sum()), 2)
            # 數量是整數：每格先四捨五入再加總。回歸在空格子常給 0.2 這種「保守」的值，幾百格加起來就是幾十個不存在的物件
            r["count_rounded"] = int(np.rint(np.clip(grid, 0, None)).sum())
            tot["pred_rounded"] = tot.get("pred_rounded", 0) + r["count_rounded"]
            covered = (xs[-1] + s) * (ys[-1] + s) / (W * H)
            r["covered"] = round(covered, 4)
            if objects is not None:
                r["true_in_grid"] = sum(any(inside(o, x, y, s) for y in ys for x in xs) for o in objects)
        if objects is not None:
            r["true"] = len(objects)
            r["error"] = round(r["count"] - len(objects), 2)
            tot["true"] += len(objects)
        tot["pred"] += r["count"]
        r["seconds"] = round(time.time() - t1, 2)
        rows.append(r)
        if out and k < figures:
            figure(path, os.path.join(out, os.path.splitext(name)[0] + "_count.png"), xs, ys, grid, s, mode,
                   threshold, objects or [])
        say(f"  {name}：{r['count']}" + (f"（標註 {r['true']}）" if objects is not None else "") + f"  {r['seconds']} 秒")
    el = time.time() - t0
    say(f"\n[數量] {len(rows):,} 張，{el:.1f} 秒（每秒 {tot['windows'] / max(el, 1e-9):,.0f} 個窗格），模式："
        + ("有沒有物件 → 相連的窗格算一個" if mode == "detect" else "每格幾個 → 加總"))
    if truth is not None and rows:
        err = np.array([r["error"] for r in rows], dtype=np.float64)
        say(f"  總數：預測 {tot['pred']:,.1f}、標註 {tot['true']:,}（{(tot['pred'] - tot['true']) / max(tot['true'], 1):+.1%}）；"
            f"每張平均差 {np.abs(err).mean():.2f} 個（MAE）")
        if mode == "count":
            er = np.array([r["count_rounded"] - r["true"] for r in rows], dtype=np.float64)
            say(f"  每格四捨五入再加總：預測 {tot['pred_rounded']:,}（{(tot['pred_rounded'] - tot['true']) / max(tot['true'], 1):+.1%}）；"
                f"每張平均差 {np.abs(er).mean():.2f} 個（MAE）")
        if mode == "detect":
            say(f"  找到 {tot['found']:,} / {tot['true']:,} 個（{tot['found'] / max(tot['true'], 1):.1%}）；"
                f"沒碰到任何標註的「有」群 {tot['fp_groups']:,} 個（每張 {tot['fp_groups'] / len(rows):.2f}）：可能是誤判，"
                "也可能是沒被標到的物件，要人看")
    if mode == "detect" and rows:
        say("  換門檻（同一次掃描）：")
        for v in levels:
            b = by_level[v]
            line = f"    > {v:g}：預測 {b['pred']:,}"
            if truth is not None:
                line += (f"（標註 {tot['true']:,}，{(b['pred'] - tot['true']) / max(tot['true'], 1):+.0%}）；找到 "
                         f"{b['found'] / max(tot['true'], 1):.1%}；誤判群每張 {b['fp'] / len(rows):.2f}")
            say(line)
    if out:
        with open(os.path.join(out, "counts.csv"), "w", encoding="utf-8", newline="") as f:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(rows)
        if fp_rows:
            fp_rows.sort(key=lambda r: -r["prob"])
            with open(os.path.join(out, "false_positives.csv"), "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, ["image", "x", "y", "size", "prob"], extrasaction="ignore")
                w.writeheader()
                w.writerows(fp_rows)
            if hard:   # 跟 tiles 的 detect.csv 同樣的欄位：可以直接接在後面（路徑相對於這個資料夾）
                with open(os.path.join(out, "hard_negatives.csv"), "w", encoding="utf-8", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["image", "has_object", "source"])
                    w.writerows([r["tile"], 0, os.path.splitext(r["image"])[0]] for r in fp_rows)
                say(f"  難的負例：{len(fp_rows):,} 塊 → {out}/hard/、{out}/hard_negatives.csv（路徑相對於 {out}）")
                say("    接在 train 的 detect.csv 後面再練一次；--out 指到 detect.csv 所在的資料夾，路徑就直接對得上")
        say(f"  → {out}/counts.csv" + ("、false_positives.csv（照機率排序）" if fp_rows else "")
            + (f"、前 {min(figures, len(rows))} 張的圖（紅框 = 判斷有、綠圈 = 標註）" if figures else ""))
    return rows, tot


def load_truth(path, image_col, box=None, point=None):
    objs = read_objects(path, image_col, box, point)
    return {os.path.basename(k): v for k, v in objs.items()}
