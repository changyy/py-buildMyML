"""圖片欄位（v2）：一欄是圖檔路徑 → 像素 → 線性模型 → MLP → CNN，每一步回報並診斷。

和表格一樣的規則：每個轉換的參數只用 train 決定，存進 recipe.json，之後新圖照同樣的方式轉換。
圖片太多時整批訓練放不下，改成小批次（每步隨機抽 --batch 張），每 --eval-every 步量一次 train / val。
"""
import hashlib
import math
import os
import time

import numpy as np

from .data import DataError
from .report import pct

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff")
CACHE_MIN = 1000             # 至少這麼多張才存解碼後的快取
TRAIN_EVAL = 2000            # 學習曲線上的 train 分數只用前 2,000 張（省時間）
ARCH = {  # 名稱: (架構, 為什麼)
    "線性模型": ("linear", "每個像素一個權重（每個輸出各一組），加總後判斷：等於把圖片攤平成一長串數字，沒有「相鄰」的概念"),
    "MLP 512×2": ("mlp", "兩層各 512 個單元的隱藏層：能學像素之間的組合，但仍然不知道哪些像素相鄰，東西往旁邊移一格就是全新的輸入"),
    "CNN": ("cnn", "卷積：同一組 3×3 的小濾鏡掃過整張圖，東西出現在哪裡都用同一組權重；再一層層縮小，從邊緣、紋路組合成形狀"),
}


# ---------- 讀圖 ----------

def is_data_uri(v):
    return isinstance(v, str) and v.startswith("data:image/")


def open_image(v):
    from PIL import Image
    if is_data_uri(v):
        import base64
        import io
        return Image.open(io.BytesIO(base64.b64decode(v.split(",", 1)[1])))
    return Image.open(v)


def resolve(values, base):
    """相對路徑以 CSV 所在的資料夾為準；data URI 原樣保留。"""
    out = []
    for v in values:
        if v is None or is_data_uri(v) or os.path.isabs(v):
            out.append(v)
        else:
            out.append(os.path.normpath(os.path.join(base, v)))
    return out


def _load_chunk(args):
    paths, size, mode = args
    from PIL import Image
    w, h = size
    c = 1 if mode == "L" else 3
    x = np.empty((len(paths), c, h, w), dtype=np.uint8)
    resized = 0
    for i, p in enumerate(paths):
        im = open_image(p).convert(mode)
        if im.size != (w, h):
            im = im.resize((w, h), Image.BILINEAR)
            resized += 1
        a = np.asarray(im)
        x[i] = a[None] if mode == "L" else a.transpose(2, 0, 1)
    return x, resized


def _cache_key(paths, size, mode):
    h = hashlib.sha256(f"{size}|{mode}".encode())
    for p in paths:
        st = os.stat(p)
        h.update(f"{p}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    return h.hexdigest()[:24]


def cache_dir():
    return os.environ.get("BUILDMYML_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "buildmyml")


def load_pixels(values, size, mode, say=None, workers=None):
    """圖檔路徑（或 data URI）→ uint8 陣列 (n, 通道, 高, 寬)。大量圖片時用多個行程，並快取解碼結果。"""
    missing = [i for i, v in enumerate(values) if v is None]
    if missing:
        raise DataError(f"圖片欄位有 {len(missing)} 列是空的（第一個是第 {missing[0] + 1} 列）：圖片不能補值，請先拿掉這些列")
    files = [v for v in values if not is_data_uri(v)]
    gone = [p for p in files if not os.path.exists(p)]
    if gone:
        raise DataError(f"找不到 {len(gone)} 張圖，例如 {gone[0]}（相對路徑以 CSV 所在的資料夾為準）")
    use_cache = len(values) >= CACHE_MIN and len(files) == len(values)
    path = None
    if use_cache:
        t0 = time.time()
        path = os.path.join(cache_dir(), "images", _cache_key(values, size, mode) + ".npy")
        if os.path.exists(path):
            x = np.load(path)
            if say:
                say(f"讀圖：{len(values):,} 張用快取（{time.time() - t0:.1f} 秒，{path}）")
            return x
    t0 = time.time()
    if len(values) >= 2000:
        from multiprocessing import Pool
        step = 1000
        with Pool(workers or os.cpu_count()) as pool:
            parts = pool.map(_load_chunk, [(values[i:i + step], size, mode) for i in range(0, len(values), step)])
    else:
        parts = [_load_chunk((values, size, mode))]
    x = np.concatenate([p[0] for p in parts])
    resized = sum(p[1] for p in parts)
    if say:
        say(f"讀圖：{len(values):,} 張，{time.time() - t0:.1f} 秒" +
            (f"；{resized:,} 張大小不同，縮放成 {size[0]}×{size[1]}" if resized else ""))
    if use_cache:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.save(path, x)
        if say:
            say(f"解碼後的像素存成快取，下次直接讀：{path}（{x.nbytes / 2**20:,.0f} MB）", 1)
    return x


class ImageEncoder:
    """一個圖片欄位 → 像素。大小和顏色看第一張圖；要不要反轉（讓背景是 0）看 train 的平均亮度。"""

    def __init__(self, col, train_idx, pixels):
        self.name, self.type = col.name, "image"
        self.size, self.mode = self.probe(next(v for v in col.values if v is not None))
        self.mean = float(pixels[train_idx].mean())
        self.invert = self.mean > 127.5
        c = 1 if self.mode == "L" else 3
        self.shape = [c, self.size[1], self.size[0]]
        self.names = [f"{self.name}（{c}×{self.size[1]}×{self.size[0]} 像素）"]
        color = "灰階" if self.mode == "L" else "彩色 RGB"
        self.notes = [f"{self.size[0]}×{self.size[1]} {color}（依第一張圖；大小不同的會縮放）",
                      "像素 0–255 → 0–1" + (f"；背景偏亮（train 平均 {self.mean:.1f}）：反轉成 筆畫 = 1、背景 = 0，"
                                            "讓空白的地方是 0、不影響加總" if self.invert else "")]

    @staticmethod
    def probe(v):
        im = open_image(v)
        mode = "L" if im.mode in ("L", "1", "LA", "I", "I;16") else "RGB"
        return list(im.size), mode

    def state(self):
        return {"name": self.name, "type": "image", "size": self.size, "mode": self.mode, "mean": self.mean,
                "invert": self.invert, "shape": self.shape, "names": self.names, "notes": self.notes}

    @classmethod
    def from_state(cls, st):
        e = cls.__new__(cls)
        for k in ("name", "type", "size", "mode", "mean", "invert", "shape", "names", "notes"):
            setattr(e, k, st[k])
        return e

    def pixels(self, values, say=None):
        return load_pixels(values, tuple(self.size), self.mode, say=say)

    def prep(self, xb):
        """uint8 張量 (n, c, h, w) → float：0–1，必要時反轉。"""
        x = xb.float()
        return (255 - x) / 255.0 if self.invert else x / 255.0


# ---------- 模型 ----------

def build(arch, shape, out):
    import torch.nn as nn
    c, h, w = shape
    if arch == "linear":
        return nn.Sequential(nn.Flatten(), nn.Linear(c * h * w, out))
    if arch == "mlp":
        return nn.Sequential(nn.Flatten(), nn.Linear(c * h * w, 512), nn.ReLU(),
                             nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, out))
    if arch == "cnn":
        if h < 16 or w < 16:
            raise DataError(f"CNN 會把圖縮小 16 倍，圖至少要 16×16（現在 {w}×{h}）")

        def block(i, o):  # 3×3 卷積 → BatchNorm → ReLU → 長寬各減半
            return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]
        return nn.Sequential(*block(c, 32), *block(32, 64), *block(64, 128), *block(128, 128),
                             nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * (h // 16) * (w // 16), out))
    raise ValueError(arch)


def describe_cnn(shape):
    c, h, w = shape
    return (f"{c}×{h}×{w} → 4 層（3×3 卷積 32 / 64 / 128 / 128 → 每層長寬減半）→ 128×{h // 16}×{w // 16} → 輸出")


# ---------- 每個輸出的 loss / 解讀（表格和圖片共用同一套 Target） ----------

def loss_of(F, t, z, y):
    if t.kind == "chars":
        return F.cross_entropy(z.reshape(-1, len(t.classes)), y.reshape(-1), ignore_index=-1)
    w = getattr(t, "class_weight", None)
    if t.kind == "classify" and t.width == 1:
        m = y >= 0
        pw = None if w is None else z.new_tensor([w[1] / w[0]])
        return F.binary_cross_entropy_with_logits(z[m][:, 0], y[m].float(), pos_weight=pw)
    if t.kind == "classify":
        return F.cross_entropy(z, y, ignore_index=-1, weight=None if w is None else z.new_tensor(w))
    m = ~y.isnan()
    return F.mse_loss(z[m][:, 0], y[m])


def decode(t, z):
    """模型輸出（numpy）→ 預測：類別編號、字元編號 (n, L) 或原單位的數字。"""
    if t.kind == "chars":
        return z.reshape(len(z), t.length, len(t.classes)).argmax(-1)
    if t.kind == "classify":
        return (z[:, 0] > 0).astype(int) if t.width == 1 else z.argmax(1)
    return z[:, 0] * t.std + t.mean


# ---------- 訓練（小批次） ----------

def train(arch, enc, X, targets, tr, va, steps, batch, lr, device, eval_every, rep, warmup=10, lr_decay=False):
    """回傳 (model, 每個輸出的預測, 學習曲線, 訓練秒數, 參數量)。秒數只算訓練，不含中間的評估。"""
    import torch
    import torch.nn.functional as F
    from .ladder import combined
    out_w = sum(t.width for t in targets)
    ys = []
    for t in targets:
        if t.kind == "regress":
            ys.append(torch.tensor((t.y - t.mean) / t.std, dtype=torch.float32, device=device))
        else:
            ys.append(torch.tensor(t.y, device=device))
    tr_t = torch.tensor(tr, device=device)
    g = torch.Generator().manual_seed(0)
    state = {}

    def fresh():
        torch.manual_seed(0)
        state["model"] = build(arch, enc.shape, out_w).to(device)
        state["opt"] = torch.optim.AdamW(state["model"].parameters(), lr=lr)
        g.manual_seed(0)

    def step():
        idx = tr_t[torch.randint(0, len(tr), (batch,), generator=g).to(device)]
        z = state["model"](enc.prep(X[idx]))
        loss, j = 0.0, 0
        for t, y in zip(targets, ys):
            loss = loss + loss_of(F, t, z[:, j:j + t.width], y[idx])
            j += t.width
        state["opt"].zero_grad(set_to_none=True)
        loss.backward()
        state["opt"].step()
        return loss

    @torch.no_grad()
    def outputs(idx, bs=500):
        m = state["model"]
        m.eval()
        z = torch.cat([m(enc.prep(X[torch.as_tensor(idx[i:i + bs], device=device)])) for i in range(0, len(idx), bs)])
        m.train()
        return z

    def evaluate(idx):
        z = outputs(idx)
        loss, j, preds = 0.0, 0, []
        it = torch.as_tensor(idx, device=device)
        for t, y in zip(targets, ys):
            zz = z[:, j:j + t.width]
            loss += float(loss_of(F, t, zz, y[it]))
            full = np.zeros((len(t.y),) + ((t.length,) if t.kind == "chars" else ()), dtype=np.float64)
            full[idx] = decode(t, zz.cpu().numpy())
            preds.append(full.astype(np.int64) if t.kind != "regress" else full)
            j += t.width
        return loss, preds

    def sync():
        if device == "mps":
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()

    fresh()
    for _ in range(warmup):   # 暖機：第一次跑某個形狀時的初始化 / 編譯不算進速度；之後重新開始
        step()
    fresh()
    tr_eval = tr[:TRAIN_EVAL]
    curve, secs, loss_sum, loss_n = [], 0.0, 0.0, 0
    rep.say("step | train loss | train | val | 訓練秒數", 1)
    sync()
    t0 = time.time()
    for i in range(1, steps + 1):
        if lr_decay:   # 學習率從 lr 沿餘弦曲線降到 0：後段步子變小，分數不再跳來跳去
            for pg in state["opt"].param_groups:
                pg["lr"] = lr * 0.5 * (1 + math.cos(math.pi * (i - 1) / steps))
        loss = step()
        if i % 50 == 0 or i == steps:
            loss_sum += loss.item()
            loss_n += 1
        if i % eval_every == 0 or i == steps:
            sync()
            secs += time.time() - t0
            tl, tp = evaluate(tr_eval)
            vl, vp = evaluate(va)
            row = {"step": i, "loss": loss_sum / max(loss_n, 1), "train_loss": tl, "val_loss": vl,
                   "train": combined(targets, tp, tr_eval), "val": combined(targets, vp, va), "train_s": round(secs, 1)}
            ch = chars_scores(targets, tp, tr_eval), chars_scores(targets, vp, va)
            if ch[0] is not None:
                row["train_char"], row["val_char"] = ch
            curve.append(row)
            extra = (lambda a, b: f"{pct(a)} / {pct(b)}")
            one = pct if any(t.kind != "regress" for t in targets) else (lambda x: f"{x:.4f}")   # 回歸：MAE，不是百分比
            tr_s = extra(row["train_char"], row["train"]) if ch[0] is not None else one(row["train"])
            va_s = extra(row["val_char"], row["val"]) if ch[0] is not None else one(row["val"])
            rep.say(f"{i:5d} | {row['loss']:.3f} | {tr_s} | {va_s} | {secs:7.1f}", 1)
            loss_sum, loss_n = 0.0, 0
            sync()
            t0 = time.time()
    _, preds = evaluate(np.concatenate([tr_eval, va]))
    params = sum(p.numel() for p in state["model"].parameters())
    return state["model"], preds, curve, secs, params


def chars_scores(targets, preds, idx):
    """字串輸出：單字元正確率（全部位置平均）。只有一個字串輸出時才有意義。"""
    cs = [(t, p) for t, p in zip(targets, preds) if t.kind == "chars"]
    if len(cs) != 1:
        return None
    t, p = cs[0]
    m = t.valid()[idx]
    return float((p[idx][m] == t.y[idx][m]).mean()) if m.any() else None


def chars_report(t, pred, va, rep):
    m = t.valid()[va]
    yt, yp = t.y[va][m], pred[va][m]
    pos = (yp == yt).mean(0)
    per_char, full = float((yp == yt).mean()), float((yp == yt).all(1).mean())
    rep.say(f"{t.name}：單字元 {pct(per_char)}、整串 {pct(full)}（單字元的 {t.length} 次方 = {pct(per_char ** t.length)}；"
            f"各位置 {' / '.join(pct(p) for p in pos)}）", 1)
    wrong = yt != yp
    pairs = {}
    for a, b in zip(yt[wrong], yp[wrong]):
        k = f"{t.classes[a]}→{t.classes[b]}"
        pairs[k] = pairs.get(k, 0) + 1
    top = sorted(pairs.items(), key=lambda kv: -kv[1])[:8]
    if top:
        rep.say(f"最常錯（{int(wrong.sum()):,} / {wrong.size:,} 個字元錯）：" + "、".join(f"{k} {v}" for k, v in top), 1)
    return {"per_char": per_char, "full": full, "per_position": [float(p) for p in pos], "confusions": top}


# ---------- 階梯 ----------

def run_image_ladder(cols, image_col, targets, tr, va, rep, device, steps, batch, eval_every, lr=1e-3,
                     others=(), base_train=None, models=None, lr_decay=False):
    import torch
    from .ladder import SIMPLER_WITHIN, combined, diagnose_curve, fmt, metric_name
    higher_name, higher = metric_name(targets)
    col = cols[image_col]
    rep.say(f"\n[圖片] {image_col}" + (f"；其他欄位（{', '.join(others)}）這一版的圖片模型不用" if others else ""))
    try:
        size, mode = ImageEncoder.probe(next(v for v in col.values if v is not None))
    except (OSError, StopIteration) as e:
        raise DataError(f"{image_col}：打不開第一張圖（{e}）") from None
    probe_px = load_pixels(col.values, tuple(size), mode, say=lambda s, k=0: rep.say(s, 1 + k))
    enc = ImageEncoder(col, tr, probe_px)
    for n in enc.notes:
        rep.say(f"{image_col}（image）：{n}", 1)
    rep.event("features", columns=[image_col], width=int(np.prod(enc.shape)), names=enc.names,
              notes={image_col: enc.notes}, shape=enc.shape)
    X = torch.from_numpy(probe_px).to(device)
    n_ep = steps * batch / len(tr)
    rep.say(f"訓練方式：小批次，每步隨機抽 {batch} 張，{steps:,} 步（約 {n_ep:.1f} 個 epoch：每張 train 圖平均看 {n_ep:.1f} 次），"
            f"AdamW 學習率 {lr}{'，沿餘弦曲線降到 0（--lr-decay）' if lr_decay else ''}；每 {eval_every} 步量一次 train（前 {min(TRAIN_EVAL, len(tr)):,} 張）和 val", 1)

    plan = ["線性模型", "MLP 512×2", "CNN"]
    if models:   # --models linear,cnn：只跑這幾個（大資料時省時間；基準線一定跑）
        plan = [n for n in plan if ARCH[n][0] in models]
        rep.say(f"只跑 --models 指定的：{'、'.join(plan)}", 1)
    trained, prev = [], None
    for k, name in enumerate(plan):
        arch, why = ARCH[name]
        n = 2 + k
        rep.say(f"\n[{n}] {name}" + (f"：{describe_cnn(enc.shape)}" if arch == "cnn" else ""))
        rep.say(f"為什麼：{why}", 1)
        model, preds, curve, secs, params = train(arch, enc, X, targets, tr, va, steps, batch, lr, device,
                                                  eval_every, rep, lr_decay=lr_decay)
        tr_eval = tr[:TRAIN_EVAL]
        r_tr, r_va = combined(targets, preds, tr_eval), combined(targets, preds, va)
        speed = steps * batch / secs if secs else 0
        rep.say(f"參數 {params:,}　train {fmt(r_tr, higher)}　val {fmt(r_va, higher)}　{secs:.1f} 秒（{device}，"
                f"每秒 {speed:,.0f} 張）", 1)
        detail = {}
        for t, p in zip(targets, preds):
            if t.kind == "chars":
                detail[t.name] = chars_report(t, p, va, rep)
            elif t.kind == "classify":
                from .ladder import class_note
                rep.say(f"val {class_note(t, p, va)}", 1)
        if prev is not None and prev[1] is not None and r_va is not None and higher:
            d = r_va - prev[1]
            rep.say(f"跟「{prev[0]}」比：val {'+' if d >= 0 else ''}{d * 100:.1f} 個百分點；參數是它的 "
                    f"{params / prev[2]:.2f} 倍", 1)
        rep.event("step", n=n, name=name, why=why, metric=higher_name, params=params, train=r_tr, val=r_va,
                  seconds=secs, images_per_s=round(speed), curve=curve, detail=detail)
        for title, d_detail, advice in diagnose_curve(curve, base_train, higher):
            rep.event("diagnosis", step=n, title=title, detail=d_detail, advice=advice)
            rep.say(f"⚠ {title}：{d_detail}", 2)
            if advice:
                rep.say(f"→ {advice}", 3)
        trained.append({"name": name, "arch": arch, "model": model, "hidden": [], "val": r_va, "cv": None,
                        "params": params})
        prev = (name, r_va, params)

    scored = [m for m in trained if m["val"] is not None]
    best = max(scored, key=lambda m: m["val"]) if higher else min(scored, key=lambda m: m["val"])
    pick = next(m for m in scored if abs(m["val"] - best["val"]) <= SIMPLER_WITHIN)
    why = "val 最好" if pick is best else f"跟最好的「{best['name']}」差不到 {SIMPLER_WITHIN:.1%}，選比較簡單的"
    rep.say(f"\n[選定] {pick['name']}：{why}（val {fmt(pick['val'], higher)}）")
    rep.event("chosen", name=pick["name"], basis="val", score=pick["val"], why=why)
    return {"steps": [], "chosen": {**pick, "why": why}, "encs": [enc], "inputs": [image_col],
            "arch": {"kind": "image", "model": pick["arch"], "shape": enc.shape}}

