"""`buildmyml make captcha`: your own CAPTCHA images, reproducible from a seed.

The `captcha` package draws with the `secrets` module, which cannot be seeded (it is meant for passwords). Each
worker swaps it for a seeded random.Random, so the same seed and the same captcha / Pillow versions give the same
images. Output: OUT/images/000000.png … and OUT/labels.csv (image,text) — an ordinary table for `buildmyml run`.

The images also depend on the font rendering of the machine; the fingerprints printed at the end (labels and
pixels separately) tell whether two machines made the same set.
"""
import hashlib
import os
import random
import time
from multiprocessing import Pool

import numpy as np

CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CHUNK = 1000


class SeededSecrets:
    """The three `secrets` calls captcha.image makes, backed by a seeded generator."""

    def __init__(self, seed):
        self.r = random.Random(seed)

    def randbelow(self, n):
        return self.r.randrange(n)

    def randbits(self, k):
        return self.r.getrandbits(k)

    def choice(self, seq):
        return self.r.choice(seq)


def _chunk(args):
    seed, start, count, length, charset, width, height, out = args
    import captcha.image as ci
    from PIL import Image
    rng = random.Random(seed * 1_000_003 + start)  # one stream per chunk: same result with any number of processes
    ci.secrets = SeededSecrets(rng.getrandbits(64))
    gen = ci.ImageCaptcha(width=width, height=height)
    x = np.empty((count, height, width), dtype=np.uint8)
    texts = []
    for i in range(count):
        text = "".join(charset[rng.randrange(len(charset))] for _ in range(length))
        x[i] = np.asarray(gen.generate_image(text).convert("L"))
        Image.fromarray(x[i]).save(os.path.join(out, "images", f"{start + i:06d}.png"))
        texts.append(text)
    return x, texts


def versions():
    from importlib.metadata import PackageNotFoundError, version
    out = {}
    for k in ("captcha", "pillow"):
        try:
            out[k] = version(k)
        except PackageNotFoundError:
            out[k] = None
    try:
        from PIL import features
        out["freetype"] = features.version("freetype2")
    except Exception:  # noqa: BLE001
        out["freetype"] = None
    return out


def fingerprints(x, texts, charset):
    """labels / pixels separately: same labels + different pixels = the same random draws, drawn differently."""
    y = np.array([[charset.index(c) for c in t] for t in texts], dtype=np.int64)
    h = hashlib.sha256(x.tobytes())
    h.update(y.tobytes())
    return {"all": h.hexdigest()[:16], "labels": hashlib.sha256(y.tobytes()).hexdigest()[:16],
            "pixels": hashlib.sha256(x.tobytes()).hexdigest()[:16],
            "first_image": hashlib.sha256(x[0].tobytes()).hexdigest()[:12], "mean_pixel": round(float(x.mean()), 4)}


def make_captcha(out, count, seed=1, length=4, charset=CHARSET, width=160, height=60, workers=None, say=print):
    v = versions()
    if v["captcha"] is None:
        raise SystemExit("buildmyml make captcha 需要 captcha 套件：pip install captcha（或 pip install 'buildMyML[captcha]'）")
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    workers = workers or os.cpu_count()
    jobs = [(seed, s, min(CHUNK, count - s), length, charset, width, height, out) for s in range(0, count, CHUNK)]
    say(f"[產生] {count:,} 張 {width}×{height} 灰階驗證碼，{length} 個字元（{charset}），seed {seed}，{workers} 個行程")
    say("  為什麼固定 seed：captcha 套件用不能設 seed 的 secrets 模組，這裡換成可以設 seed 的亂數，同一個 seed 就是同一批圖")
    t0 = time.time()
    with Pool(workers) as pool:
        parts = pool.map(_chunk, jobs)
    x = np.concatenate([p[0] for p in parts])
    texts = [t for p in parts for t in p[1]]
    with open(os.path.join(out, "labels.csv"), "w", encoding="utf-8", newline="") as f:
        f.write("image,text\n")
        for i, t in enumerate(texts):
            f.write(f"images/{i:06d}.png,{t}\n")
    fp = fingerprints(x, texts, charset)
    dt = time.time() - t0
    say(f"  {dt:.1f} 秒 → {out}/labels.csv（image,text）＋ {out}/images/")
    say(f"  指紋：全部 {fp['all']}　答案 {fp['labels']}　像素 {fp['pixels']}　第一張 {fp['first_image']}（{texts[0]}）"
        f"　平均像素 {fp['mean_pixel']}")
    say(f"  版本：captcha {v['captcha']}　pillow {v['pillow']}　freetype {v['freetype']}"
        "（圖的長相跟這些版本有關；換機器時答案的指紋應該一樣，像素的指紋可能不同）")
    return {"count": count, "seed": seed, "seconds": round(dt, 1), "fingerprint": fp, "versions": v}
