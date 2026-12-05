"""往上試的階梯：基準線 → 單一欄位規則 → 線性模型 → 小 MLP →（值得的話）大 MLP。每一步都回報並診斷。"""
import time

import numpy as np

from .data import Encoder, kfold
from .report import pct, table

LEAK_ACC = 0.95        # 單一欄位規則的 val 正確率到這裡：懷疑資料洩漏
PURE_MIN_FRAC = 0.05   # 「有值的列全部同一類」至少要佔 train 的 5% 才算
OVERFIT_GAP = 0.10     # train − val 超過 10 個百分點
CV_MAX_ROWS = 5000     # 資料少於這個列數才跑 5-fold
SIMPLER_WITHIN = 0.005  # 分數差不到 0.5 個百分點：選比較簡單的模型
MODELS = {  # 名稱: (隱藏層, 學習率, 步數)
    "線性模型": ((), 0.05, 1000),
    "MLP 16": ((16,), 0.01, 1000),
    "MLP 512×2": ((512, 512), 0.001, 3000),
}


# ---------- 指標 ----------

def metric_name(targets):
    kinds = {t.kind for t in targets}
    if any(getattr(t, "balanced", False) for t in targets) and kinds <= {"classify", "chars"}:
        return "平均認出率（balanced accuracy：每一類各自猜對的比例取平均）", True
    if kinds == {"chars"}:
        return "整串正確率（每個位置都對才算對）", True
    if kinds <= {"classify", "chars"}:
        return "正確率", True
    if kinds == {"regress"}:
        return "MAE（平均絕對誤差，越小越好）", False
    return "各輸出指標的平均（分類：正確率；回歸：1 − MAE/標準差）", True


def score(t, pred, idx):
    """一個輸出在 idx 上的分數。分類 pred 是類別編號；回歸 pred 是原單位的數字。"""
    m = t.valid()[idx]
    if not m.any():
        return None
    if t.kind == "chars":
        return float((pred[idx][m] == t.y[idx][m]).all(1).mean())
    if t.kind == "classify":
        if t.balanced:
            return float(np.mean(recalls(t, pred, idx)))
        return float((pred[idx][m] == t.y[idx][m]).mean())
    return float(np.abs(pred[idx][m] - t.y[idx][m]).mean())


def recalls(t, pred, idx):
    """每一類的認出率：這一類的列裡，猜對幾成（只算 idx 裡有出現的類別）。"""
    yt, yp = t.y[idx], pred[idx]
    return [float((yp[yt == c] == c).mean()) for c in range(len(t.classes)) if (yt == c).any()]


def class_note(t, pred, idx):
    """分類輸出：正確率 + 每一類的認出率（類別不平衡時最重要的一行）。"""
    if t.kind != "classify":
        return None
    m = t.valid()[idx]
    yt, yp = t.y[idx][m], pred[idx][m]
    acc = float((yt == yp).mean())
    parts = [f"{t.classes[c]} {float((yp[yt == c] == c).mean()):.1%}（{int((yt == c).sum()):,} 個）"
             for c in range(len(t.classes)) if (yt == c).any()]
    return f"正確率 {acc:.1%}；每一類認出率：" + "、".join(parts)


def combined(targets, preds, idx):
    vals = []
    for t, p in zip(targets, preds):
        s = score(t, p, idx)
        if s is None:
            continue
        if len(targets) > 1 and t.kind == "regress":
            s = 1 - s / t.std
        vals.append(s)
    return float(np.mean(vals)) if vals else None


def all_correct(targets, preds, idx):
    if len(targets) < 2 or any(t.kind != "classify" for t in targets):
        return None
    ok = np.ones(len(idx), bool)
    for t, p in zip(targets, preds):
        ok &= (p[idx] == t.y[idx]) & t.valid()[idx]
    return float(ok.mean())


def fmt(x, higher):
    if x is None:
        return "—"
    return pct(x) if higher else f"{x:.4g}"


# ---------- 0. 基準線 ----------

def baseline_preds(t, tr):
    if t.kind == "chars":
        ok = t.y[tr][t.valid()[tr]]
        best = [int(np.bincount(ok[:, j], minlength=len(t.classes)).argmax()) for j in range(t.length)]
        return np.tile(best, (len(t.y), 1)), f"每個位置都猜 train 最常見的字：「{''.join(t.classes[b] for b in best)}」"
    if t.kind == "classify":
        maj = np.bincount(t.y[tr][t.y[tr] >= 0]).argmax()
        return np.full(len(t.y), maj), f"全部猜最多的「{t.classes[maj]}」"
    mean = float(np.nanmean(t.y[tr]))
    return np.full(len(t.y), mean), f"全部猜 train 平均 {mean:.4g}"


# ---------- 1. 單一欄位規則 ----------

def rule_for(col, t, tr):
    """只看一個欄位的最好規則（用 train 決定）→ (每列預測, 規則說明)。"""
    y = t.y
    valid = t.valid()
    if t.kind == "chars" or col.type == "image":
        return None
    if t.kind == "regress":
        if col.type not in ("category", "boolean"):
            return None
        groups = {}
        for i in tr:
            if valid[i]:
                groups.setdefault(col.values[i], []).append(y[i])
        overall = float(np.nanmean(y[tr]))
        means = {k: float(np.mean(v)) for k, v in groups.items()}
        pred = np.array([means.get(v, overall) for v in col.values])
        return pred, f"每種「{col.name}」猜該組的 train 平均"
    k = len(t.classes)
    maj = np.bincount(y[tr][y[tr] >= 0], minlength=k).argmax()
    if col.type in ("category", "boolean", "text") or col.type == "number" and col.n_unique <= 10:
        groups = {}
        for i in tr:
            if valid[i]:
                key = col.values[i]
                groups.setdefault(key, np.zeros(k, int))[y[i]] += 1
        best = {key: int(c.argmax()) for key, c in groups.items()}
        pred = np.array([best.get(v, maj) for v in col.values])
        shown = [f"{'缺值' if key is None else key} → {t.classes[c]}" for key, c in
                 sorted(best.items(), key=lambda kv: -groups[kv[0]].sum())[:4]]
        more = f" …（共 {len(best)} 種）" if len(best) > 4 else ""
        return pred, "；".join(shown) + more
    if col.type == "number":
        x = np.array([np.nan if v is None else v for v in col.floats()])
        cands = []
        present = ~np.isnan(x)
        trm = np.zeros(len(x), bool)
        trm[tr] = True
        # 有沒有值
        for a in range(k):
            for b in range(k):
                pred = np.where(present, a, b)
                cands.append(((pred[tr] == y[tr])[valid[tr]].mean(), pred,
                              f"有值 → {t.classes[a]}；缺值 → {t.classes[b]}"))
        # 門檻（二元才試）
        if k == 2:
            qs = np.unique(np.nanquantile(x[tr], np.linspace(0.05, 0.95, 19)))
            for q in qs:
                for lo in (0, 1):
                    pred = np.where(np.isnan(x), maj, np.where(x <= q, lo, 1 - lo))
                    cands.append(((pred[tr] == y[tr])[valid[tr]].mean(), pred,
                                  f"{col.name} ≤ {q:g} → {t.classes[lo]}；否則 → {t.classes[1 - lo]}"))
        _, pred, text = max(cands, key=lambda c: c[0])
        return pred, text
    return None


def purity_leak(col, t, tr):
    """「這欄有值的列，答案全部一樣」：常見於事後才記錄的欄位（例如遺體編號）。"""
    if t.kind != "classify" or col.n_missing == 0:
        return None
    pres = [i for i in tr if col.values[i] is not None and t.y[i] >= 0]
    if len(pres) < PURE_MIN_FRAC * len(tr):
        return None
    ys = t.y[pres]
    if (ys == ys[0]).all():
        return f"train 裡「{col.name}」有值的 {len(pres)} 列，答案全部是「{t.classes[ys[0]]}」"
    return None


# ---------- 2+. 神經網路（線性模型 = 沒有隱藏層） ----------

def build(width, hidden, out):
    import torch.nn as nn
    layers, d = [], width
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


def train_net(X, targets, tr, va, hidden, lr, steps, device, seed=0, every=50):
    import torch
    import torch.nn.functional as F
    from .vision import decode, loss_of
    torch.manual_seed(seed)
    out = sum(t.width for t in targets)
    model = build(X.shape[1], hidden, out).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt = torch.tensor(X, dtype=torch.float32, device=device)
    ys = []
    for t in targets:
        if t.kind in ("classify", "chars"):
            ys.append(torch.tensor(t.y, device=device))
        else:
            ys.append(torch.tensor((t.y - t.mean) / t.std, dtype=torch.float32, device=device))
    masks = [torch.tensor(t.valid(), device=device) for t in targets]
    tr_t, va_t = torch.tensor(tr, device=device), torch.tensor(va, device=device)

    def losses(logits, idx):
        total, j = 0.0, 0
        for t, y, m in zip(targets, ys, masks):
            z = logits[:, j:j + t.width]
            j += t.width
            mi = m[idx]
            if not mi.any():
                continue
            total = total + loss_of(F, t, z[idx][mi], y[idx][mi])
        return total

    def predict(logits):
        preds, j = [], 0
        z = logits.detach().cpu().numpy()
        for t in targets:
            preds.append(decode(t, z[:, j:j + t.width]))
            j += t.width
        return preds

    curve = []
    sync = torch.mps.synchronize if device == "mps" else (torch.cuda.synchronize if device == "cuda" else (lambda: None))
    sync()
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        logits = model(Xt)
        loss = losses(logits, tr_t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % every == 0 or step == steps:
            with torch.no_grad():
                lg = model(Xt)
                p = predict(lg)
                curve.append({"step": step, "train_loss": float(losses(lg, tr_t)), "val_loss": float(losses(lg, va_t)),
                              "train": combined(targets, p, tr), "val": combined(targets, p, va)})
    sync()
    secs = time.perf_counter() - t0
    with torch.no_grad():
        preds = predict(model(Xt))
    params = sum(p.numel() for p in model.parameters())
    return model, preds, curve, secs, params


# ---------- 診斷 ----------

def diagnose_curve(curve, base_train, higher):
    out = []
    last = curve[-1]
    if higher and last["train"] is not None and last["val"] is not None:
        gap = last["train"] - last["val"]
        best = min(curve, key=lambda c: c["val_loss"])
        late = best["step"] < 0.7 * last["step"]
        if gap > OVERFIT_GAP and late:
            detail = (f"train {pct(last['train'])}、val {pct(last['val'])}，差 {gap * 100:.1f} 個百分點；"
                      f"val loss 在第 {best['step']} 步最低，之後變差（模型開始背 train 的答案）")
            advice = "更多資料、更小的模型、早一點停（在 val loss 最低的那一步）"
            if best["val"] is not None and last["val"] > best["val"] + 0.01:
                detail += (f"。但 val 分數還從那一步的 {pct(best['val'])} 升到 {pct(last['val'])}：答錯的題目越錯越有把握"
                           "（loss 變大），答對的題目還在變多")
                advice = "更多資料；這裡在 val loss 最低時停，分數反而比較低"
            out.append(("過擬合", detail, advice))
        if base_train is not None and last["train"] <= base_train + 0.02:
            out.append(("學不起來", f"連 train 都只有 {pct(last['train'])}，跟基準線 {pct(base_train)} 差不多",
                        "檢查輸入欄位和型態判斷，或調學習率"))
    if higher and len(curve) >= 3 and last["train"] is not None and last["val"] is not None:
        top = max(curve[len(curve) // 2:-1], key=lambda c: c["val"] if c["val"] is not None else -1)
        if (top["val"] is not None and top["val"] - last["val"] > 0.02 and top["train"] is not None
                and top["train"] - last["train"] > 0.02):
            out.append(("分數不穩", f"第 {top['step']} 步 val {pct(top['val'])}，最後掉到 {pct(last['val'])}，train 也一起掉"
                        f"（{pct(top['train'])} → {pct(last['train'])}）：不是過擬合，是學習率固定、每一步都跨太大，停在哪一步全看運氣",
                        "--lr-decay（學習率後段慢慢降到 0），或加步數"))
    k = max(1, int(len(curve) * 0.8) - 1)
    v80, vend = curve[k]["val_loss"], last["val_loss"]
    lowest = min(c["val_loss"] for c in curve)
    if len(curve) >= 5 and vend < v80 * 0.99 and curve[-2]["val_loss"] > vend and vend <= lowest * 1.01:
        out.append(("還沒收斂", f"最後 20% 的步數 val loss 還在下降（{v80:.4f} → {vend:.4f}）", "加步數再練"))
    return out


def confusion_note(t, pred, va):
    if t.kind != "classify":
        return None
    m = t.valid()[va]
    yt, yp = t.y[va][m], pred[va][m]
    wrong = yt != yp
    if not wrong.any():
        return None
    pairs = {}
    for a, b in zip(yt[wrong], yp[wrong]):
        pairs[(a, b)] = pairs.get((a, b), 0) + 1
    top = sorted(pairs.items(), key=lambda kv: -kv[1])[:3]
    text = "、".join(f"「{t.classes[a]}」猜成「{t.classes[b]}」{c} 次" for (a, b), c in top)
    return f"val 錯 {int(wrong.sum())} 個：{text}"


# ---------- 整個階梯 ----------

def run_ladder(cols, inputs, targets, tr, va, rep, device="cpu", ladder="auto", sweep=None, cv=None, keep=(),
               image=None):
    """image = {"steps", "batch", "eval_every"}：輸入裡有圖片欄位時，基準線和規則之後改走圖片的階梯（vision.py）。"""
    from .data import Target
    higher_name, higher = metric_name(targets)
    n_rows = len(next(iter(cols.values())).values)
    results = []
    nstep = [0]

    def step(name, why, **kw):
        e = rep.event("step", n=nstep[0], name=name, why=why, metric=higher_name, **kw)
        nstep[0] += 1
        results.append(e)
        return e

    def diag(title, detail, advice=""):
        rep.event("diagnosis", step=nstep[0] - 1, title=title, detail=detail, advice=advice)
        rep.say(f"⚠ {title}：{detail}", 2)
        if advice:
            rep.say(f"→ {advice}", 3)

    # 0. 基準線
    preds = [baseline_preds(t, tr)[0] for t in targets]
    descs = [baseline_preds(t, tr)[1] for t in targets]
    b_tr, b_va = combined(targets, preds, tr), combined(targets, preds, va)
    rep.say(f"\n[0] 基準線：{'；'.join(descs)}")
    rep.say("為什麼：不用學任何東西的分數。之後每個模型都要先贏過它，才算真的學到東西", 1)
    rep.say(f"train {fmt(b_tr, higher)}　val {fmt(b_va, higher)}　（指標：{higher_name}）", 1)
    step("基準線", "不用學的分數", train=b_tr, val=b_va, desc="；".join(descs))
    if len(va) < 500:
        unit = 1 / len(va)
        diag("驗證集小", f"val 只有 {len(va)} 列，每 1 列 = {unit:.1%}；差一兩個百分點不可靠",
             "看 5-fold 交叉驗證的平均和範圍" if cv else "")

    # 1. 單一欄位規則（也拿來抓資料洩漏）
    leaks = []
    rep.say("\n[1] 單一欄位規則：每次只看一個欄位，用 train 決定最好的規則")
    rep.say("為什麼：找出最有力的單一線索；只靠一欄就接近滿分，通常是資料洩漏（事後才知道的資訊）", 1)
    rows = []
    rule_results = []
    for name, c in cols.items():
        if name in [t.name for t in targets] or c.type == "id":
            continue
        if c.type == "text" and c.n_unique > 50:
            continue
        per_t = [rule_for(c, t, tr) for t in targets]
        if any(r is None for r in per_t):
            continue
        p = [r[0] for r in per_t]
        r_tr, r_va = combined(targets, p, tr), combined(targets, p, va)
        rule_results.append((r_va, r_tr, name, per_t[0][1]))
        why = []
        if higher and r_va is not None and r_va >= LEAK_ACC and (b_va is None or b_va < LEAK_ACC):
            why.append(f"只靠這一欄 val 就有 {pct(r_va)}")
        for t in targets:
            pl = purity_leak(c, t, tr)
            if pl:
                why.append(pl)
        if why:
            leaks.append((name, "；".join(why)))
    rule_results.sort(key=lambda r: -(r[0] if higher else -r[0]) if r[0] is not None else 0)
    for r_va, r_tr, name, text in rule_results[:6]:
        flag = " ⚠" if name in dict(leaks) else ""
        in_use = "" if ladder == "rules" or name in inputs else "（不在輸入裡）"
        rows.append([name + flag + in_use, fmt(r_tr, higher), fmt(r_va, higher), text[:70]])
    rep.say(table(["欄位", "train", "val", "規則"], rows) if rows else "（沒有可以單獨當規則的欄位：圖片、字串輸出不適用）", 1)
    if rule_results:
        best = next((r for r in rule_results if r[2] not in dict(leaks)), rule_results[0])
        step(f"單一欄位規則：{best[2]}", "最有力的單一線索", train=best[1], val=best[0], desc=best[3])
    for name, why in leaks:
        if name in keep:
            diag("可能是資料洩漏", f"{name}：{why}", f"你用 --keep 保留了「{name}」：分數會好看，但實際預測時可能拿不到這欄")
        else:
            diag("可能是資料洩漏", f"{name}：{why}",
                 f"確認「{name}」是不是事後才知道的資訊；" +
                 ("run 時預設會從輸入排除（真的要用：--keep " + name + "）" if ladder == "rules"
                  else "已從輸入排除（真的要用：--keep " + name + "）" if name in inputs
                  else "它不在輸入裡，不影響後面的模型"))
    rep.event("leaks", columns=[n for n, _ in leaks])
    outcome = {"steps": results, "chosen": None}
    if ladder == "rules":
        return outcome
    dropped = [n for n, _ in leaks if n in inputs and n not in keep]
    inputs = [c for c in inputs if c not in dropped]
    images = [c for c in inputs if cols[c].type == "image"]
    if images:
        from .vision import run_image_ladder
        if len(images) > 1:
            rep.say(f"\n這一版一次只用一個圖片欄位：用 {images[0]}，不用 {', '.join(images[1:])}")
        return run_image_ladder(cols, images[0], targets, tr, va, rep, device, image["steps"], image["batch"],
                                image["eval_every"], others=[c for c in inputs if c != images[0]], base_train=b_tr,
                                models=image.get("models"), lr_decay=image.get("lr_decay", False))

    # 編碼輸入
    def encode(train_idx, quiet=False):
        encs = [Encoder(cols[c], train_idx) for c in inputs]
        X = np.concatenate([e.transform() for e in encs], 1) if encs else np.zeros((n_rows, 0))
        names = [n for e in encs for n in e.names]
        return X, names, encs

    X, fnames, encs = encode(tr)
    rep.say(f"\n輸入：{len(inputs)} 個欄位 → {X.shape[1]} 個數字")
    for e in encs:
        rep.say(f"{e.name}（{e.type}）：{'；'.join(e.notes)}", 1)
    rep.event("features", columns=list(inputs), width=int(X.shape[1]), names=fnames,
              notes={e.name: e.notes for e in encs})
    outcome.update(encs=encs, inputs=list(inputs))
    if X.shape[1] == 0:
        rep.say("沒有可用的輸入欄位，停在規則這一步")
        return outcome

    # 2–4. 神經網路
    plan = ["線性模型", "MLP 16"] + (["MLP 512×2"] if ladder == "all" else [])
    whys = {"線性模型": "每個輸入數字一個權重，加總後判斷；權重印得出來，看得懂模型在想什麼",
            "MLP 16": "加一層 16 個單元的隱藏層：能學欄位之間的組合（例如「A 而且 B」）",
            "MLP 512×2": "兩層各 512 個單元，參數多很多：看看更大的模型會不會更好，還是開始背答案"}
    prev = None
    trained = []
    i = 0
    while i < len(plan):
        name = plan[i]
        hidden, lr, steps = MODELS[name]
        rep.say(f"\n[{nstep[0]}] {name}（{len(hidden) and ' × '.join(map(str, hidden)) or '沒有隱藏層'}，"
                f"Adam 學習率 {lr}，{steps} 步，整批訓練）")
        rep.say(f"為什麼：{whys[name]}", 1)
        model, preds, curve, secs, params = train_net(X, targets, tr, va, hidden, lr, steps, device)
        r_tr, r_va = combined(targets, preds, tr), combined(targets, preds, va)
        ac = all_correct(targets, preds, va)
        extra = f"　四個都對 {pct(ac)}" if ac is not None else ""
        rep.say(f"參數 {params:,}　train {fmt(r_tr, higher)}　val {fmt(r_va, higher)}{extra}　{secs:.2f} 秒（{device}）", 1)
        if len(targets) > 1:
            for t, p in zip(targets, preds):
                rep.say(f"{t.name}：train {fmt(score(t, p, tr), t.kind == 'classify')}　"
                        f"val {fmt(score(t, p, va), t.kind == 'classify')}", 2)
        cv_res = None
        if cv:
            vals = []
            for ftr, fva in kfold(n_rows):
                Xf, _, _ = encode(ftr, quiet=True)
                tf = [Target(t.col, ftr, balance=t.class_weight is not None, balanced=t.balanced) for t in targets]
                _, pf, _, _, _ = train_net(Xf, tf, ftr, fva, hidden, lr, steps, device)
                vals.append(combined(tf, pf, fva))
            cv_res = (float(np.mean(vals)), float(min(vals)), float(max(vals)))
            rep.say(f"5-fold：平均 {fmt(cv_res[0], higher)}，範圍 {fmt(cv_res[1], higher)}–{fmt(cv_res[2], higher)}", 1)
        if prev is not None and r_va is not None and prev[1] is not None:
            if higher:
                d = r_va - prev[1]
                rep.say(f"跟「{prev[0]}」比：val {'+' if d >= 0 else ''}{d * 100:.2f} 個百分點", 1)
            else:
                d = prev[1] - r_va
                rep.say(f"跟「{prev[0]}」比：val 誤差{'少' if d >= 0 else '多'} {abs(d):.4g}", 1)
        step(name, whys[name], params=params, train=r_tr, val=r_va, seconds=secs, all_correct=ac,
             cv_mean=cv_res and cv_res[0], cv_min=cv_res and cv_res[1], cv_max=cv_res and cv_res[2], curve=curve)
        if name == "線性模型" and len(targets) == 1 and targets[0].width == 1:
            w = model[-1].weight.detach().cpu().numpy()[0]
            top = sorted(zip(fnames, w), key=lambda kv: -abs(kv[1]))[:8]
            rep.say("權重（正 = 往「" + (targets[0].classes[1] if targets[0].kind == "classify" else "比較大") +
                    "」推；數字欄位是標準化後每 1 個標準差）：", 1)
            rep.say("　".join(f"{n} {v:+.2f}" for n, v in top), 2)
        for title, detail, advice in diagnose_curve(curve, b_tr, higher):
            diag(title, detail, advice)
        for t, p in zip(targets, preds):
            note = confusion_note(t, p, va)
            if note:
                rep.say(f"錯在哪裡：{note}", 1)
            if t.kind == "classify" and (t.balanced or len(t.classes) > 2):
                rep.say(f"val {class_note(t, p, va)}", 1)
        # 決定下一步
        if name == "MLP 16" and ladder == "auto" and prev is not None and higher:
            gain = (r_va or 0) - (prev[1] or 0)
            over = any(d[0] == "過擬合" for d in diagnose_curve(curve, b_tr, higher))
            if gain > 0.01 and not over:
                rep.say(f"→ 下一步：隱藏層比線性模型好 {gain * 100:.1f} 個百分點、沒有過擬合，試更大的 MLP", 1)
                plan.append("MLP 512×2")
            else:
                why = "比線性模型沒有明顯更好" if gain <= 0.01 else "已經過擬合"
                rep.say(f"→ 停在這裡：{why}，更大的模型只會更快背答案（要試：--ladder all）", 1)
        prev = (name, r_va)
        trained.append({"name": name, "model": model, "hidden": hidden, "val": r_va, "cv": cv_res and cv_res[0]})
        i += 1

    if sweep:
        run_sweep(X, targets, tr, va, rep, device, sweep, higher)
    outcome["chosen"] = choose(trained, higher, rep)
    return outcome


def choose(trained, higher, rep):
    """存哪一個：5-fold 平均（沒跑就看 val）最好的；差不到 0.5 個百分點時選比較簡單的（比較前面的）。"""
    scored = [m for m in trained if (m["cv"] if m["cv"] is not None else m["val"]) is not None]
    if not scored:
        return None
    key = lambda m: m["cv"] if m["cv"] is not None else m["val"]
    best = max(scored, key=key) if higher else min(scored, key=key)
    tol = SIMPLER_WITHIN if higher else 0.005 * abs(key(best))
    pick = next(m for m in scored if abs(key(m) - key(best)) <= tol)
    basis = "5-fold 平均" if pick["cv"] is not None else "val"
    why = f"{basis} 最好" if pick is best else f"跟最好的「{best['name']}」差不到 {SIMPLER_WITHIN:.1%}，選比較簡單的"
    rep.say(f"\n[選定] {pick['name']}：{why}（{basis} {fmt(key(pick), higher)}）")
    rep.event("chosen", name=pick["name"], basis=basis, score=key(pick), why=why)
    return {**pick, "why": why}


def run_sweep(X, targets, tr, va, rep, device, sweep, higher):
    import itertools
    keys = list(sweep)
    rep.say(f"\n[參數比較] {' × '.join(f'{k} = {sweep[k]}' for k in keys)}")
    rep.say("為什麼：同一個資料、同一個切分，只改一個設定，才看得出那個設定的影響", 1)
    rows = []
    for combo in itertools.product(*[sweep[k] for k in keys]):
        cfg = dict(zip(keys, combo))
        hidden = tuple(int(cfg.get("hidden", 16)) for _ in range(int(cfg.get("layers", 1))))
        lr, steps = float(cfg.get("lr", 0.01)), int(cfg.get("steps", 1000))
        _, preds, curve, secs, params = train_net(X, targets, tr, va, hidden, lr, steps, device)
        r_tr, r_va = combined(targets, preds, tr), combined(targets, preds, va)
        rows.append([", ".join(f"{k}={v}" for k, v in cfg.items()), f"{params:,}", fmt(r_tr, higher), fmt(r_va, higher),
                     f"{secs:.2f}"])
        rep.event("sweep", config=cfg, params=params, train=r_tr, val=r_va, seconds=secs)
    rep.say(table(["設定", "參數", "train", "val", "秒"], rows), 1)
