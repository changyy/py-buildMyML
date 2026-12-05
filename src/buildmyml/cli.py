"""buildmyml command line. Design: docs/DESIGN.md."""
import argparse
import datetime as _dt
import os
import platform
import shlex
import sys

from ._version import __version__

PLANNED = {}  # command: (help, version it arrives in) — every v1 command is implemented


def device_info():
    """What this machine can train on. Returns a list of report lines."""
    lines = [f"buildMyML {__version__}  python {platform.python_version()}  {platform.platform()}"]
    try:
        import torch
    except ImportError:
        return lines + ["torch: NOT installed"]
    lines.append(f"torch {torch.__version__}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        lines.append(f"cuda: {p.name}  {p.total_memory / 2**30:.0f} GiB")
    elif torch.backends.mps.is_available():
        lines.append("mps: available (Apple Silicon GPU, shares memory with the CPU)")
    else:
        lines.append("device: cpu only")
    try:
        import numpy
        lines.append(f"numpy {numpy.__version__}")
    except ImportError:
        lines.append("numpy: NOT installed")
    return lines


def cmd_doctor(a):
    print("\n".join(device_info()))


def fail(msg):
    print(f"buildmyml: {msg}", file=sys.stderr)
    sys.exit(2)


# ---------- 共用：讀資料、決定輸入與輸出 ----------

def target_specs(specs):
    """--target 'a, b' → ['a', 'b']；含 = 的是一個運算式，整段保留。"""
    out = []
    for s in specs or []:
        out += [s.strip()] if "=" in s else [x.strip() for x in s.split(",") if x.strip()]
    return out


def prepare(a, rep):
    from . import data
    from .report import table
    tspecs = target_specs(getattr(a, "target", None))
    derived_t = [s for s in tspecs if "=" in s]
    derived_f = list(getattr(a, "feature", None) or [])
    try:
        types = data.parse_types(a.type)
        cols, info = data.load(a.file, a.sep, types, derived_f + derived_t, val=a.val, limit=a.limit)
    except (data.DataError, OSError) as e:
        fail(str(e))
    tnames = [s.split("=", 1)[0].strip() if "=" in s else s for s in tspecs]
    for t in tnames:
        if t not in cols:
            fail(f"沒有輸出欄位 {t}（有：{', '.join(cols)}）")
    known = info["known"]
    rep.event("data", file=os.path.basename(a.file), rows=info["train_rows"], sha256=info["sha256"], limit=a.limit,
              known=known and known["name"],
              columns={c.name: {"type": c.type, "reason": c.reason, "missing": c.n_missing, "unique": c.n_unique,
                                "derived_from": c.derived_from} for c in cols.values()})
    n_orig = len(cols) - len(derived_f) - len(derived_t)
    lim = f"（--limit：只用前 {info['train_rows']:,} 列）" if a.limit else ""
    rep.say(f"[資料] {os.path.basename(a.file)}：{info['train_rows']:,} 列{lim} × {n_orig} 欄　sha256 {info['sha256'][:16]}…")
    if info["val"]:
        v = info["val"]
        rep.say(f"[驗證集] {v['file']}：{v['rows']:,} 列　sha256 {v['sha256'][:16]}…（--val：拿另一個檔案當考題，不再隨機切分）")
        rep.event("val_file", file=os.path.basename(v["file"]), rows=v["rows"], sha256=v["sha256"])
    if known:
        rep.say(f"已知教學資料「{known['name']}」：{known['what']}", 1)
        rep.say(f"來源 {known['source']}　使用條件 {known['terms']}", 1)
    rows = []
    for c in cols.values():
        ex = ", ".join(x if len(x) <= 14 else x[:13] + "…" for x in c.examples[:3])
        rows.append([c.name + ("（算出來的）" if c.derived_from else ""), c.type,
                     f"{c.n_missing:,}" if c.n_missing else "", f"{c.n_unique:,}", ex, c.reason])
    rep.say(table(["欄位", "型態", "缺值", "種類", "範例", "為什麼"], rows), 1)
    for c in cols.values():
        if c.derived_from:
            rep.say(f"{c.name} = {c.derived_from}", 1)
        if c.type == "image":
            from .vision import ImageEncoder
            try:
                size, mode = ImageEncoder.probe(next(v for v in c.values if v is not None))
                rep.say(f"{c.name}：第一張圖 {size[0]}×{size[1]} {'灰階' if mode == 'L' else '彩色'}"
                        f"（{next(v for v in c.values if v is not None)}）", 1)
            except (OSError, StopIteration) as e:
                rep.say(f"⚠ {c.name}：打不開第一張圖（{e}）；相對路徑以 CSV 所在的資料夾為準", 1)
    return cols, info, tnames


def split_rows(a, info):
    from .data import split
    import numpy as np
    if info["val"]:
        return np.arange(info["train_rows"]), np.arange(info["train_rows"], info["rows"])
    return split(info["rows"], a.seed)


def choose_inputs(a, cols, tnames, rep):
    from .data import split_list
    drop = set(split_list(a.drop))
    for c in drop:
        if c not in cols:
            fail(f"--drop 指定了不存在的欄位 {c}")
    derived = [c.name for c in cols.values() if c.derived_from and c.name not in tnames]
    if a.features:
        inputs = split_list(a.features)
        for c in inputs:
            if c not in cols:
                fail(f"--features 指定了不存在的欄位 {c}")
        inputs += [d for d in derived if d not in inputs]
        why = "你用 --features 指定" + ("，加上算出來的欄位" if derived else "")
    else:
        inputs = [c for c in cols if c not in tnames]
        why = "除了輸出以外的全部欄位"
    skipped, out = [], []
    for c in inputs:
        col = cols[c]
        if c in drop:
            skipped.append(f"{c}（--drop）")
        elif col.type == "text":
            skipped.append(f"{c}（文字：可以用 extract / contains / len 取出特徵）")
        elif col.type == "id":
            skipped.append(f"{c}（編號沒有意義）")
        else:
            out.append(c)
    rep.say(f"\n[輸入] {why}：{', '.join(out) or '（沒有）'}")
    if skipped:
        rep.say(f"不用：{'；'.join(skipped)}", 1)
    return out


# ---------- inspect ----------

def cmd_inspect(a):
    from .data import Target, split
    from .ladder import run_ladder
    from .report import Reporter
    rep = Reporter()
    cols, info, tnames = prepare(a, rep)
    if not tnames:
        rep.say("\n加上 --target 欄位，會順便用每一欄單獨猜答案，檢查資料洩漏")
        return
    tr, va = split_rows(a, info)
    targets = [Target(cols[t], tr) for t in tnames]
    for t in targets:
        rep.say(f"\n[輸出] {t.name}：{t.describe()}")
    run_ladder(cols, [], targets, tr, va, rep, ladder="rules")


# ---------- run ----------

def parse_sweep(spec):
    out = {}
    for part in (spec or "").split():
        if "=" not in part:
            fail(f"--sweep 要寫成 key=v1,v2：{part}")
        k, v = part.split("=", 1)
        if k not in ("lr", "hidden", "layers", "steps"):
            fail(f"--sweep 可以調的是 lr / hidden / layers / steps：{k}")
        out[k] = [x for x in v.split(",") if x]
    return out


def pick_device(a, n_rows, width, rep, image=False):
    import torch
    if a.device != "auto":
        if a.device == "mps" and not torch.backends.mps.is_available():
            fail("這台機器沒有 MPS")
        if a.device == "cuda" and not torch.cuda.is_available():
            fail("這台機器沒有 CUDA")
        rep.say(f"device {a.device}（你指定的）", 1)
        return a.device
    if image:
        dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        rep.say(f"device {dev}：圖片模型（特別是 CNN）每一步的計算量大，GPU 划算" +
                ("；這台沒有 GPU，CNN 會很慢（可以先用 --limit、--steps 試小一點）" if dev == "cpu" else ""), 1)
        return dev
    if n_rows * max(width, 1) < 5_000_000:
        rep.say(f"device cpu：資料小（{n_rows:,} 列 × {width} 個欄位），每一步的計算量太小，"
                "搬到 GPU 的固定成本會比計算本身大（要比較：buildmyml bench）", 1)
        return "cpu"
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    rep.say(f"device {dev}：資料夠大，GPU 開始划算", 1)
    return dev


def cmd_run(a):
    from .data import DataError, Target, split_list
    from .ladder import run_ladder
    from .guess import compare_predictions
    from .report import Reporter, markdown_report, now
    if not a.target:
        fail("要用 --target 指定輸出欄位")
    from . import cap_mps_memory
    cap_mps_memory()  # MPS 用到建議上限就報錯，不拖垮整台機器
    stem = os.path.splitext(os.path.basename(a.file))[0]
    name = a.name or f"{stem}-{_dt.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    run_dir = os.path.join(a.runs, name)
    had_predictions = os.path.exists(os.path.join(run_dir, "predictions.md"))
    rep = Reporter(run_dir)
    rep.event("start", run=name, time=now(), version=__version__,
              command="buildmyml " + " ".join(shlex.quote(x) for x in (a.argv or [])), device=a.device)
    cols, info, tnames = prepare(a, rep)
    tr, va = split_rows(a, info)
    if info["val"]:
        rep.say(f"\n[切分] train = {os.path.basename(a.file)} 的 {len(tr):,} 列 / val = --val 檔案的 {len(va):,} 列")
    else:
        rep.say(f"\n[切分] 固定 seed {a.seed} 打亂，train {len(tr):,} 列 / val {len(va):,} 列")
    rep.say("為什麼：val 的答案模型練的時候完全不看，最後拿來打分數；只看 train 分數會被「背答案」騙", 1)
    rep.event("split", train=len(tr), val=len(va), seed=None if info["val"] else a.seed)
    try:
        targets = [Target(cols[t], tr, balance=a.balance, val_idx=va) for t in tnames]
    except DataError as e:
        fail(str(e))
    for t in targets:
        rep.say(f"[輸出] {t.name}：{t.describe()}")
    rep.event("targets", names=tnames, kinds=[t.kind for t in targets])
    inputs = choose_inputs(a, cols, tnames, rep)
    image = any(cols[c].type == "image" for c in inputs)
    device = pick_device(a, info["rows"], len(inputs), rep, image=image)
    rep.event("device", device=device)
    cv = info["rows"] < 5000 if a.cv == "auto" else a.cv == "on"
    if image and cv:
        cv = False
        rep.say("圖片模型不跑 5-fold（每個模型要練 5 次太久）：只看 val；val 小時差幾個百分點不可靠", 1)
    elif cv:
        rep.say("資料少於 5,000 列：每個模型另外跑 5-fold 交叉驗證（val 換 5 種切法，報平均和範圍）", 1)
    models = split_list([a.models]) if a.models else None
    if models and set(models) - {"linear", "mlp", "cnn"}:
        fail(f"--models 只能是 linear、mlp、cnn：{a.models}")
    steps = a.steps or max(2000, min(8000, round(10 * len(tr) / a.batch)))
    if image and not a.steps:
        rep.say(f"步數：{steps:,}（約 10 個 epoch，限制在 2,000–8,000 步；要改：--steps）", 1)
    try:
        out = run_ladder(cols, inputs, targets, tr, va, rep, device=device, ladder=a.ladder,
                         sweep=parse_sweep(a.sweep), cv=cv, keep=set(split_list(a.keep)),
                         image={"steps": steps, "batch": a.batch, "eval_every": a.eval_every, "models": models,
                                "lr_decay": a.lr_decay})
    except DataError as e:
        rep.close()
        fail(str(e))
    if out["chosen"]:
        save_model(a, run_dir, out, cols, tnames, targets, info, len(tr), rep)
    if had_predictions:
        compare_predictions(run_dir, rep)
    rep.close()
    markdown_report(run_dir)
    saved = "、model/" if out["chosen"] else ""
    rep.say(f"\n結果：{run_dir}/（events.jsonl、report.md{saved}）")


def save_model(a, run_dir, out, cols, tnames, targets, info, n_train, rep):
    from . import expr
    from .model import save
    feats = {}
    for spec in a.feature or []:
        name, _, src, names = expr.parse(spec)
        feats[name] = (src, names)
    needs, todo = set(), list(out["inputs"])
    while todo:  # 運算式可以用到別的運算式欄位：一路追到原始欄位
        c = todo.pop()
        if c in feats:
            todo += [n for n in feats[c][1] if n not in needs]
        needs.add(c)
    ch = out["chosen"]
    arch = out.get("arch") or {"kind": "table"}
    order = [c for c in out["inputs"] if c not in feats] + sorted(n for n in needs if n not in feats)
    needs_list = list(dict.fromkeys(order))   # 原始欄位，照輸入的順序（範例和 API 說明都用這個順序）
    extra = {"features": {k: v[0] for k, v in feats.items()},
             "types": {c.name: c.type for c in cols.values() if c.name not in tnames},
             "source_columns": [c.name for c in cols.values() if not c.derived_from],
             "needs": needs_list, "sep": a.sep,
             "val": ch["val"], "cv": ch["cv"], "train_rows": n_train, "why": ch["why"]}
    d = save(run_dir, ch["model"], ch["name"], ch["hidden"], out["encs"], targets, out["inputs"], info, extra, arch)
    rep.event("model_saved", path=d, name=ch["name"])
    rep.say(f"[模型] 存在 {d}/：{ch['name']}，用 train 的 {n_train:,} 列練的（val 分數就是它的成績）", 1)
    rep.say("model.pt 是權重；recipe.json 記下怎麼把一列原始資料變成模型的數字（型態、運算式、train 的平均和類別）", 2)
    ex = ", ".join(f"{c}=…" for c in needs_list[:3])
    if arch["kind"] == "image":
        ex = f"{needs_list[0]}=圖檔.png"
    rep.say(f"用法：buildmyml predict {run_dir} 新資料.csv　或　buildmyml predict {run_dir} --row '{ex}'", 2)


# ---------- report / guess / predict / bench ----------

def cmd_report(a):
    from .report import markdown_report
    if not os.path.exists(os.path.join(a.run, "events.jsonl")):
        fail(f"{a.run} 裡沒有 events.jsonl")
    print(markdown_report(a.run))


def cmd_make(a):
    from .makedata import make_captcha
    try:
        w, h = (int(x) for x in a.size.lower().split("x"))
    except ValueError:
        fail(f"--size 要寫成 寬x高，例如 160x60：{a.size}")
    if os.path.exists(os.path.join(a.out, "labels.csv")):
        fail(f"{a.out}/labels.csv 已經存在：換一個資料夾，或先刪掉")
    make_captcha(a.out, a.count, a.seed, a.length, a.charset, w, h, a.workers)
    print(f"\n下一步：buildmyml inspect {a.out}/labels.csv --target text")


def cmd_tiles(a):
    from .tiles import tiles
    box = [c.strip() for c in a.box.split(",")] if a.box else None
    point = [c.strip() for c in a.point.split(",")] if a.point else None
    if bool(box) == bool(point) or (box and len(box) != 4) or (point and len(point) != 2):
        fail("給 --box x0,y0,x1,y1（4 個欄名）或 --point x,y（2 個欄名），二選一")
    if not (a.size or a.count_size or a.crop):
        fail("至少要一種輸出：--size（有沒有物件）、--count-size（每塊幾個）、--crop（物件本身）")
    if a.crop and not box:
        fail("--crop 要用框（--box）：點標註不知道物件多大")
    for kind in ("detect", "count", "crops"):
        if os.path.exists(os.path.join(a.out, f"{kind}.csv")):
            fail(f"{a.out}/{kind}.csv 已經存在：換一個資料夾，或先刪掉")
    tiles(a.annotations, a.images, a.out, a.image_col, box, point, a.class_col, a.size, a.per_object, a.negatives,
          a.count_size, a.empty_cells, a.crop, a.seed)
    for kind, target in (("detect", "has_object"), ("count", "count"), ("crops", "class")):
        if os.path.exists(os.path.join(a.out, f"{kind}.csv")):
            print(f"下一步：buildmyml run {a.out}/{kind}.csv --target {target} --drop source")
            break


def cmd_count(a):
    import torch
    from .model import load
    from .scan import count, load_truth
    from .table import IMAGE_EXT
    try:
        m = load(a.run)
    except (FileNotFoundError, ValueError) as e:
        fail(str(e))
    images = []
    for p in a.images:
        if os.path.isdir(p):
            images += sorted(os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(IMAGE_EXT))
        elif os.path.exists(p):
            images.append(p)
        else:
            fail(f"找不到 {p}")
    if a.limit:
        images = images[:a.limit]
    if not images:
        subs = sorted(f for p in a.images if os.path.isdir(p) for f in os.listdir(p) if os.path.isdir(os.path.join(p, f)))
        fail("沒有圖片" + (f"：資料夾不會往下找子資料夾（{', '.join(subs[:5])}），請直接給圖片所在的資料夾" if subs else ""))
    truth = None
    if a.truth:
        box = [c.strip() for c in a.box.split(",")] if a.box else None
        point = [c.strip() for c in a.point.split(",")] if a.point else None
        if bool(box) == bool(point):
            fail("--truth 要配 --box x0,y0,x1,y1 或 --point x,y")
        truth = load_truth(a.truth, a.image_col, box, point)
        unknown = [p for p in images if os.path.basename(p) not in truth]
        if unknown and not a.unlisted_empty:
            fail(f"{len(unknown)} 張圖不在 --truth 裡（例如 {os.path.basename(unknown[0])}）：要當成沒有物件就加 --unlisted-empty")
        for p in unknown:
            truth[os.path.basename(p)] = []
    dev = a.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[模型] {a.run}：{m.arch['model']}，輸入 {m.encoders[0].size[0]}×{m.encoders[0].size[1]}，輸出「{m.targets[0].name}」；device {dev}")
    try:
        if a.hard_negatives and not (a.out and truth is not None):
            fail("--hard-negatives 要配 --out 和 --truth（要知道哪些是誤判）")
        count(m, images, a.out, a.stride, a.threshold, truth, dev, a.figures, hard=a.hard_negatives)
    except ValueError as e:
        fail(str(e))


def cmd_colab(a):
    from . import colab
    if a.action == "usage":
        ok, text = colab.usage()
        print(text)
        sys.exit(0 if ok else 1)
    args = list(a.run_args or [])
    if args[:1] == ["run"]:
        args = args[1:]
    if a.args or not args:   # 沒有 -- 就不開機：避免把 colab 的選項（例如 --dry-run）誤當成 run 的參數
        fail("run 的參數要放在 -- 後面，例如：buildmyml colab run --gpu L4 -- data.csv --target y")
    rc = colab.run(args, gpu=a.gpu, make=a.make or [], uploads=a.upload or [], wheel=a.wheel,
                   retry_for=a.retry_for, retry_every=a.retry_every, dry_run=a.dry_run)
    if rc:
        sys.exit(rc)


def cmd_guess(a):
    from .guess import write_template
    path = write_template(os.path.join(a.runs, a.name))
    print(f"在 {path} 寫下預測，再用同一個名字跑：buildmyml run <檔案> --target … --name {a.name}")


def cmd_predict(a):
    import json
    from .model import Model, parse_row
    from .report import pct, table
    from .table import read_table
    try:
        m = Model(a.run)
    except (FileNotFoundError, ValueError) as e:
        fail(str(e))
    if bool(a.file) == bool(a.row):
        fail("給一個 CSV / TSV 檔，或用 --row '欄位=值, 欄位=值'（可重複），兩者選一")
    if a.row:
        try:
            rows = [parse_row(r) for r in a.row]
        except ValueError as e:
            fail(str(e))
        header = list(dict.fromkeys(k for r in rows for k in r))
    else:
        try:
            cols = read_table(a.file, a.sep or m.recipe.get("sep"))
        except OSError as e:
            fail(str(e))
        header = list(cols)
        n = len(next(iter(cols.values())).values) if cols else 0
        rows = [{c: cols[c].values[i] for c in cols} for i in range(n)]
    try:
        base = os.path.dirname(os.path.abspath(a.file)) if a.file else os.getcwd()
        results, notes, pcols = m.predict(rows, explain=a.explain, base_dir=base)
    except Exception as e:  # noqa: BLE001 - 運算式或欄位問題：講清楚是哪裡
        fail(f"預測失敗：{e}")
    if a.json:
        print(json.dumps({"model": m.recipe["model"], "notes": notes, "results": results}, ensure_ascii=False, indent=1))
        return
    r = m.recipe
    print(f"[模型] {a.run}：{r['model']}（val {pct(r['val']) if r['targets'][0]['kind'] in ('classify', 'chars') else r['val']}，"
          f"buildMyML {r['buildmyml']}）")
    for note in notes:
        print(f"  ⚠ {note}")
    outs = [k for k in results[0] if not k.startswith("_") and not k.endswith("_chars")] if results else []
    shown = [c for c in r["needs"] if c in header][:6]
    def label(k):
        if k.endswith("_prob"):
            t = next(t for t in m.targets if t.name == k[:-5])
            if t.kind == "chars":
                return "機率（整串）"
            return f"機率（{t.classes[1]}）" if t.kind == "classify" and t.width == 1 else "機率"
        return f"→ {k}"
    answers = [t.name for t in m.targets if t.name in header]   # 檔案裡也有答案：放在預測旁邊對照
    print(table(shown + [f"答案 {k}" for k in answers] + [label(k) for k in outs],
                [[row.get(c, "") or "" for c in shown + answers] + [res[k] for k in outs]
                 for row, res in list(zip(rows, results))[:a.show]]))
    if len(rows) > a.show:
        print(f"（只印前 {a.show} 列，共 {len(rows):,} 列）")
    if a.explain:
        for i, res in enumerate(results[:a.show]):
            why = res.get("_explain")
            if why is None:
                print("\n--explain 只支援單一輸出的線性模型（權重能直接讀）"); break
            parts = "　".join(f"{n} {c:+.2f}" for n, c in why["parts"][:8])
            print(f"\n第 {i + 1} 列：起點 {why['bias']:+.2f}　{parts}")
            print("  （正 = 往「" + str(m.targets[0].classes[1] if m.targets[0].kind == "classify" else "比較大") +
                  "」推；加總後經過 sigmoid 就是機率）" if m.targets[0].kind == "classify" else "")
    same = False
    if a.file:
        from .table import sha256_file
        same = sha256_file(a.file) == r["trained_on"]["sha256"]
    for name, (metric, val, cnt) in m.score(pcols, results).items():
        shown_v = pct(val) if "正確率" in metric else f"{val:.4g}"
        print(f"\n這份資料也有答案「{name}」：{metric} {shown_v}（{cnt:,} 列）")
        if same:
            print(f"  ⚠ 這就是訓練用的那個檔案：其中 {r['train_rows']:,} 列模型練過（等於看過答案），這個分數會偏高；"
                  "模型真正的成績是 run 報告裡的 val")
    if a.file:
        dest = a.out or os.path.splitext(os.path.basename(a.file))[0] + "_predicted.csv"
        import csv
        with open(dest, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(header + [f"predicted_{k}" for k in outs])
            for row, res in zip(rows, results):
                w.writerow([row.get(c) or "" for c in header] + [res[k] for k in outs])
        print(f"\n全部結果：{dest}")


def _registry(runs):
    from .serve import Registry
    try:
        return Registry(runs)
    except (FileNotFoundError, ValueError) as e:
        fail(str(e))


def cmd_serve(a):
    from .serve import serve_http
    serve_http(_registry(a.runs), a.host, a.port)


def cmd_mcp(a):
    from .serve import serve_mcp
    serve_mcp(_registry(a.runs))


def cmd_skill(a):
    import shutil
    from pathlib import Path
    src = Path(__file__).parent / "skill" / "build-my-ml" / "SKILL.md"
    root = Path.home() if a.user else Path(a.dir).resolve()
    dst = root / ".claude" / "skills" / "build-my-ml" / "SKILL.md"
    if dst.exists() and not a.force:
        fail(f"{dst} 已經存在（覆寫：--force）")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    print(f"installed {dst}")


def cmd_rl(a):
    from . import rl
    from .report import Reporter, now
    try:
        g = rl.get_game(a.game) if a.action != "play" else None
    except ValueError as e:
        fail(str(e))
    if a.action == "play":
        if not os.path.exists(os.path.join(a.game, "model", "qtable.json")):
            fail(f"{a.game} 裡沒有 model/qtable.json：先跑 buildmyml rl learn")
        g, Q = rl.load_table(a.game)
        rl.play_human(g, Q, human_first=not a.second)
        return
    try:
        eps_list = [float(x) for x in a.eps.split(",")]
    except ValueError:
        fail(f"--eps 要是數字，或用逗號分隔的幾個數字：{a.eps}")
    if any(not 0 <= e <= 1 for e in eps_list):
        fail("--eps 要在 0 到 1 之間")
    name = a.name or f"{g.name}-{a.action}-{_dt.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    run_dir = os.path.join(a.runs, name)
    rep = Reporter(run_dir)
    rep.event("start", mode="rl", game=g.name, run=name, time=now(), version=__version__,
              command="buildmyml " + " ".join(shlex.quote(x) for x in (a.argv or [])))
    if a.action == "solve":
        rl.solve(g, rep, n_eval=a.eval, seed=a.seed)
    else:
        rep.say(f"[{g.title}] 先用動態規劃算出標準答案（對答案、當完美玩家用）")
        S = rl.Solved(g)
        rep.say(f"{len(S.live):,} 個還沒結束的盤面、{S.pairs:,} 個「盤面 + 一步」，{S.t_dp:.2f} 秒", 1)
        rows = []
        for e in eps_list:
            Q, summary, _ = rl.learn(g, rep, S, a.games, e, a.alpha, a.opponent, a.seed, every=a.every, n_eval=a.eval)
            sub = run_dir if len(eps_list) == 1 else os.path.join(run_dir, f"eps{e:g}")
            rl.save_table(g, Q, sub, summary)
            rows.append(summary)
        if len(rows) > 1:
            rep.say("\n[比較] 同樣的盤數，只改 ε")
            rep.say(rl.compare_table(g, rows), 1)
        play = run_dir if len(rows) == 1 else os.path.join(run_dir, f"eps{rows[-1]['eps']:g}")
        rep.say(f"\n表格存在 {play}/model/qtable.json" + ("（每個 ε 各一個資料夾）" if len(rows) > 1 else ""))
        rep.say(f"跟它下一盤：buildmyml rl play {play}")
    rep.close()
    with open(os.path.join(run_dir, "report.md"), "w", encoding="utf-8") as f:
        from .report import markdown_report
        f.write(markdown_report(run_dir))
    rep.say(f"結果：{run_dir}/（events.jsonl、report.md）")


def cmd_bench(a):
    from .bench import bench
    bench(a.rows, a.width, a.steps)


def build_parser():
    p = argparse.ArgumentParser(prog="buildmyml", description=(
        "Transparent, step-by-step machine learning on your own table: every step reports what it did and why."))
    p.add_argument("--version", action="version", version=f"buildMyML {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="check python / torch / device").set_defaults(func=cmd_doctor)

    def data_args(sp):
        sp.add_argument("file", help="CSV / TSV")
        sp.add_argument("--sep", default=None, help="分隔字元（預設依副檔名：.tsv 是 tab，其他是逗號）")
        sp.add_argument("--type", action="append", help="覆寫型態：欄位:number|category|boolean|text|date|id")
        sp.add_argument("--feature", action="append", help="算出來的輸入欄位：'名稱 = 運算式'（可重複）")
        sp.add_argument("--target", action="append", help="輸出欄位：一個、逗號分隔多個，或 '名稱 = 運算式'")
        sp.add_argument("--seed", type=int, default=42, help="切分 train / val 的 seed")
        sp.add_argument("--val", default=None, help="另一個 CSV / TSV 當驗證集（欄位要一樣），不再隨機切分")
        sp.add_argument("--limit", type=int, default=None, help="只用檔案的前 N 列（例如 1 千 / 1 萬 / 10 萬張圖比較）")

    sp = sub.add_parser("inspect", help="look at a CSV/TSV: types with reasons, missing values; with --target, leakage checks")
    data_args(sp)
    sp.set_defaults(func=cmd_inspect)

    sp = sub.add_parser("run", help="baseline → rules → linear → MLP on your columns, reporting every step")
    data_args(sp)
    sp.add_argument("--features", action="append", help="只用這些欄位當輸入（逗號分隔）；預設全部")
    sp.add_argument("--drop", action="append", help="不要當輸入的欄位（逗號分隔）")
    sp.add_argument("--keep", action="append", help="即使懷疑資料洩漏也保留的欄位")
    sp.add_argument("--ladder", choices=["auto", "all"], default="auto", help="auto：值得才試大模型；all：全部試")
    sp.add_argument("--sweep", default=None, help="參數比較，例如 'lr=0.01,0.001 hidden=16,64'")
    sp.add_argument("--cv", choices=["auto", "on", "off"], default="auto", help="5-fold 交叉驗證（auto：少於 5,000 列才跑）")
    sp.add_argument("--balance", action="store_true", help="分類：少數類加權（類別不平衡時，讓模型不要只猜多數類）")
    sp.add_argument("--device", default="auto", help="auto | cpu | mps | cuda")
    sp.add_argument("--steps", type=int, default=None, help="圖片模型：訓練幾步（預設約 10 個 epoch，2,000–8,000 步）")
    sp.add_argument("--batch", type=int, default=128, help="圖片模型：每步幾張")
    sp.add_argument("--lr-decay", action="store_true", help="圖片模型：學習率沿餘弦曲線降到 0（分數不穩時）")
    sp.add_argument("--models", help="圖片模型：只跑這幾個，例如 linear,cnn（預設 linear,mlp,cnn 全跑）")
    sp.add_argument("--eval-every", type=int, default=500, help="圖片模型：每幾步量一次 train / val（學習曲線）")
    sp.add_argument("--name", default=None, help="結果資料夾名稱（預設 檔名-時間）")
    sp.add_argument("--runs", default="runs", help="結果放在哪個資料夾")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("make", help="make a dataset of your own: captcha images + labels.csv (reproducible from a seed)")
    sp.add_argument("kind", choices=["captcha"])
    sp.add_argument("out", help="輸出資料夾（labels.csv + images/）")
    sp.add_argument("--count", type=int, default=10_000)
    sp.add_argument("--seed", type=int, default=1)
    sp.add_argument("--length", type=int, default=4, help="每張幾個字元")
    sp.add_argument("--charset", default="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    sp.add_argument("--size", default="160x60", help="寬x高")
    sp.add_argument("--workers", type=int, default=None)
    sp.set_defaults(func=cmd_make)

    sp = sub.add_parser("tiles", help="big images + object annotations (boxes or points) → small tiles + labels CSV for `run`")
    sp.add_argument("annotations", help="CSV/TSV: one row per object (image, box or point, class); empty coordinates = an image with no objects")
    sp.add_argument("--images", default=".", help="folder the image column is relative to (default: .)")
    sp.add_argument("--out", required=True, help="output folder: detect.csv / count.csv / crops.csv + PNG tiles")
    sp.add_argument("--image-col", default="image")
    sp.add_argument("--box", help="4 column names: x0,y0,x1,y1 (any corner order)")
    sp.add_argument("--point", help="2 column names: x,y")
    sp.add_argument("--class-col", help="column with the object's class (for --crop)")
    sp.add_argument("--size", type=int, help="has-object tiles of SIZE×SIZE (e.g. 128)")
    sp.add_argument("--per-object", type=int, default=4, help="tiles per object, at random offsets (default 4)")
    sp.add_argument("--negatives", type=int, default=4, help="tiles per image touching no object (default 4)")
    sp.add_argument("--count-size", type=int, help="grid cells of SIZE×SIZE with how many objects (e.g. 256)")
    sp.add_argument("--empty-cells", type=int, default=4, help="empty grid cells kept per image (default 4; cells with objects are all kept)")
    sp.add_argument("--crop", type=int, help="one SIZE×SIZE crop centred on each object, labelled with --class-col")
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(func=cmd_tiles)

    sp = sub.add_parser("count", help="scan whole big images with a tile model (has-object or how-many) and count")
    sp.add_argument("run", help="runs/<name> trained on tiles (buildmyml tiles → run)")
    sp.add_argument("images", nargs="+", help="image files or folders")
    sp.add_argument("--out", help="folder for counts.csv, false_positives.csv and figures")
    sp.add_argument("--stride", type=int, help="window step in pixels (default: half a tile for has-object, a whole tile for how-many)")
    sp.add_argument("--threshold", type=float, default=0.5, help="has-object probability counted as yes (default 0.5)")
    sp.add_argument("--truth", help="annotations CSV/TSV to compare with (matched by file name)")
    sp.add_argument("--image-col", default="image")
    sp.add_argument("--box", help="4 column names in --truth: x0,y0,x1,y1")
    sp.add_argument("--point", help="2 column names in --truth: x,y")
    sp.add_argument("--unlisted-empty", action="store_true", help="images missing from --truth have no objects")
    sp.add_argument("--hard-negatives", action="store_true",
                    help="save the false-positive windows as tiles + OUT/hard_negatives.csv (add to train, run again)")
    sp.add_argument("--figures", type=int, default=10, help="figures for the first N images (default 10)")
    sp.add_argument("--limit", type=int, help="only the first N images")
    sp.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    sp.set_defaults(func=cmd_count)

    sp = sub.add_parser("colab", help="the same `run` on a Colab GPU (L4 / A100) from the terminal, via the Colab CLI")
    sp.add_argument("action", choices=["run", "usage"])
    sp.add_argument("--gpu", default="L4", help="T4 | L4 | A100 | H100；逗號分隔依序試，例如 L4,A100")
    sp.add_argument("--retry-for", default="0", help="拿不到 GPU 時持續重試多久（30m、2h；預設不重試）；等待不計費")
    sp.add_argument("--retry-every", default="5m", help="每一輪之間等多久")
    sp.add_argument("--make", action="append", help="先在 VM 上產生資料：'captcha train --count 100000 --seed 1'（可重複）")
    sp.add_argument("--upload", action="append", help="把本機的檔案或資料夾（相對路徑）傳到 VM 的同一個位置（可重複）")
    sp.add_argument("--wheel", default=None, help="auto：用這台的原始碼打包安裝（還沒上 PyPI 的版本）；或 wheel 檔路徑")
    sp.add_argument("--dry-run", action="store_true", help="只產生 job.py，不開機、不花運算單元")
    sp.add_argument("args", nargs="*", help="-- 之後是 run 的參數（檔案、--target …）；一定要有 --")
    sp.set_defaults(func=cmd_colab)

    sp = sub.add_parser("guess", help="write down your guesses before a run; the run compares them with the results")
    sp.add_argument("name", help="之後 run --name 用的名字")
    sp.add_argument("--runs", default="runs")
    sp.set_defaults(func=cmd_guess)

    sp = sub.add_parser("predict", help="use a trained model (runs/<name>) on new rows: a CSV/TSV or --row")
    sp.add_argument("run", help="runs/<名稱>（run 存下的 model/）")
    sp.add_argument("file", nargs="?", help="新資料 CSV / TSV（欄位名稱跟訓練時一樣；答案欄可有可無）")
    sp.add_argument("--row", action="append", help="直接打一列：'sex=female, age=8, pclass=3'（可重複）")
    sp.add_argument("--sep", default=None)
    sp.add_argument("-o", "--out", default=None, help="結果 CSV（預設 <檔名>_predicted.csv）")
    sp.add_argument("--explain", action="store_true", help="線性模型：每個欄位把這一列往哪邊推了多少")
    sp.add_argument("--show", type=int, default=10, help="印出前幾列")
    sp.add_argument("--json", action="store_true", help="輸出 JSON（給程式用）")
    sp.set_defaults(func=cmd_predict)

    sp = sub.add_parser("serve", help="HTTP JSON API for trained models: POST /models/<name>/predict")
    sp.add_argument("runs", nargs="+", help="一或多個 runs/<名稱>")
    sp.add_argument("--host", default="127.0.0.1", help="預設只給本機用（沒有驗證）")
    sp.add_argument("--port", type=int, default=8000)
    sp.set_defaults(func=cmd_serve)

    sp = sub.add_parser("mcp", help="MCP server (stdio) for AI assistants: list_models / describe_model / predict")
    sp.add_argument("runs", nargs="+", help="一或多個 runs/<名稱>")
    sp.set_defaults(func=cmd_mcp)

    sp = sub.add_parser("skill", help="install the build-my-ml Claude Code skill")
    sp.add_argument("action", choices=["install"])
    sp.add_argument("--dir", default=".", help="專案資料夾（預設 .）→ <dir>/.claude/skills/")
    sp.add_argument("--user", action="store_true", help="裝到 ~/.claude/skills/")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_skill)

    sp = sub.add_parser("report", help="markdown report of a run, real numbers only")
    sp.add_argument("run", help="runs/<名稱>")
    sp.set_defaults(func=cmd_report)

    sp = sub.add_parser("rl", help="reinforcement learning on a small game: dynamic programming (solve) vs Q-learning (learn), play against it")
    sp.add_argument("action", choices=["solve", "learn", "play"])
    sp.add_argument("game", help="遊戲（tictactoe）；play 時是 runs/<name>")
    sp.add_argument("--games", type=int, default=100000, help="learn：自己下幾盤（預設 100,000）")
    sp.add_argument("--eps", default="0.1", help="learn：每一步亂下的機率 ε（0–1）；逗號分隔可以一次比好幾個，例如 0,0.1,0.3,0.5,1")
    sp.add_argument("--alpha", type=float, default=0.5, help="learn：學習率，每次往目標移多少（預設 0.5）")
    sp.add_argument("--opponent", default="self", choices=["self", "random"], help="learn：跟自己下，或跟隨機玩家下")
    sp.add_argument("--every", type=int, default=1000, help="learn：每幾盤對完美玩家量一次")
    sp.add_argument("--eval", type=int, default=1000, help="評估時先後手各幾盤")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--second", action="store_true", help="play：你當後手")
    sp.add_argument("--name")
    sp.add_argument("--runs", default="runs")
    sp.set_defaults(func=cmd_rl)

    sp = sub.add_parser("bench", help="the same model on cpu / mps / cuda: rows per second")
    sp.add_argument("--rows", type=int, default=100_000)
    sp.add_argument("--width", type=int, default=64)
    sp.add_argument("--steps", type=int, default=50)
    sp.set_defaults(func=cmd_bench)
    return p


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    run_args = None
    if argv[:1] == ["colab"] and "--" in argv:   # colab run 的選項在 -- 前面，run 自己的參數在後面
        k = argv.index("--")
        argv, run_args = argv[:k], argv[k + 1:]
    a = build_parser().parse_args(argv)
    a.argv = argv
    a.run_args = run_args
    a.func(a)


if __name__ == "__main__":
    main()
