"""每一步的回報：印給人看，同時寫進 events.jsonl（報告和比較都從這裡來）。"""
import datetime as _dt
import json
import os
import sys
import time


class Reporter:
    def __init__(self, run_dir=None, stream=None):
        self.run_dir = run_dir
        self.stream = stream or sys.stdout
        self.t0 = time.time()
        self.events = []
        self._f = None
        if run_dir:
            os.makedirs(run_dir, exist_ok=True)
            self._f = open(os.path.join(run_dir, "events.jsonl"), "w", encoding="utf-8")

    def say(self, text="", indent=0):
        pad = "  " * indent
        for line in str(text).splitlines() or [""]:
            print(pad + line, file=self.stream)
        self.stream.flush()

    def event(self, kind, **data):
        e = {"t": round(time.time() - self.t0, 3), "kind": kind, **data}
        self.events.append(e)
        if self._f:
            self._f.write(json.dumps(e, ensure_ascii=False, default=_jsonable) + "\n")
            self._f.flush()
        return e

    def write_json(self, name, obj):
        if self.run_dir:
            with open(os.path.join(self.run_dir, name), "w", encoding="utf-8") as f:
                json.dump(obj, f, ensure_ascii=False, indent=1, default=_jsonable)

    def close(self):
        if self._f:
            self._f.close()
            self._f = None


def _jsonable(o):
    try:
        return float(o)
    except (TypeError, ValueError):
        return str(o)


def now():
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def pct(x):
    return "—" if x is None else f"{x:.1%}"


def table(headers, rows):
    """markdown 表格（終端機也看得懂）。"""
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def load_events(run_dir):
    with open(os.path.join(run_dir, "events.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def markdown_report(run_dir):
    """events.jsonl → report.md：只用這次執行記錄下來的數字。"""
    ev = load_events(run_dir)
    if ev and ev[0].get("mode") == "rl":
        from .rl import rl_report
        return rl_report(run_dir, ev)
    by = {}
    for e in ev:
        by.setdefault(e["kind"], []).append(e)
    lines = []
    start = by.get("start", [{}])[0]
    lines.append(f"# buildMyML 報告：{start.get('run', os.path.basename(run_dir))}")
    lines.append("")
    lines.append(f"- 指令：`{start.get('command', '')}`")
    dev = by.get("device", [{}])[0].get("device") or start.get("device", "")
    lines.append(f"- 時間：{start.get('time', '')}；buildMyML {start.get('version', '')}；device {dev}")
    data = by.get("data", [{}])[0]
    if data:
        known = f"（已知資料 {data['known']}）" if data.get("known") else ""
        lim = f"（--limit {data['limit']:,}）" if data.get("limit") else ""
        lines.append(f"- 資料：`{data.get('file')}`，{data.get('rows'):,} 列{lim}，sha256 `{data.get('sha256', '')[:16]}…`{known}")
    for v in by.get("val_file", []):
        lines.append(f"- 驗證集：`{v['file']}`，{v['rows']:,} 列，sha256 `{v['sha256'][:16]}…`")
    split = by.get("split", [{}])[0]
    if split:
        how = f"seed {split['seed']}" if split.get("seed") is not None else "val 是另一個檔案"
        lines.append(f"- 切分：train {split['train']:,} / val {split['val']:,}（{how}）")
    for t in by.get("targets", []):
        lines.append(f"- 輸出：{', '.join(f'`{x}`' for x in t['names'])}")
    for f in by.get("features", []):
        lines.append(f"- 輸入（{len(f['columns'])} 欄 → {f['width']} 個數字）：{', '.join(f'`{c}`' for c in f['columns'])}")
    lines.append("")
    steps = by.get("step", [])
    if steps:
        lines.append("## 每一步")
        lines.append("")
        rows = []
        image = any("images_per_s" in s for s in steps)
        for s in steps:
            row = [s["n"], s["name"], f"{s['params']:,}" if s.get("params") else "—", pct(s.get("train")), pct(s.get("val"))]
            if image:
                ch = [d.get("per_char") for d in (s.get("detail") or {}).values()]
                row += [pct(ch[0]) if ch else "—", f"{s['images_per_s']:,}" if s.get("images_per_s") else "—"]
            else:
                row.append(f"{s['cv_mean']:.1%}（{s['cv_min']:.1%}–{s['cv_max']:.1%}）" if s.get("cv_mean") is not None else "—")
            row.append(f"{s['seconds']:.2f}" if s.get("seconds") is not None else "—")
            rows.append(row)
        head = ["#", "做什麼", "參數", "train", "val"] + (["val 單字元", "張/秒"] if image else ["5-fold 平均（範圍）"]) + ["秒"]
        lines.append(table(head, rows))
        lines.append("")
        lines.append(f"指標：{steps[0].get('metric', '')}")
        lines.append("")
    diags = by.get("diagnosis", [])
    if diags:
        lines.append("## 診斷")
        lines.append("")
        for d in diags:
            lines.append(f"- **{d['title']}**（第 {d['step']} 步）：{d['detail']}")
            if d.get("advice"):
                lines.append(f"  → {d['advice']}")
        lines.append("")
    pred = by.get("predictions", [])
    if pred:
        lines.append("## 預測 vs 實測")
        lines.append("")
        lines.append(f"預測寫於 {pred[0]['written']}，比這次執行早 {pred[0]['before']}。")
        lines.append("")
        lines.append(table(["項目", "預測", "實測", ""], [[p["item"], p["predicted"], p["actual"], p["verdict"]]
                                                      for p in pred[0]["rows"]]))
        lines.append("")
    text = "\n".join(lines)
    with open(os.path.join(run_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    return text
