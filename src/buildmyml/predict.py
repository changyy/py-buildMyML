"""跑之前先寫預測：predictions.md（附寫下的時間），跑完自動對照。

表格每一列：項目（對應 run 的步驟名稱，例如「基準線」「線性模型」「MLP 16」）、預測的 val 值。
預測可以寫一個數字（±2 個百分點算對）或範圍（78–80%）。
"""
import datetime as _dt
import os
import re

TEMPLATE = """# 預測（寫於 {time}）

跑之前寫下你覺得 val 會是多少。範圍寫「78–80%」，單一數字寫「約 62%」（差 2 個百分點內算對）。
項目要跟 run 的步驟名稱一樣：基準線、線性模型、MLP 16、MLP 512×2（單一欄位規則寫「單一欄位規則」）。

| 項目 | 預測 val |
|---|---|
| 基準線 | |
| 單一欄位規則 | |
| 線性模型 | |
| MLP 16 | |
"""
RE_TIME = re.compile(r"寫於 ([0-9T:+\-]+)")
RE_ROW = re.compile(r"^\|\s*([^|]+?)\s*\|\s*([^|]*?)\s*\|")
RE_NUM = re.compile(r"(\d+(?:\.\d+)?)")


def write_template(run_dir):
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, "predictions.md")
    if not os.path.exists(path):
        t = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
        with open(path, "w", encoding="utf-8") as f:
            f.write(TEMPLATE.format(time=t))
    return path


def parse_range(text):
    nums = [float(x) / 100 for x in RE_NUM.findall(text.replace(",", ""))]
    if not nums:
        return None
    if len(nums) >= 2:
        return min(nums[:2]), max(nums[:2])
    return nums[0] - 0.02, nums[0] + 0.02


def compare_predictions(run_dir, rep):
    from .report import load_events, pct, table
    path = os.path.join(run_dir, "predictions.md")
    text = open(path, encoding="utf-8").read()
    m = RE_TIME.search(text)
    written = m.group(1) if m else "?"
    steps = [e for e in load_events(run_dir) if e["kind"] == "step"]
    start = next((e for e in load_events(run_dir) if e["kind"] == "start"), {})
    try:
        delta = _dt.datetime.fromisoformat(start["time"]) - _dt.datetime.fromisoformat(written)
        before = f"{int(delta.total_seconds() // 60)} 分鐘" if delta.total_seconds() >= 0 else "（預測比執行晚！）"
    except (KeyError, ValueError):
        before = "?"
    rows = []
    for line in text.splitlines():
        r = RE_ROW.match(line)
        if not r or r.group(1) in ("項目", "---") or set(r.group(1)) <= {"-"}:
            continue
        item, pred = r.group(1), r.group(2)
        rng = parse_range(pred)
        if not rng:
            continue
        step = next((s for s in steps if s["name"] == item or s["name"].startswith(item + "：")), None)
        if not step or step.get("val") is None:
            rows.append({"item": item, "predicted": pred, "actual": "（這次沒跑）", "verdict": ""})
            continue
        v = step["val"]
        ok = rng[0] - 1e-9 <= v <= rng[1] + 1e-9
        rows.append({"item": item, "predicted": pred, "actual": pct(v), "verdict": "✔" if ok else "✘"})
    rep.event("predictions", written=written, before=before, rows=rows)
    rep.say(f"\n[預測 vs 實測] 預測寫於 {written}（比這次執行早 {before}）")
    rep.say(table(["項目", "預測", "實測", ""], [[r["item"], r["predicted"], r["actual"], r["verdict"]] for r in rows]), 1)
