"""Saved models: predict on new rows (CLI, Python, HTTP, MCP) gives the same answers as training saw."""
import io
import json
import threading
import urllib.error
import urllib.request

import pytest

from buildmyml import load
from buildmyml.cli import main
from buildmyml.model import parse_row
from buildmyml.serve import Registry, handle_mcp, serve_mcp

from test_run import table  # noqa: F401  (fixture)


@pytest.fixture
def run_dir(table, tmp_path, capsys):
    runs = tmp_path / "runs"
    main(["run", table, "--target", "y", "--feature", "x1sq = x1 * x1", "--cv", "off",
          "--runs", str(runs), "--name", "m"])
    capsys.readouterr()
    return str(runs / "m")


def test_run_saves_model_and_recipe(run_dir):
    r = json.load(open(f"{run_dir}/model/recipe.json", encoding="utf-8"))
    assert r["features"] == {"x1sq": "x1 * x1"}
    assert "after" not in r["inputs"] and "row_id" not in r["inputs"]   # leak and id never reach the model
    assert r["needs"][0] == "x1" and "grp" in r["needs"]


def test_predict_reproduces_training_predictions(run_dir, table, tmp_path, capsys):
    out = tmp_path / "pred.csv"
    main(["predict", run_dir, table, "-o", str(out)])
    text = capsys.readouterr().out
    assert "這份資料也有答案「y」" in text and "訓練用的那個檔案" in text
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].endswith("predicted_y,predicted_y_prob") and len(lines) == 301


def test_python_api_missing_columns_and_unseen_levels(run_dir):
    m = load(run_dir)
    res, notes, _ = m.predict([{"x1": 2.0, "grp": "a"}, {"x1": -2, "grp": "zzz"}])
    assert res[0]["y"] == "1" and res[1]["y"] == "0"
    assert 0.5 < res[0]["y_prob"] <= 1
    assert any("沒有欄位" in n for n in notes) and any("zzz" in n for n in notes)


def test_row_values_may_contain_commas():
    assert parse_row("name=Doe, Miss. Jane, age=8") == {"name": "Doe, Miss. Jane", "age": "8"}


def test_mcp_tools(run_dir):
    reg = Registry([run_dir])
    assert handle_mcp(reg, {"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    tools = handle_mcp(reg, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]
    assert {t["name"] for t in tools} == {"list_models", "describe_model", "predict"}
    msgs = [{"jsonrpc": "2.0", "id": 2, "method": "tools/call",
             "params": {"name": "predict", "arguments": {"model": "m", "rows": [{"x1": 2, "grp": "a"}]}}},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
             "params": {"name": "predict", "arguments": {"model": "nope", "rows": []}}}]
    out = io.StringIO()
    serve_mcp(reg, io.StringIO("\n".join(json.dumps(m) for m in msgs) + "\n"), out)
    r2, r3 = [json.loads(line) for line in out.getvalue().splitlines()]
    assert r2["result"]["structuredContent"]["results"][0]["y"] == "1"
    assert r3["result"]["isError"]


def test_http_api(run_dir):
    from buildmyml.serve import make_http_server
    srv = make_http_server(Registry([run_dir]), "127.0.0.1", 0)   # port 0: any free port
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{srv.server_port}"
        body = json.dumps({"rows": [{"x1": 2, "grp": "a"}]}).encode()
        res = json.loads(urllib.request.urlopen(urllib.request.Request(f"{base}/models/m/predict", data=body),
                                                timeout=10).read())
        assert res["results"][0]["y"] == "1"
        assert json.loads(urllib.request.urlopen(f"{base}/models", timeout=10).read())[0]["name"] == "m"
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(urllib.request.Request(f"{base}/models/m/predict", data=b'{"rows": "x"}'), timeout=10)
        assert e.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()


def test_skill_install(tmp_path, capsys):
    main(["skill", "install", "--dir", str(tmp_path)])
    p = tmp_path / ".claude" / "skills" / "build-my-ml" / "SKILL.md"
    assert p.read_text(encoding="utf-8").startswith("---\nname: build-my-ml")
