"""Use trained models from other programs: an HTTP JSON API (`buildmyml serve`) and an MCP server over stdio
(`buildmyml mcp`) for AI assistants. Standard library only; both load the same `runs/<name>/model/`.

HTTP
  GET  /models                      → [{name, model, inputs, outputs, val}]
  GET  /models/<name>               → the inputs a row needs, the outputs, how the model was chosen
  POST /models/<name>/predict       {"rows": [{"sex": "female", "age": 8}], "explain": false}
                                    → {"results": [{"survived": "1", "survived_prob": 0.79}], "notes": [...]}

MCP tools: list_models, describe_model, predict (same JSON as the HTTP API).
"""
import json
import os
import sys
import threading

from ._version import __version__
from .model import Model


class Registry:
    """name → Model. The name is the run folder's name (runs/titanic → titanic)."""

    def __init__(self, run_dirs):
        self.models, self.lock = {}, threading.Lock()
        for d in run_dirs:
            name = os.path.basename(os.path.normpath(d))
            if name in self.models:
                raise ValueError(f"兩個模型同名：{name}（run 資料夾名稱要不一樣）")
            self.models[name] = Model(d)

    def list(self):
        return [self.summary(n) for n in self.models]

    def summary(self, name):
        r = self.get(name).recipe
        return {"name": name, "model": r["model"], "inputs": r["needs"], "outputs": [t["name"] for t in r["targets"]],
                "val": r["val"], "cv": r.get("cv")}

    def describe(self, name):
        r = self.get(name).recipe
        outs = []
        for t in r["targets"]:
            o = {"name": t["name"], "kind": t["kind"]}
            if t["kind"] == "chars":
                o.update(length=t["length"], alphabet="".join(t["classes"]),
                         probability=f'{t["name"]}_prob = chance the whole string is right; '
                                     f'{t["name"]}_chars = each position')
            elif t["kind"] == "classify":
                o["classes"] = t["classes"]
                if t["width"] == 1:
                    o["probability_of"] = t["classes"][1]
            outs.append(o)
        cols = {}
        for e in r["encoders"]:
            if e["type"] == "image":
                cols[e["name"]] = {"type": "image", "size": e["size"], "color": "grayscale" if e["mode"] == "L" else "RGB",
                                   "value": "an image file path on the server's machine, or a data URI "
                                            "'data:image/png;base64,…'; other sizes are resized"}
            else:
                cols[e["name"]] = {"type": e["type"], **({"levels": [e["ref"]] + e["levels"]} if "levels" in e else {})}
        return {**self.summary(name), "computed": r["features"], "columns": cols, "outputs": outs,
                "why_this_model": r.get("why"), "trained_on": r["trained_on"], "train_rows": r["train_rows"],
                "buildmyml": r["buildmyml"],
                "missing_values": "leave a column out (or null) and it is filled the way training did"
                                  + ("; an image cannot be missing" if any(e["type"] == "image" for e in r["encoders"])
                                     else "")}

    def get(self, name):
        if name not in self.models:
            raise KeyError(f"no model {name!r}; have: {', '.join(self.models)}")
        return self.models[name]

    def predict(self, name, rows, explain=False):
        if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
            raise ValueError('"rows" must be a list of objects, e.g. [{"sex": "female", "age": 8}]')
        if len(rows) > 10000:
            raise ValueError("at most 10,000 rows per request")
        with self.lock:  # one model, one forward pass at a time
            results, notes, _ = self.get(name).predict(rows, explain=explain)
        return {"model": name, "results": results, "notes": notes}


# ---------- HTTP ----------

def make_http_server(reg, host="127.0.0.1", port=8000):
    """The server object, not yet serving (tests run it in a thread)."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        server_version = f"buildMyML/{__version__}"

        def reply(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def route(self):
            return [p for p in self.path.split("?")[0].split("/") if p]

        def do_GET(self):
            p = self.route()
            try:
                if p == ["models"]:
                    return self.reply(200, self.server.reg.list())
                if len(p) == 2 and p[0] == "models":
                    return self.reply(200, self.server.reg.describe(p[1]))
                return self.reply(404, {"error": "GET /models or /models/<name>"})
            except KeyError as e:
                return self.reply(404, {"error": e.args[0]})

        def do_POST(self):
            p = self.route()
            if len(p) != 3 or p[0] != "models" or p[2] != "predict":
                return self.reply(404, {"error": "POST /models/<name>/predict"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n > 20 * 2**20:
                    return self.reply(413, {"error": "request body over 20 MB"})
                req = json.loads(self.rfile.read(n) or b"{}")
                return self.reply(200, self.server.reg.predict(p[1], req.get("rows"), bool(req.get("explain"))))
            except KeyError as e:
                return self.reply(404, {"error": e.args[0]})
            except (ValueError, json.JSONDecodeError) as e:
                return self.reply(400, {"error": str(e)})

        def log_message(self, fmt, *args):
            sys.stderr.write(f"[serve] {self.address_string()} {fmt % args}\n")

    try:
        srv = ThreadingHTTPServer((host, port), H)
    except OSError as e:
        raise SystemExit(f"buildmyml: cannot listen on {host}:{port} ({e.strerror}) — another program uses it? try --port")
    srv.reg = reg
    return srv


def serve_http(reg, host="127.0.0.1", port=8000):
    srv = make_http_server(reg, host, port)
    print(f"buildMyML {__version__} serving {', '.join(reg.models)} on http://{host}:{srv.server_port}", flush=True)
    for name in reg.models:
        ins = ", ".join(f'"{c}": …' for c in reg.summary(name)["inputs"][:3])
        print(f"  curl -s localhost:{srv.server_port}/models/{name}/predict -d '{{\"rows\": [{{{ins}}}]}}'", flush=True)
    if host not in ("127.0.0.1", "localhost", "::1"):
        print("  ⚠ listening beyond this machine: there is no authentication — put it behind your own proxy", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return srv


# ---------- MCP (JSON-RPC 2.0, one message per line on stdin / stdout) ----------

PROTOCOL = "2025-06-18"
TOOLS = [
    {"name": "list_models", "description": "Models trained with buildMyML that this server can use: name, the input "
     "columns a row needs, the outputs, validation score.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "describe_model", "description": "One model in detail: every input column with its type and known "
     "category values, computed columns, outputs (classes, which class the probability is for), how it was chosen.",
     "inputSchema": {"type": "object", "properties": {"model": {"type": "string"}}, "required": ["model"]}},
    {"name": "predict", "description": "Run a model on rows. Each row is an object {column: value}; leave out "
     "unknown columns (they are filled the way training did). An image column takes a file path or a data URI "
     "(data:image/png;base64,…). Returns one prediction per row, with probabilities for classification (for a "
     "string output such as a CAPTCHA: the string, the chance it is all right, and each position's); explain=true "
     "also returns each input's push for a single-output linear model.",
     "inputSchema": {"type": "object", "properties": {
         "model": {"type": "string"}, "rows": {"type": "array", "items": {"type": "object"}},
         "explain": {"type": "boolean"}}, "required": ["model", "rows"]}},
]


def handle_mcp(reg, msg):
    """One JSON-RPC message → the reply (or None for notifications)."""
    mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
    if mid is None:
        return None
    if method == "initialize":
        result = {"protocolVersion": params.get("protocolVersion", PROTOCOL), "capabilities": {"tools": {}},
                  "serverInfo": {"name": "buildmyml", "version": __version__}}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        name, args = params.get("name"), params.get("arguments") or {}
        try:
            if name == "list_models":
                out = reg.list()
            elif name == "describe_model":
                out = reg.describe(args.get("model"))
            elif name == "predict":
                out = reg.predict(args.get("model"), args.get("rows"), bool(args.get("explain")))
            else:
                return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": f"unknown tool {name}"}}
            result = {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}],
                      "structuredContent": out if isinstance(out, dict) else {"models": out}, "isError": False}
        except (KeyError, ValueError) as e:
            result = {"content": [{"type": "text", "text": str(e.args[0] if e.args else e)}], "isError": True}
    else:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"method not found: {method}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def serve_mcp(reg, stdin=None, stdout=None):
    stdin, stdout = stdin or sys.stdin, stdout or sys.stdout
    print(f"buildMyML MCP server: {', '.join(reg.models)}", file=sys.stderr, flush=True)
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
        else:
            reply = handle_mcp(reg, msg)
        if reply is not None:
            stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
            stdout.flush()
