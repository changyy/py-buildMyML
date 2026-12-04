"""欄位運算式：`名稱 = 運算式`。

用 Python 的語法樹解析，只允許白名單裡的節點和函式，不會執行任意程式碼。
每一列各算一次；任何一個用到的值是缺值，結果就是缺值（除非用 missing(x) 自己處理）。
"""
import ast
import math
import re
import warnings

ALLOWED_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Call,
                 ast.Name, ast.Load, ast.Constant, ast.List, ast.Tuple,
                 ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.USub, ast.UAdd,
                 ast.Not, ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn)


class Missing(Exception):
    pass


def _num(x):
    if isinstance(x, bool):
        return float(x)
    if isinstance(x, (int, float)):
        return float(x)
    try:
        return float(x)
    except (TypeError, ValueError):
        raise Missing from None


def _log(x):
    x = _num(x)
    if x <= 0:
        raise Missing
    return math.log(x)


def _sqrt(x):
    x = _num(x)
    if x < 0:
        raise Missing
    return math.sqrt(x)


def _extract(text, pattern):
    m = re.search(pattern, str(text))
    if not m:
        raise Missing
    return m.group(1) if m.groups() else m.group(0)


def _bin(x, cuts):
    x = _num(x)
    return float(sum(x >= c for c in cuts))


FUNCS = {
    "log": _log, "sqrt": _sqrt, "abs": lambda x: abs(_num(x)), "round": lambda x, d=0: round(_num(x), int(d)),
    "min": lambda *a: min(_num(x) for x in a), "max": lambda *a: max(_num(x) for x in a),
    "clip": lambda x, lo, hi: min(max(_num(x), _num(lo)), _num(hi)), "bin": _bin,
    "extract": _extract, "contains": lambda t, s: s in str(t), "len": lambda t: float(len(str(t))),
    "lower": lambda t: str(t).lower(), "upper": lambda t: str(t).upper(),
    "number": _num, "text": lambda x: str(x),
}
DOC = ("四則運算、比較、and / or / not、x if 條件 else y；函式：" + "、".join(sorted(FUNCS)) +
       "、missing(欄位)（是否缺值，不會讓結果變缺值）")


class ExprError(ValueError):
    pass


def parse(spec):
    """'名稱 = 運算式' → (名稱, 編譯好的語法樹, 用到的欄位)。"""
    if "=" not in spec or spec.split("=", 1)[0].strip() == "":
        raise ExprError(f"要寫成「名稱 = 運算式」：{spec}")
    name, src = (s.strip() for s in spec.split("=", 1))
    if src.startswith("="):  # 「a == b」被切開了：名稱一定在第一個 = 之前
        raise ExprError(f"要寫成「名稱 = 運算式」：{spec}")
    try:
        with warnings.catch_warnings():  # 正規表示式裡的 \. 在 Python 字串是「無效跳脫」，但這裡就是要原樣保留
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(src, mode="eval")
    except SyntaxError as e:
        raise ExprError(f"{name}：運算式語法錯誤（{e.msg}）：{src}") from None
    names = set()
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_NODES):
            raise ExprError(f"{name}：不允許 {type(node).__name__}。可用的是 {DOC}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or (node.func.id not in FUNCS and node.func.id != "missing"):
                fn = getattr(node.func, "id", "?")
                raise ExprError(f"{name}：沒有函式 {fn}。可用的是 {DOC}")
            if node.keywords:
                raise ExprError(f"{name}：函式不接受具名參數")
        elif isinstance(node, ast.Name) and node.id not in FUNCS and node.id != "missing":
            names.add(node.id)
    return name, tree, src, names


def _eval(node, row):
    if isinstance(node, ast.Expression):
        return _eval(node.body, row)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        v = row[node.id]
        if v is None:
            raise Missing
        return v
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval(e, row) for e in node.elts]
    if isinstance(node, ast.UnaryOp):
        v = _eval(node.operand, row)
        if isinstance(node.op, ast.Not):
            return not v
        return -_num(v) if isinstance(node.op, ast.USub) else _num(v)
    if isinstance(node, ast.BinOp):
        a, b = _eval(node.left, row), _eval(node.right, row)
        if isinstance(node.op, ast.Add) and isinstance(a, str) and isinstance(b, str):
            return a + b
        a, b = _num(a), _num(b)
        op = node.op
        if isinstance(op, (ast.Div, ast.FloorDiv, ast.Mod)) and b == 0:
            raise Missing
        ops = {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b, ast.Div: lambda: a / b,
               ast.FloorDiv: lambda: a // b, ast.Mod: lambda: a % b, ast.Pow: lambda: a ** b}
        try:
            return ops[type(op)]()
        except (OverflowError, ValueError):
            raise Missing from None
    if isinstance(node, ast.BoolOp):
        vals = [_eval(v, row) for v in node.values]
        return all(vals) if isinstance(node.op, ast.And) else any(vals)
    if isinstance(node, ast.Compare):
        left = _eval(node.left, row)
        for op, comp in zip(node.ops, node.comparators):
            right = _eval(comp, row)
            l2, r2 = left, right
            if not isinstance(op, (ast.In, ast.NotIn)) and not (isinstance(left, str) and isinstance(right, str)):
                l2, r2 = _num(left), _num(right)
            ok = {ast.Eq: l2 == r2, ast.NotEq: l2 != r2}.get(type(op))
            if ok is None:
                if isinstance(op, ast.In):
                    ok = l2 in r2
                elif isinstance(op, ast.NotIn):
                    ok = l2 not in r2
                else:
                    ok = (l2 < r2 if isinstance(op, ast.Lt) else l2 <= r2 if isinstance(op, ast.LtE)
                          else l2 > r2 if isinstance(op, ast.Gt) else l2 >= r2)
            if not ok:
                return False
            left = right
        return True
    if isinstance(node, ast.IfExp):
        return _eval(node.body, row) if _eval(node.test, row) else _eval(node.orelse, row)
    if isinstance(node, ast.Call):
        if node.func.id == "missing":
            if len(node.args) != 1 or not isinstance(node.args[0], ast.Name):
                raise ExprError("missing() 只接受一個欄位名稱")
            return row[node.args[0].id] is None
        return FUNCS[node.func.id](*[_eval(a, row) for a in node.args])
    raise ExprError(f"不支援 {type(node).__name__}")


def evaluate(tree, rows):
    """rows：每列一個 {欄名: 值}（數字欄位是 float，其他是字串，缺值 None）→ 每列的結果（缺值 None）。"""
    out = []
    for row in rows:
        try:
            out.append(_eval(tree, row))
        except Missing:
            out.append(None)
    return out


def to_text(v):
    """運算結果 → 跟 CSV 讀進來一樣的字串，再交給型態判斷。"""
    if v is None:
        return None
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, float):
        return repr(int(v)) if v.is_integer() and abs(v) < 1e15 else f"{v:.10g}"
    return str(v)
