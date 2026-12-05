"""強化學習（v4）：輪流下的兩人遊戲，動態規劃（value iteration）和 Q-learning 用同一張表。

價值永遠從「輪到下的那一方」來看：贏 +1、和 0、輸 −1。同一條式子（Bellman）：
  這一步的價值 = 這步下完就結束 ? 獎勵 : −（對手在下一個盤面最好的價值）
動態規劃用規則算出下一個盤面；Q-learning 只用實際下出來的那一個。

目前內建井字棋；遊戲只要提供 start / moves / play / reward / turn / done / show，就能用同一套 solve / learn / play。
"""
import json
import os
import random
import time


# ---------- 遊戲 ----------

class TicTacToe:
    name = "tictactoe"
    title = "井字棋"
    LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
    start = " " * 9
    players = ("X", "O")

    def winner(self, b):
        for i, j, k in self.LINES:
            if b[i] != " " and b[i] == b[j] == b[k]:
                return b[i]
        return None

    def done(self, b):
        return self.winner(b) is not None or " " not in b

    def turn(self, b):
        return "X" if b.count("X") == b.count("O") else "O"

    def moves(self, b):
        return [i for i in range(9) if b[i] == " "]

    def play(self, b, i):
        return b[:i] + self.turn(b) + b[i + 1:]

    def reward(self, b2):
        """剛下完的一方拿到的獎勵：贏 1、和 0；還沒結束回傳 None。"""
        if self.winner(b2):
            return 1.0
        if " " not in b2:
            return 0.0
        return None

    def pieces(self, b):
        return 9 - b.count(" ")

    def show(self, b, numbers=True):
        cells = [c if c != " " else (str(i) if numbers else ".") for i, c in enumerate(b)]
        return "\n".join(" " + " | ".join(cells[r * 3:r * 3 + 3]) for r in range(3))


GAMES = {"tictactoe": TicTacToe}


def get_game(name):
    if name not in GAMES:
        raise ValueError(f"不認得的遊戲 {name}：目前有 {', '.join(GAMES)}")
    return GAMES[name]()


def sv(v):
    return "0" if v == 0 else f"{v:+.0f}"


def all_states(g):
    seen, todo = {g.start}, [g.start]
    while todo:
        b = todo.pop()
        if g.done(b):
            continue
        for i in g.moves(b):
            c = g.play(b, i)
            if c not in seen:
                seen.add(c)
                todo.append(c)
    return seen


# ---------- 動態規劃 ----------

def value_iteration(g, states, say=None):
    """每一遍都用上一遍的表（同步更新），直到沒有盤面再變。回傳 (V, 每一遍的紀錄)。"""
    live = sorted(s for s in states if not g.done(s))
    V = {s: 0.0 for s in live}
    sweeps = []
    while True:
        new = {}
        for s in live:
            best = -2.0
            for i in g.moves(s):
                c = g.play(s, i)
                r = g.reward(c)
                best = max(best, r if r is not None else -V[c])
            new[s] = best
        moved = [x for x in live if new[x] != V[x]]
        V = new
        by = {}
        for x in moved:
            k = (g.pieces(x), sv(V[x]))
            by[k] = by.get(k, 0) + 1
        sweeps.append({"sweep": len(sweeps) + 1, "changed": len(moved),
                       "by": [{"pieces": n, "value": v, "count": c} for (n, v), c in sorted(by.items())]})
        if say:
            detail = "、".join(f"{n} 子 {v} {c:,}" for (n, v), c in sorted(by.items()))
            say(f"  第 {len(sweeps)} 遍：{len(moved):,} 個盤面的價值變了" + (f"（盤上幾子、變成多少：{detail}）" if detail else ""))
        if not moved:
            return V, sweeps


def q_from_v(g, V, s):
    out = {}
    for i in g.moves(s):
        c = g.play(s, i)
        r = g.reward(c)
        out[i] = r if r is not None else -V[c]
    return out


def optimal_moves(g, V, s):
    q = q_from_v(g, V, s)
    m = max(q.values())
    return [i for i, v in q.items() if v == m]


def perfect_play_states(g, V):
    seen, todo = {g.start}, [g.start]
    while todo:
        b = todo.pop()
        for i in optimal_moves(g, V, b):
            c = g.play(b, i)
            if not g.done(c) and c not in seen:
                seen.add(c)
                todo.append(c)
    return seen


# ---------- 玩家與評估 ----------

def perfect_player(g, V, rng):
    """最佳步裡隨機挑一步（不然每盤都一樣）。"""
    return lambda b: rng.choice(optimal_moves(g, V, b))


def random_player(g, rng):
    return lambda b: rng.choice(g.moves(b))


def greedy(g, Q, b):
    """Q 最大的那一步；一樣大時取編號最小的（沒試過的步都是初始值 0）。"""
    return max(g.moves(b), key=lambda i: (Q.get((b, i), 0.0), -i))


def q_player(g, Q):
    return lambda b: greedy(g, Q, b)


def play_game(g, first, second):
    b = g.start
    while not g.done(b):
        b = g.play(b, (first if g.turn(b) == g.players[0] else second)(b))
    return g.winner(b) or "D"


def evaluate(g, agent, opponent, n):
    """agent 當先手 n 盤、後手 n 盤 → {先手: (贏, 和, 輸), 後手: ...}。"""
    out = {}
    for side in g.players:
        w = d = l = 0
        for _ in range(n):
            r = play_game(g, agent, opponent) if side == g.players[0] else play_game(g, opponent, agent)
            if r == "D":
                d += 1
            elif r == side:
                w += 1
            else:
                l += 1
        out[side] = (w, d, l)
    return out


def fmt_eval(g, res, n):
    names = {g.players[0]: "先手", g.players[1]: "後手"}
    return "　".join(f"{names[s]} 贏 {w / n:.1%} 和 {d / n:.1%} 輸 {l / n:.1%}" for s, (w, d, l) in res.items())


def agreement(g, Q, V, states):
    return sum(greedy(g, Q, s) in optimal_moves(g, V, s) for s in states) / len(states)


# ---------- Q-learning ----------

def best_q(g, Q, b):
    return max(Q.get((b, i), 0.0) for i in g.moves(b))


def pick(g, Q, b, eps, rng):
    return rng.choice(g.moves(b)) if rng.random() < eps else greedy(g, Q, b)


def _update(Q, key, target, alpha):
    q = Q.get(key, 0.0)
    Q[key] = q + alpha * (target - q)


def self_play_game(g, Q, eps, alpha, rng):
    """兩邊用同一張表；目標 = 獎勵，或 −（對手在下一個盤面最好的價值）。"""
    b = g.start
    while not g.done(b):
        i = pick(g, Q, b, eps, rng)
        c = g.play(b, i)
        r = g.reward(c)
        _update(Q, (b, i), r if r is not None else -best_q(g, Q, c), alpha)
        b = c


def vs_random_game(g, Q, eps, alpha, rng, side):
    """只有 agent 學，對手隨機。對手回完一步，才是 agent 的下一個盤面（目標不用加負號）。"""
    b, last = g.start, None
    while not g.done(b):
        if g.turn(b) == side:
            i = pick(g, Q, b, eps, rng)
            c = g.play(b, i)
            r = g.reward(c)
            if last is not None:
                _update(Q, last, best_q(g, Q, b), alpha)
            if r is not None:
                _update(Q, (b, i), r, alpha)
                last = None
            else:
                last = (b, i)
            b = c
        else:
            b = g.play(b, rng.choice(g.moves(b)))
            if g.done(b) and last is not None:
                _update(Q, last, -1.0 if g.winner(b) else 0.0, alpha)


# ---------- 指令 ----------

class Solved:
    """動態規劃的標準答案（learn 用來對答案、當完美玩家）。"""

    def __init__(self, g, say=None):
        t = time.time()
        self.states = all_states(g)
        self.t_states = time.time() - t
        t = time.time()
        self.V, self.sweeps = value_iteration(g, self.states, say)
        self.t_dp = time.time() - t
        self.live = sorted(s for s in self.states if not g.done(s))
        self.pairs = sum(len(g.moves(s)) for s in self.live)
        self.pp = sorted(perfect_play_states(g, self.V))


def solve(g, rep, n_eval=1000, seed=0):
    say = rep.say
    term = sorted(s for s in all_states(g) if g.done(s))
    say(f"[{g.title}] 動態規劃（value iteration）：知道規則，把每個盤面的價值一遍遍算到不再變")
    say("為什麼：這是標準答案。之後的 Q-learning 不知道規則、只能自己下，學到的表可以跟這張對答案", 1)
    say("價值從輪到下的那一方來看：贏 +1、和 0、輸 −1；這一步的價值 = 這步就結束 ? 獎勵 : −（對手在下一個盤面最好的價值）", 1)
    S = Solved(g, say=lambda x: say(x))
    wins = {p: sum(g.winner(s) == p for s in term) for p in g.players}
    draws = len(term) - sum(wins.values())
    say(f"\n[盤面] 合法盤面 {len(S.states):,} 個（含空盤面）：還沒結束 {len(S.live):,}、結束 {len(term):,}"
        f"（{'、'.join(f'{p} 贏 {n:,}' for p, n in wins.items())}、和 {draws:,}）")
    say(f"還沒結束的盤面上，「盤面 + 一步」共 {S.pairs:,} 個：Q-learning 的表格最多這麼多格", 1)
    rep.event("states", states=len(S.states), live=len(S.live), terminal=len(term), wins=wins, draws=draws, pairs=S.pairs)
    n = len(S.sweeps)
    say(f"\n[動態規劃] {n - 1} 遍之後不再變（第 {n} 遍確認），{len(S.live):,} 個盤面，{S.t_dp:.2f} 秒")
    vals = [S.V[s] for s in S.live]
    say(f"價值：+1 {vals.count(1.0):,} 個、0 {vals.count(0.0):,} 個、−1 {vals.count(-1.0):,} 個", 1)
    say("為什麼這麼少遍：表格的初始值 0 剛好就是和局的價值，只有必勝 / 必敗要往回傳，一遍往回推一步", 1)
    first = q_from_v(g, S.V, g.start)
    say("空盤面每一步之後的價值：" + " ".join(f"{i}:{sv(v)}" for i, v in first.items()), 1)
    say(f"雙方都只下最佳步會遇到的盤面：{len(S.pp):,} 個", 1)
    rep.event("dp", sweeps=S.sweeps, seconds=round(S.t_dp, 3), values={"+1": vals.count(1.0), "0": vals.count(0.0), "-1": vals.count(-1.0)},
              start_values={str(i): v for i, v in first.items()}, perfect_play_states=len(S.pp))
    rng = random.Random(seed)
    P = perfect_player(g, S.V, rng)
    say(f"\n[完美玩家] 每一步挑價值最高的（一樣高的隨機挑），先後手各 {n_eval:,} 盤")
    for name, opp in (("隨機玩家", random_player(g, rng)), ("完美玩家", perfect_player(g, S.V, rng))):
        res = evaluate(g, P, opp, n_eval)
        say(f"vs {name}：{fmt_eval(g, res, n_eval)}", 1)
        rep.event("eval", who="perfect", opponent=name, games=n_eval, result=res)
    return S


def learn(g, rep, S, games, eps, alpha, opponent, seed, every=1000, n_eval=1000, say_every=10):
    """一次 Q-learning；回傳摘要（也寫進 events）。亂數順序跟系列（四）的手寫實驗一樣，數字可以對照。"""
    say = rep.say
    rng = random.Random(seed)
    Q = {}
    P = perfect_player(g, S.V, random.Random(seed + 1))
    R = random_player(g, random.Random(seed + 2))
    who = "自己" if opponent == "self" else "隨機玩家"
    say(f"\n[Q-learning] 對手 {who}、ε {eps:g}、學習率 {alpha}、{games:,} 盤、seed {seed}")
    say(f"每一步有 ε 的機率亂下（探索），其他時候下表格裡最好的那步；下完把那一格往「目標」移 學習率 × 差距", 1)
    say(f"每 {every:,} 盤停下來，不亂下，對完美玩家先後手各 {n_eval:,} 盤，量輸的比例", 1)
    curve, t_train = [], 0.0
    for k in range(1, games + 1):
        t = time.time()
        if opponent == "self":
            self_play_game(g, Q, eps, alpha, rng)
        else:
            vs_random_game(g, Q, eps, alpha, rng, g.players[0] if k % 2 else g.players[1])
        t_train += time.time() - t
        if k % every == 0:
            res = evaluate(g, q_player(g, Q), P, n_eval)
            loss = (res[g.players[0]][2] + res[g.players[1]][2]) / (2 * n_eval)
            row = {"games": k, "loss_vs_perfect": loss, "table": len(Q),
                   "agree_pp": agreement(g, Q, S.V, S.pp), "agree_all": agreement(g, Q, S.V, S.live)}
            curve.append(row)
            rep.event("curve", eps=eps, **row)
            if k == every or k % (every * say_every) == 0:
                say(f"{k:>9,} 盤：對完美玩家輸 {loss:.1%}　表格 {len(Q):,} / {S.pairs:,} 格"
                    f"　跟動態規劃一樣好的步：完美對局 {row['agree_pp']:.1%}、全部 {row['agree_all']:.1%}", 1)
    zero_from = next((r["games"] for i, r in enumerate(curve) if all(x["loss_vs_perfect"] == 0 for x in curve[i:])), None)
    say(f"訓練 {t_train:.1f} 秒（每秒 {games / max(t_train, 1e-9):,.0f} 盤）", 1)
    A = q_player(g, Q)
    vp = evaluate(g, A, P, n_eval)
    vr = evaluate(g, A, R, n_eval)
    ag_pp, ag_all = agreement(g, Q, S.V, S.pp), agreement(g, Q, S.V, S.live)
    say(f"最後（先後手各 {n_eval:,} 盤）", 1)
    say(f"vs 完美玩家：{fmt_eval(g, vp, n_eval)}", 2)
    say(f"vs 隨機玩家：{fmt_eval(g, vr, n_eval)}", 2)
    say(f"跟動態規劃一樣好的步：完美對局的盤面 {ag_pp:.1%}（{len(S.pp):,} 個）、全部 {ag_all:.1%}（{len(S.live):,} 個）", 2)
    summary = {"eps": eps, "alpha": alpha, "opponent": opponent, "seed": seed, "games": games, "table": len(Q), "pairs": S.pairs,
               "zero_loss_from": zero_from, "vs_perfect": vp, "vs_random": vr, "agree_pp": ag_pp, "agree_all": ag_all,
               "seconds": round(t_train, 2), "loss_vs_perfect": (vp[g.players[0]][2] + vp[g.players[1]][2]) / (2 * n_eval),
               "loss_second": vp[g.players[1]][2] / n_eval}
    rep.event("learned", **summary)
    for line in diagnose(g, summary, curve, S):
        say(line, 2)
    return Q, summary, curve


def diagnose(g, s, curve, S):
    out = []
    cover = s["table"] / s["pairs"]
    if s["zero_loss_from"]:
        out.append(f"✓ 從第 {s['zero_loss_from']:,} 盤起對完美玩家沒再輸過（每 {curve[1]['games'] - curve[0]['games'] if len(curve) > 1 else s['games']:,} 盤量一次）")
    else:
        out.append(f"⚠ 還會輸：最後對完美玩家輸 {s['loss_vs_perfect']:.1%}（後手 {s['loss_second']:.1%}）")
    if cover < 0.9:
        out.append(f"⚠ 探索不夠：表格只填了 {cover:.0%}（{s['table']:,} / {s['pairs']:,} 格）。沒試過的步永遠是初始值 0，"
                   f"跟真的和局分不出來")
        out.append("  → 加大 --eps" + ("；自己跟自己下時，你不會懲罰的錯，就學不到那是錯" if s["opponent"] == "self" else ""))
    if s["opponent"] == "random" and s["loss_vs_perfect"] > 0:
        out.append("⚠ 只跟隨機玩家練：學到的是怎麼贏這個對手，對完美玩家還會輸")
    tail = [r["loss_vs_perfect"] for r in curve[int(len(curve) * 0.7):]]
    if len(tail) >= 3 and max(tail) - min(tail) > 0.2:
        out.append(f"⚠ 不穩：最後 30% 的量測裡，輸的比例在 {min(tail):.1%}–{max(tail):.1%} 之間跳"
                   f" → 學習率（--alpha）小一點，每一盤就不會把表格改寫太多")
    if s["agree_all"] == 1.0:
        out.append("✓ 表格選的每一步都跟動態規劃的最佳步一樣：不知道規則，只靠下棋學到了標準答案")
    return out


def save_table(g, Q, run_dir, summary):
    d = os.path.join(run_dir, "model")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "qtable.json"), "w", encoding="utf-8") as f:
        json.dump({"game": g.name, "q": {f"{b}|{i}": round(v, 6) for (b, i), v in sorted(Q.items())}}, f, ensure_ascii=False)
    with open(os.path.join(d, "recipe.json"), "w", encoding="utf-8") as f:
        json.dump({"kind": "rl", "game": g.name, **{k: summary[k] for k in ("eps", "alpha", "opponent", "seed", "games")}}, f, ensure_ascii=False, indent=1)
    return d


def load_table(run_dir):
    d = os.path.join(run_dir, "model")
    data = json.load(open(os.path.join(d, "qtable.json"), encoding="utf-8"))
    Q = {}
    for k, v in data["q"].items():
        b, i = k.rsplit("|", 1)
        Q[(b, int(i))] = v
    return get_game(data["game"]), Q


def compare_table(g, rows):
    head = ["ε", "對手", "對完美玩家輸", "後手輸", "表格", "一樣好的步：完美對局 / 全部", "對隨機：先手贏 / 後手輸", "從第幾盤起不再輸"]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    first, second = g.players
    for s in rows:
        n = sum(s["vs_random"][first])
        cells = [f"{s['eps']:g}", "自己" if s["opponent"] == "self" else "隨機", f"{s['loss_vs_perfect']:.1%}", f"{s['loss_second']:.1%}",
                 f"{s['table']:,} / {s['pairs']:,}", f"{s['agree_pp']:.1%} / {s['agree_all']:.1%}",
                 f"{s['vs_random'][first][0] / n:.1%} / {s['vs_random'][second][2] / n:.1%}",
                 f"{s['zero_loss_from']:,}" if s["zero_loss_from"] else "還會輸"]
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    return "\n".join(lines)


def rl_report(run_dir, events):
    """events.jsonl → report.md（強化學習）：只用這次執行記錄下來的數字。"""
    by = {}
    for e in events:
        by.setdefault(e["kind"], []).append(e)
    start = by["start"][0]
    g = get_game(start["game"])
    out = [f"# buildMyML 報告：{start.get('run')}（強化學習，{g.title}）", "",
           f"- 指令：`{start.get('command', '')}`", f"- 時間：{start.get('time', '')}；buildMyML {start.get('version', '')}", ""]
    st = by.get("states", [{}])[0]
    if st:
        out += [f"- 合法盤面 {st['states']:,}（還沒結束 {st['live']:,}）；「盤面 + 一步」{st['pairs']:,} 個", ""]
    dp = by.get("dp", [{}])[0]
    if dp:
        out += ["## 動態規劃", "", "| 第幾遍 | 價值變了的盤面 |", "|---|---|"]
        out += [f"| {s['sweep']} | {s['changed']:,} |" for s in dp["sweeps"]]
        out += ["", f"{dp['seconds']} 秒；價值 +1 {dp['values']['+1']:,}、0 {dp['values']['0']:,}、−1 {dp['values']['-1']:,}", ""]
    for e in by.get("eval", []):
        n = e["games"]
        out.append(f"- 完美玩家 vs {e['opponent']}：" + "　".join(f"{s} 贏 {w / n:.1%} 和 {d / n:.1%} 輸 {l / n:.1%}" for s, (w, d, l) in e["result"].items()))
    learned = by.get("learned", [])
    if learned:
        out += ["", "## Q-learning", "", compare_table(g, learned), ""]
        out.append("（對完美玩家輸 = 先後手各算一半；表格 = 填過的「盤面 + 一步」/ 全部；一樣好的步 = 表格選的步在動態規劃的最佳步裡）")
    return "\n".join(out) + "\n"


def play_human(g, Q, read=input, say=print, human_first=True):
    """在終端機跟練好的表下一盤。"""
    b = g.start
    human = g.players[0] if human_first else g.players[1]
    say(f"你是 {human}；輸入格號（0–8）")
    while not g.done(b):
        say(g.show(b))
        if g.turn(b) == human:
            while True:
                x = read("你下哪一格？ ").strip()
                if x.isdigit() and int(x) in g.moves(b):
                    b = g.play(b, int(x))
                    break
                say(f"  要是空的格子：{g.moves(b)}")
        else:
            i = greedy(g, Q, b)
            qs = "  ".join(f"{m}:{Q.get((b, m), 0.0):+.2f}" for m in g.moves(b))
            say(f"模型下 {i}（表格裡每一步的 Q：{qs}）")
            b = g.play(b, i)
    say(g.show(b, numbers=False))
    w = g.winner(b)
    say("和局" if w is None else ("你贏了" if w == human else "模型贏了"))
    return w or "D"
