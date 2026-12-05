"""v4: reinforcement learning on tic-tac-toe — dynamic programming vs Q-learning (pure Python, a few seconds)."""
import json
import os
import random

import pytest

from buildmyml import rl
from buildmyml.cli import main


@pytest.fixture(scope="module")
def solved():
    return rl.Solved(rl.get_game("tictactoe"))


def test_states_and_dynamic_programming(solved):
    g = rl.get_game("tictactoe")
    assert len(solved.states) == 5478                     # the well-known count, empty board included
    assert len(solved.live) == 4520 and solved.pairs == 16167
    assert [s["changed"] for s in solved.sweeps][-1] == 0
    assert len(solved.sweeps) == 6                        # draws start right at 0; wins / losses need 5 sweeps back
    assert all(v == 0 for v in rl.q_from_v(g, solved.V, g.start).values())   # every opening is a draw
    # X to move on XX. / OO. / ...: playing 2 wins at once
    assert solved.V["XX OO    "] == 1.0 and rl.optimal_moves(g, solved.V, "XX OO    ") == [2]


def test_perfect_player_never_loses(solved):
    g = rl.get_game("tictactoe")
    rng = random.Random(0)
    P = rl.perfect_player(g, solved.V, rng)
    for opp in (rl.random_player(g, rng), rl.perfect_player(g, solved.V, rng)):
        res = rl.evaluate(g, P, opp, 100)
        assert res["X"][2] == 0 and res["O"][2] == 0


def test_q_learning_random_play_learns_the_table(solved):
    """eps 1 (all random) still learns the best moves: the target is the best next value, not the move played."""
    from buildmyml.report import Reporter
    g = rl.get_game("tictactoe")
    rep = Reporter(None)
    Q, s, curve = rl.learn(g, rep, solved, 20000, 1.0, 0.5, "self", 0, every=5000, n_eval=50)
    assert s["table"] > 15000 and s["agree_all"] > 0.9
    Q0, s0, _ = rl.learn(g, rep, solved, 2000, 0.0, 0.5, "self", 0, every=1000, n_eval=20)
    assert s0["table"] < 50                                # no exploration: the same few games over and over


def test_cli_solve_learn_compare_and_report(tmp_path, capsys):
    runs = str(tmp_path / "runs")
    main(["rl", "solve", "tictactoe", "--runs", runs, "--name", "s", "--eval", "50"])
    out = capsys.readouterr().out
    assert "合法盤面 5,478" in out and "5 遍之後不再變" in out and "vs 隨機玩家" in out
    assert "## 動態規劃" in open(os.path.join(runs, "s", "report.md"), encoding="utf-8").read()

    main(["rl", "learn", "tictactoe", "--eps", "0,1", "--games", "2000", "--every", "1000", "--eval", "20",
          "--runs", runs, "--name", "c"])
    out = capsys.readouterr().out
    assert "[比較] 同樣的盤數，只改 ε" in out and "探索不夠" in out
    assert "| 0 | 自己 |" in out and "| 1 | 自己 |" in out
    for e in ("eps0", "eps1"):
        assert os.path.exists(os.path.join(runs, "c", e, "model", "qtable.json"))
    rep = open(os.path.join(runs, "c", "report.md"), encoding="utf-8").read()
    assert "## Q-learning" in rep and "| 1 | 自己 |" in rep
    ev = [json.loads(x) for x in open(os.path.join(runs, "c", "events.jsonl"), encoding="utf-8")]
    assert ev[0]["mode"] == "rl" and len([e for e in ev if e["kind"] == "learned"]) == 2

    main(["rl", "learn", "tictactoe", "--opponent", "random", "--games", "1000", "--every", "500", "--eval", "20",
          "--runs", runs, "--name", "r"])
    out = capsys.readouterr().out
    assert "對手 隨機玩家" in out and "只跟隨機玩家練" in out and "你不會懲罰的錯" not in out


def test_play_against_saved_table(tmp_path, capsys):
    runs = str(tmp_path / "runs")
    main(["rl", "learn", "tictactoe", "--eps", "1", "--games", "500", "--every", "500", "--eval", "10",
          "--runs", runs, "--name", "p"])
    capsys.readouterr()
    g, Q = rl.load_table(os.path.join(runs, "p"))
    moves = iter(["x", "4", "4", "0", "8", "2", "6", "1", "3", "5", "7"])   # junk and taken squares are asked again
    said = []
    result = rl.play_human(g, Q, read=lambda _: next(moves), say=said.append)
    assert result in ("X", "O", "D")
    assert any("要是空的格子" in s for s in said) and any(s.startswith("模型下") for s in said)


def test_bad_inputs(tmp_path):
    with pytest.raises(SystemExit):
        main(["rl", "learn", "chess", "--runs", str(tmp_path)])
    with pytest.raises(SystemExit):
        main(["rl", "learn", "tictactoe", "--eps", "2", "--runs", str(tmp_path)])
    with pytest.raises(SystemExit):
        main(["rl", "play", str(tmp_path / "nothing")])
