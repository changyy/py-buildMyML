import pytest

from buildmyml import expr
from buildmyml.table import Column, infer, read_table


def col(name, values):
    return infer(Column(name, values), len(values))


def test_type_guesses_come_with_reasons():
    assert col("n", ["1.5", "2", None, "3"]).type == "number"
    c = col("pclass", ["1", "2", "3"] * 10)
    assert c.type == "number" and "--type pclass:category" in c.reason
    assert col("flag", ["yes", "no", "yes"]).type == "boolean"
    assert col("sex", ["male", "female"] * 20).type == "category"
    assert col("d", ["2026-12-04", "2026-01-31"]).type == "date"
    assert col("name", [f"person {i}" for i in range(100)]).type == "text"
    assert col("user_id", [str(i) for i in range(100)]).type == "id"


def test_missing_values_are_none_and_counted(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("a,b\n1,x\n,NA\n3,?\n", encoding="utf-8")
    cols = read_table(str(p))
    assert cols["a"].values == ["1", None, "3"]
    assert cols["b"].values == ["x", None, None]
    assert infer(cols["b"], 3).n_missing == 2


def test_tsv_by_extension(tmp_path):
    p = tmp_path / "t.tsv"
    p.write_text("a\tb\n1\t2\n", encoding="utf-8")
    assert list(read_table(str(p))) == ["a", "b"]


def run(spec, rows):
    name, tree, src, names = expr.parse(spec)
    return name, names, expr.evaluate(tree, rows)


def test_expressions_compute_per_row_and_missing_propagates():
    rows = [{"sibsp": 1.0, "parch": 2.0}, {"sibsp": None, "parch": 0.0}]
    name, names, out = run("family = sibsp + parch + 1", rows)
    assert name == "family" and names == {"sibsp", "parch"} and out == [4.0, None]


def test_text_functions_and_conditionals():
    rows = [{"name": "Allen, Miss. Elisabeth"}, {"name": "Smith, Mr. John"}, {"name": "Nobody"}]
    _, _, out = run(r"title = extract(name, '(Mr|Mrs|Miss|Master)\.')", rows)
    assert out == ["Miss", "Mr", None]
    _, _, out = run("is_miss = 1 if contains(name, 'Miss') else 0", rows)
    assert out == [1, 0, 0]


def test_comparisons_mix_numbers_and_numeric_strings():
    _, _, out = run("first = pclass == 1", [{"pclass": "1"}, {"pclass": "3"}])
    assert out == [True, False]
    _, _, out = run("female = sex == 'female'", [{"sex": "female"}, {"sex": None}])
    assert out == [True, None]


def test_missing_function_does_not_propagate():
    _, _, out = run("no_age = missing(age)", [{"age": None}, {"age": 3.0}])
    assert out == [True, False]


def test_log_of_non_positive_is_missing():
    _, _, out = run("l = log(x)", [{"x": 0.0}, {"x": 1.0}])
    assert out == [None, 0.0]


@pytest.mark.parametrize("bad", [
    "x = __import__('os').system('true')",
    "x = a.b",
    "x = [i for i in a]",
    "x = open('f')",
    "x = lambda: 1",
    "= 1 + 2",
    "x = (",
])
def test_unsafe_or_broken_expressions_are_refused(bad):
    with pytest.raises(expr.ExprError):
        expr.parse(bad)


def test_to_text_matches_what_csv_would_hold():
    assert [expr.to_text(v) for v in (True, False, 3.0, 2.5, "a", None)] == ["1", "0", "3", "2.5", "a", None]
