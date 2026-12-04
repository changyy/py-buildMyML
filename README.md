# buildMyML

![PyPI](https://img.shields.io/pypi/v/buildmyml.svg)
[![PyPI Downloads](https://static.pepy.tech/badge/buildmyml)](https://pepy.tech/projects/buildmyml)
[![Tests](https://github.com/changyy/py-buildMyML/actions/workflows/ci.yml/badge.svg)](https://github.com/changyy/py-buildMyML/actions/workflows/ci.yml)

Transparent, step-by-step machine learning on your own table. Give it a CSV or TSV, pick the output column(s) and
the input column(s) — or compute new ones — and it climbs a ladder of models: baseline → single-column rules →
linear model → small neural network → (if worth it) a bigger one. Every step reports **what it did, why, what the
result means, and what it tries next**: how each column's type was guessed, how it was converted, train vs.
validation scores, 5-fold cross-validation, and diagnoses such as data leakage, overfitting or "not converged yet".

Most AutoML tools hand you the best model and a score. buildMyML is for learning: the process is the output.
It runs on a Mac (CPU or Apple GPU) or any machine with PyTorch. Reports are in Traditional Chinese for now; the
design notes (also in Chinese) are in [docs/DESIGN.md](docs/DESIGN.md).

> **Status: v1 (tabular data), pre-release.** Image columns (v2) and counting in aerial images (v3) are planned.

## Installation

```bash
pip install buildMyML        # or: uv tool install buildMyML
buildmyml doctor             # python / torch / cpu | mps | cuda check
```

## Try it: Titanic survival

buildMyML never downloads data for you. Get the file from its source (Vanderbilt Biostatistics, `titanic3`;
listed as Public on [OpenML](https://api.openml.org/d/40945)):

```bash
curl -L -o titanic3.csv https://hbiostat.org/data/repo/titanic3.csv
```

Look before you learn — every column's type with the reason, missing values, and which single column already
predicts the answer (a leak check):

```bash
buildmyml inspect titanic3.csv --target survived
```

```
[1] 單一欄位規則：每次只看一個欄位，用 train 決定最好的規則
  | boat ⚠ | 97.8% | 96.6% | 缺值 → 0；13 → 1；15 → 1；C → 1 …（共 28 種） |
  | sex    | 78.4% | 76.3% | male → 0；female → 1 |
    ⚠ 可能是資料洩漏：boat：只靠這一欄 val 就有 96.6%
    ⚠ 可能是資料洩漏：body：train 裡「body」有值的 95 列，答案全部是「0」
```

(`boat` — which lifeboat someone got into — is only known after the fact; `run` drops such columns by default.)

Then learn, with two computed columns:

```bash
buildmyml run titanic3.csv --target survived --type pclass:category \
    --drop name,ticket,cabin,home.dest \
    --feature "title = extract(name, '(Mr|Mrs|Miss|Master)\.')" \
    --feature "family = sibsp + parch + 1"
```

Each step prints why it was tried and what came out; the run folder keeps `events.jsonl` (every number) and
`report.md`.

## Commands

| Command | What it does |
|---|---|
| `inspect FILE [--target COL]` | column types with reasons, missing values, examples; with a target, single-column rules and leakage checks |
| `run FILE --target COL [...]` | baseline → rules → linear → MLP, with diagnoses; results in `runs/<name>/` |
| `predict NAME` | write your predictions first (time-stamped); `run --name NAME` then compares them with the results |
| `report runs/<name>` | markdown report from a run, real numbers only |
| `bench` | the same model on cpu / mps / cuda: rows per second |
| `doctor` | python / torch / device |

Useful `run` options: `--features a,b` (only these inputs), `--feature "name = expression"` (computed input,
repeatable), `--target "a, b"` (several outputs, one head each) or `--target "name = expression"`,
`--type col:category` (override a type guess), `--drop`, `--keep` (keep a suspected leak), `--ladder all`,
`--sweep "lr=0.01,0.001 hidden=16,64"`, `--cv on|off`, `--device auto|cpu|mps|cuda`.

Expressions are parsed, not executed: arithmetic, comparisons, `and`/`or`/`not`, `x if cond else y`, and the
functions `log sqrt abs round min max clip bin extract contains len lower upper number text missing`.

## Roadmap

| Version | Adds | Checked against |
|---|---|---|
| v1 | CSV/TSV, type guessing, column expressions, multiple outputs, model ladder, diagnoses, parameter sweeps, reports; CPU / MPS | Titanic survival: with the same split and the same ten features built by expressions, it reproduces a hand-written PyTorch experiment (validation: logistic regression 76.7%, MLP-16 80.2%) |
| v2 | image-path columns (CNN), multi-character outputs, `colab run --gpu L4 / A100` | self-generated CAPTCHAs |
| v3 | tiling large images, point annotations, density-map counting | counting animals in public aerial imagery |

## Install (development)

```bash
uv sync
uv run buildmyml doctor
uv run pytest -q
```

## License

MIT
