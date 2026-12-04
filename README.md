# buildMyML

[![Tests](https://github.com/changyy/py-buildMyML/actions/workflows/ci.yml/badge.svg)](https://github.com/changyy/py-buildMyML/actions/workflows/ci.yml)

Transparent, step-by-step machine learning on your own table. Give it a CSV or TSV, pick the output column(s) and
the input column(s) — or compute new ones — and it climbs a ladder of models: baseline → single-column rules →
linear model → small neural network. Every step reports **what it did, why, what the result means, and what it
tries next**: how each column's type was guessed, how it was converted, train vs. validation scores, and
diagnoses such as data leakage, overfitting, or "not converged yet".

Most AutoML tools hand you the best model and a score. buildMyML is for learning: the process is the output.
Run it on a Mac (CPU or Apple GPU), and move the same command to a Colab GPU (L4 / A100) when the data gets big.

> **Status: pre-alpha.** Only `buildmyml doctor` works today. The design (in Traditional Chinese) is in
> [docs/DESIGN.md](docs/DESIGN.md).

## Planned usage (v1)

```bash
buildmyml inspect titanic3.csv                      # types, missing values, leakage warnings — no training
buildmyml run titanic3.csv --target survived \
    --features pclass,sex,age,fare \
    --feature "family = sibsp + parch + 1" \
    --feature "title = extract(name, '(Mr|Mrs|Miss|Master)\.')"
buildmyml report runs/<run>                         # markdown report with real numbers only
```

## Roadmap

| Version | Adds | Checked against |
|---|---|---|
| v1 | CSV/TSV, type guessing, column expressions, multiple outputs, model ladder, diagnoses, parameter sweeps, reports; Mac CPU / MPS | Titanic survival |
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
