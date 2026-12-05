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

> **Status: v3 — tables, images and counting in big photos; reinforcement learning (v4) in progress.**

## Installation

```bash
pip install buildMyML        # or: uv tool install buildMyML
buildmyml doctor             # python / torch / cpu | mps | cuda check
pip install 'buildMyML[captcha]'   # only for `buildmyml make captcha`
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

Each step prints why it was tried and what came out; the run folder keeps `events.jsonl` (every number),
`report.md`, and the chosen model in `model/` (the best 5-fold mean; the simpler one when within 0.5 points).

## Use the trained model

`model/` holds the weights and a `recipe.json` with everything needed to turn a raw row into the model's numbers —
column types, the expressions, and the statistics taken from the training rows. New rows go through the same steps;
nothing is re-fitted on them.

```bash
buildmyml predict runs/titanic new_passengers.csv          # → new_passengers_predicted.csv
buildmyml predict runs/titanic --explain \
    --row "pclass=3, sex=female, age=8, name=Doe, Miss. Jane" --row "pclass=1, sex=male, age=40, fare=80"
```

```
[模型] runs/titanic：線性模型（val 80.5%，buildMyML 1.20261205.1010405）
  ⚠ 沒有欄位 sibsp, parch, embarked：全部當缺值（用訓練時的補值方式）
| pclass | sex | age | fare | name | → survived | 機率（1） |
|---|---|---|---|---|---|---|
| 3 | female | 8 |  | Doe, Miss. Jane | 1 | 0.7519 |
| 1 | male | 40 | 80 |  | 0 | 0.3741 |

第 1 列：起點 -2.43　sex=female +3.01　age +0.47　title=Miss -0.23　family +0.18　sibsp +0.13　fare -0.04　parch +0.01
```

Missing columns are filled the way training filled them; categories never seen in training are reported. If the file
also has the answer column, `predict` scores it — and warns when it is the training file itself (that score is
inflated: the model has seen most of those rows).

From Python:

```python
import buildmyml
model = buildmyml.load("runs/titanic")
results, notes, _ = model.predict([{"pclass": 3, "sex": "female", "age": 8}])
# results → [{'survived': '1', 'survived_prob': 0.7914}]
```

### As an API, or a tool for AI assistants

```bash
buildmyml serve runs/titanic --port 8000          # HTTP JSON API on localhost (no authentication)
curl -s localhost:8000/models/titanic/predict -d '{"rows": [{"pclass": 3, "sex": "female", "age": 8}]}'
# {"model": "titanic", "results": [{"survived": "1", "survived_prob": 0.7914}], "notes": [...]}

claude mcp add buildmyml -- buildmyml mcp "$PWD/runs/titanic"   # MCP (stdio): list_models / describe_model / predict
buildmyml skill install                                          # Claude Code skill: the learning workflow
```

`GET /models` lists the loaded models, `GET /models/<name>` describes the inputs (types, known category values,
computed columns) and outputs; several run folders can be served at once. Only the Python standard library is used.

## Images: read your own CAPTCHAs (v2)

A column of image paths makes it an image task; an answer column of equal-length strings is predicted one position
at a time. Make a reproducible set — the same seed gives the same images (the `captcha` package's unseedable
`secrets` calls are swapped for a seeded generator), and fingerprints of the answers and the pixels are printed:

```bash
buildmyml make captcha train --count 100000 --seed 1     # train/labels.csv (image,text) + train/images/
buildmyml make captcha val --count 2000 --seed 2
buildmyml run train/labels.csv --target text --val val/labels.csv --limit 10000 --steps 7800 --name captcha_10k
```

```
[輸出] text：4 個字元的字串：每個位置一個分類、36 選 1（0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ）；模型輸出 4 × 36 = 144 個數字
[4] CNN：1×60×160 → 4 層（3×3 卷積 32 / 64 / 128 / 128 → 每層長寬減半）→ 128×3×10 → 輸出
  參數 793,712　train 99.8%　val 62.2%　581.9 秒（mps，每秒 1,716 張）
  text：單字元 87.1%、整串 62.2%（單字元的 4 次方 = 57.4%；各位置 95.5% / 80.1% / 79.5% / 93.2%）
  最常錯（1,036 / 8,000 個字元錯）：0→O 69、O→0 56、D→0 12、X→K 9、0→D 8、1→7 8、M→W 7、I→Z 7
```

The ladder for images is baseline → linear (one weight per pixel) → MLP 512×2 → CNN, in mini-batches with a learning
curve every 500 steps. Validation full-string accuracy on an Apple M1 Pro GPU (MPS), 7,800 steps of 128 images:

| Model | 1,000 images | 10,000 | 100,000 | Seconds (MPS) |
|---|---|---|---|---|
| linear, 1.4 M parameters | 0.1% | 0.1% | 1.1% | 16–17 |
| MLP 512×2, 5.3 M | 0.0% | 0.8% | 9.0% | 40–53 |
| CNN, 0.8 M | 4.3% | 62.2% | 89.8% | 582–592 |
| CNN in the hand-written experiment | 4.3% | 62.2% | 89.9% | 583–594 |

With the same images, models, sampling order and seeds, the results match the hand-written PyTorch experiment the
tool was built from: identical at 1k and 10k, one string out of 2,000 apart at 100k (GPU floating-point order).
With 1,000 images every model scores 100% on train — the linear model and the MLP learn the answers by heart.

Use it — one image, a CSV of them, Python, the HTTP API or MCP (paths, or `data:image/png;base64,…`):

```bash
buildmyml predict runs/captcha_10k --row "image=val/images/000000.png" --row "image=val/images/000001.png"
```

```
| image | → text | 機率（整串） |
|---|---|---|
| val/images/000000.png | S22N | 0.998 |
| val/images/000001.png | 114E | 0.9926 |
```

(The first one is really `S2IN` — a confident mistake; `text_chars` in `--json` gives each position's probability.)

### On a Colab GPU, from the terminal

```bash
uv tool install google-colab-cli && colab usage        # once: sign in
buildmyml colab run --gpu L4,A100 --retry-for 2h \
    --make "captcha train --count 100000 --seed 1" --make "captcha val --count 2000 --seed 2" \
    -- train/labels.csv --target text --val val/labels.csv --steps 7800 --name captcha_100k
```

Everything for `run` goes after `--`. GPUs are tried in order, in rounds until `--retry-for` runs out (a failed start
costs nothing); the VM is always stopped, also when the connection is lost; the run folder (report, events, model)
comes back to `runs/<name>/`. `--upload PATH` sends your own files instead, `--wheel auto` installs this checkout,
`--dry-run` only writes the job. Compute units before and after are recorded in `runs/<name>.colab_record.json`.

## Reinforcement learning: tic-tac-toe (v4)

```bash
buildmyml rl solve tictactoe                          # dynamic programming: the exact value of every position
buildmyml rl learn tictactoe --eps 0,0.1,0.3,0.5,1    # Q-learning from self-play, one run per exploration rate
buildmyml rl play runs/<name>                         # play the learned table
```

Dynamic programming and Q-learning use the same equation (a move is worth its reward, or minus the opponent's best
value in the next position); dynamic programming computes the next position from the rules, Q-learning only sees the
one actually played. With 10% random moves, self-play still loses to a perfect player after 100,000 games; playing
every practice move at random learns the exact table, because the target is the best next value, not the move played.

## Commands

| Command | What it does |
|---|---|
| `inspect FILE [--target COL]` | column types with reasons, missing values, examples; with a target, single-column rules and leakage checks |
| `run FILE --target COL [...]` | baseline → rules → linear → MLP (→ CNN for an image column), with diagnoses; results in `runs/<name>/` |
| `make captcha DIR --count N --seed S` | reproducible CAPTCHA images + `labels.csv`, with fingerprints |
| `tiles ANNOTATIONS --images DIR --out DIR --box x0,y0,x1,y1 [--size 128] [--count-size 256] [--crop 64]` | big images + one row per object → small tiles + `detect.csv` (has an object?), `count.csv` (how many?), `crops.csv` (which class?) for `run` |
| `rl solve tictactoe` / `rl learn tictactoe --eps 0,0.1,1` / `rl play runs/NAME` | reinforcement learning on tic-tac-toe: dynamic programming's exact table vs Q-learning from play; exploration compared; play the learned table |
| `count RUN IMAGES... [--truth FILE --box ...] [--out DIR] [--hard-negatives]` | scan whole images with a tile model: connected "yes" windows (has-object model) or the sum of per-cell counts (how-many model); compares with annotations, saves false positives and figures |
| `colab run --gpu L4,A100 [...] -- RUN-ARGS` | the same `run` on a Colab GPU via the Colab CLI; results back in `runs/<name>/` |
| `guess NAME` | write your predictions first (time-stamped); `run --name NAME` then compares them with the results |
| `predict RUN FILE` / `--row` | use a trained model on new rows; `--explain` for a linear model's per-column push |
| `serve RUN...` / `mcp RUN...` | the model as an HTTP JSON API / an MCP server for AI assistants |
| `skill install [--user]` | the build-my-ml Claude Code skill |
| `report runs/<name>` | markdown report from a run, real numbers only |
| `bench` | the same model on cpu / mps / cuda: rows per second |
| `doctor` | python / torch / device |

Useful `run` options: `--features a,b` (only these inputs), `--feature "name = expression"` (computed input,
repeatable), `--target "a, b"` (several outputs, one head each) or `--target "name = expression"`,
`--type col:category` (override a type guess), `--drop`, `--keep` (keep a suspected leak), `--ladder all`,
`--sweep "lr=0.01,0.001 hidden=16,64"`, `--cv on|off`, `--device auto|cpu|mps|cuda`, `--val FILE` (a separate
validation file), `--limit N` (first N rows), `--balance` (weight classes by 1 / count; when the smallest class is
under 20% of train the main score is already balanced accuracy, with per-class recall); for images `--steps`, `--batch`, `--eval-every`, `--models linear,cnn` (skip rungs), `--lr-decay` (cosine learning-rate decay).

Expressions are parsed, not executed: arithmetic, comparisons, `and`/`or`/`not`, `x if cond else y`, and the
functions `log sqrt abs round min max clip bin extract contains len lower upper number text missing`.

## Roadmap

| Version | Adds | Checked against |
|---|---|---|
| v1 | CSV/TSV, type guessing, column expressions, multiple outputs, model ladder, diagnoses, parameter sweeps, reports; CPU / MPS; saved models with `predict`, `serve` (HTTP), `mcp`, Claude Code skill (1.1) | Titanic survival: with the same split and the same ten features built by expressions, it reproduces a hand-written PyTorch experiment (validation: logistic regression 76.7%, MLP-16 80.2%) |
| v2 | image columns (linear → MLP → CNN), equal-length string outputs, `--val` / `--limit`, `make captcha`, `colab run --gpu L4 / A100`, image models in predict / serve / mcp | self-generated CAPTCHAs: CNN results equal the hand-written experiment (1k / 10k / 100k images) |
| v3 | class imbalance (balanced accuracy, `--balance`), `tiles` (boxes or points → tile datasets), `count` (whole-image counting, comparison with annotations, hard negatives), `--models` | counting seals in public aerial imagery (NOAA Arctic Seals 2019) |
| v4 (in progress) | `rl`: dynamic programming vs tabular Q-learning on tic-tac-toe, exploration, self-play vs a random opponent, play in the terminal | reproduces a hand-written experiment: the same random-number order gives the same table and numbers |

## Install (development)

```bash
uv sync
uv run buildmyml doctor
uv run pytest -q
```

## License

MIT
