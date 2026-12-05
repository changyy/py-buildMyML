---
name: build-my-ml
description: Learn machine learning step by step on a CSV/TSV with the `buildmyml` CLI — inspect columns and leakage, write predictions first, climb baseline → rules → linear → MLP (→ CNN for an image column) with diagnoses, then use the saved model (predict, HTTP API, MCP). Also counts small objects in big photos (tiles → count, e.g. seals in aerial images) and teaches reinforcement learning on a small game (dynamic programming vs Q-learning, `rl solve / learn / play`). Use when someone wants to learn ML on their own table or images (e.g. a CAPTCHA reader, counting animals in aerial photos), asks how reinforcement learning or Q-learning works, asks why a model scores what it does, wants to try computed columns or parameter sweeps, run on a Colab GPU, or call a trained buildMyML model from code or an assistant.
---

# buildMyML: learning machine learning on your own table

The point is understanding, not the best score. Every `buildmyml` step prints what it did, why, what the result
means and what it tries next; read that output with the user and explain it. Answer "why" before "how".

## The loop

1. **Get the data yourself.** buildMyML never downloads data. Tell the user where a public dataset comes from and
   its terms, and give a `curl -L -o file.csv <url>` line. Known teaching files are recognised by sha256.
2. **Look first:** `buildmyml inspect FILE --target COL`. Go through the type of each column and the reason,
   missing values, and the single-column rules. A column that alone scores ~95%+ or whose presence fixes the answer
   is usually a leak (known only after the fact). `run` drops suspected leaks unless `--keep`.
3. **Predict before running:** `buildmyml guess NAME` writes `runs/NAME/predictions.md` (time-stamped). Ask the
   user to fill in their guesses first; `run --name NAME` then compares guesses with results. Wrong guesses are
   where the learning is.
4. **Run:** `buildmyml run FILE --target COL [--type col:category] [--drop a,b] [--feature "name = expr"] --name NAME`
   - baseline → single-column rules → linear model → MLP 16 → (if it helps and does not overfit) MLP 512×2
   - imbalanced classes (smallest < 20%): the score is balanced accuracy; quote per-class recall, and try `--balance`
   - small data (< 5,000 rows) also gets 5-fold cross-validation: quote the mean and range, not one val number
   - diagnoses to explain when they appear: 資料洩漏 (leak), 過擬合 (overfitting), 學不起來 (not learning),
     還沒收斂 (not converged), 驗證集小 (small validation set)
   - `--sweep "lr=0.01,0.001 hidden=16,64"` changes one setting at a time on the same split
5. **Use the model:** the chosen model (best 5-fold mean, or the simpler one when within 0.5 points) is saved in
   `runs/NAME/model/` (`model.pt` + `recipe.json`: types, expressions, train statistics).
   - `buildmyml predict runs/NAME new.csv` → `new_predicted.csv`; if the file has the answer column it also scores
     it (and warns when it is the training file itself: that score is inflated)
   - `buildmyml predict runs/NAME --row "sex=female, age=8, pclass=3" --explain` → one row, and for a linear model
     how far each input pushed it
   - Python: `import buildmyml; buildmyml.load("runs/NAME").predict([{"sex": "female", "age": 8}])`

## Images (v2): a column of image paths

A table whose column holds image file paths (relative to the CSV) becomes an image task; a fixed-length string
output (e.g. a 4-character CAPTCHA) is predicted one position at a time.

- Own data, reproducible: `buildmyml make captcha train --count 100000 --seed 1` and
  `buildmyml make captcha val --count 2000 --seed 2` (needs `pip install captcha`); it prints fingerprints for the
  answers and the pixels separately — the same answers with different pixels means the same random draws rendered
  differently (fonts / Pillow on another machine)
- `buildmyml run train/labels.csv --target text --val val/labels.csv --limit 10000 --steps 7800`
  - ladder: baseline → linear (one weight per pixel) → MLP 512×2 → CNN; mini-batches with a learning curve every
    `--eval-every` steps; scores are full-string accuracy, plus per-character, per-position and the most common confusions
  - explain why the CNN wins with fewer parameters (shared 3×3 filters: a stroke is the same wherever it is), why
    1k images overfit (train 100%, val far lower), why more images help
  - a few-valued short code is guessed as category; `--type col:text` makes it per-position
- `buildmyml predict runs/NAME --row "image=val/images/000000.png"` → the string, the chance it is all right, each
  position's probability; the API and MCP also take `data:image/png;base64,…`
- GPU on Colab from the terminal (needs the Colab CLI and compute units; ask before spending them):
  `buildmyml colab run --gpu L4,A100 --retry-for 2h --make "captcha train --count 100000 --seed 1" --make "captcha val --count 2000 --seed 2" -- train/labels.csv --target text --val val/labels.csv`
  - everything for `run` goes after `--`; `--dry-run` writes the job only; failed GPU starts cost nothing; the VM is
    always stopped; results come back to `runs/NAME/`

## Big images with many small objects (v3: aerial counting)

- `buildmyml tiles objects.csv --images photos --out tiles --box x0,y0,x1,y1 --class-col kind --size 128 --count-size 256 --crop 64`
  - one annotation row per object; empty coordinates = an image with none; objects belong to the tile holding their centre
  - then `buildmyml run tiles/detect.csv --target has_object --drop source` (or `count.csv --target count`,
    `crops.csv --target class`); `--models linear,cnn` skips rungs on big tile sets
  - split train / val by source image or by flight / day when neighbouring photos overlap; a random split leaks
- `buildmyml count runs/NAME photos/ --truth objects.csv --box x0,y0,x1,y1 --out counted [--hard-negatives]`
  - explain that a 98% tile score on balanced tiles can still overcount whole photos many times: empty windows
    outnumber objects by hundreds; quote the count error, objects found and false-positive groups per photo
  - false positives may be unlabelled objects when annotations are incomplete: look at `false_positives.csv` before
    calling them errors; `--hard-negatives` adds them to train for another round

## Reinforcement learning on a small game (v4)

- `buildmyml rl solve tictactoe` first: dynamic programming gives the exact table, so everything learned later can be
  checked against it. Point out why it settles in so few sweeps (draws start right at 0)
- `buildmyml rl learn tictactoe --eps 0,0.1,0.3,0.5,1` (self-play), then `--opponent random`; ask for predictions
  first (how many games until it stops losing, does more random play help or hurt?)
- read the coverage line (cells tried / all) and the per-side results: losing as the second player with a low ε is
  missing exploration — in self-play the agent cannot learn that a move is bad when it never punishes it itself
- `buildmyml rl play runs/NAME` to play it; it prints the Q value of every move it considers
- Q-learning is off-policy: the target is the best next value, so even all-random practice learns the best moves on a
  game this small; say that this does not scale (Go) — that is where ε schedules and neural networks (DQN) come in

## Expressions (`--feature`, `--target "name = expr"`)

Parsed, never executed: arithmetic, comparisons, `and`/`or`/`not`, `x if cond else y`, and `log sqrt abs round min
max clip bin extract contains len lower upper number text missing`. Examples:
`title = extract(name, '(Mr|Mrs|Miss|Master)\.')`, `family = sibsp + parch + 1`, `log_fare = log(fare + 1)`.

## Serving a model to other programs

- HTTP JSON API (localhost by default, no authentication): `buildmyml serve runs/NAME [runs/OTHER ...] --port 8000`
  - `GET /models`, `GET /models/NAME`, `POST /models/NAME/predict` with `{"rows": [{...}], "explain": false}`
- MCP server for AI assistants (stdio): `buildmyml mcp runs/NAME [...]`, tools `list_models`, `describe_model`,
  `predict`. Claude Code: `claude mcp add buildmyml -- buildmyml mcp /abs/path/runs/NAME`

## Rules when writing about results

- Numbers come from real runs only (`runs/NAME/events.jsonl`, `report.md`); never invent or round them up.
- Validation sets of a few hundred rows move ±1 point per few rows: compare 5-fold means.
- Say which device ran it (`--device auto` picks CPU for small tables on purpose; `buildmyml bench` shows why).
