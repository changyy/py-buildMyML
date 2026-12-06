# Changelog

## 1.20261206.1121057 (v4: reinforcement learning)

- `rl solve tictactoe`: dynamic programming (value iteration) — every legal position (5,478), what changes in each
  sweep (positions by pieces on the board and new value), the perfect player against a random and a perfect player.
- `rl learn tictactoe --eps 0.1 [--games 100000] [--opponent self|random] [--alpha 0.5]`: tabular Q-learning with
  the same update as dynamic programming but on the positions actually played; every `--every` games the greedy
  table plays the perfect player; reports table coverage (cells tried / all position-move pairs), agreement with
  the dynamic-programming best moves, results against perfect and random players, and diagnoses (still losing,
  too little exploration, trained only against a random player, unstable). `--eps 0,0.1,0.3,0.5,1` runs each value
  and prints one comparison table. Saves `model/qtable.json`; `report.md` from the run's events.
- `rl play runs/NAME [--second]`: play the saved table in the terminal; it shows the Q value of every move it weighs.
- `count`: says how many hard-negative tiles it saved and how to add them to train; a folder with no images but
  subfolders says folders are not searched recursively.
- Image models describe inverting a light background as dark = 1 / light = 0 (the old wording was about strokes).
- The Claude Code skill's description now mentions counting objects in big photos and reinforcement learning.

## 1.20261205.1163547 (v3: big images)

- Class imbalance: when the smallest class is under 20% of train, the main score is balanced accuracy (mean of
  per-class recall; the baseline is 1 / classes), accuracy and per-class recall are printed for every step;
  `--balance` weights each class by total / (classes × count) in the loss.
- `tiles ANNOTATIONS --images DIR --out DIR --box x0,y0,x1,y1 | --point x,y`: big images + one row per object →
  small PNG tiles and `detect.csv` (has an object: tiles around each object at random offsets + tiles touching none),
  `count.csv` (grid cells with how many object centres), `crops.csv` (one crop per object with its class and size).
- `count RUN IMAGES...`: scan whole images with a tile model — a has-object model counts connected "yes" windows
  (half-tile stride), a how-many model sums per-cell predictions; `--truth` compares with annotations (count error,
  objects found, false-positive groups), `--out` writes `counts.csv`, `false_positives.csv` and figures,
  `--hard-negatives` saves the false positives as tiles + `hard_negatives.csv` for another round of training.
- `run --models linear,cnn`: only these image models (the baseline always runs).
- `run --lr-decay`: image models lower the learning rate to 0 along a cosine; a new diagnosis 分數不穩 (unstable)
  when train and val drop together at the end (a constant learning rate, not overfitting).
- `count` prints each image as it goes (also when the output goes to a file), and for a has-object model the counts,
  objects found and false-positive groups at thresholds 0.5 / 0.9 / 0.99 from the same scan.
- The imbalance check also looks at the validation rows (a separate `--val` file can have other proportions than
  train) and says so when they differ.
- Fix: `colab run --upload` of more than 10 MB failed: `colab upload` rejects requests of about 75 MB and more and
  folders that do not exist yet; big uploads now go to `/content` in 50 MB pieces and the job joins them.
- Fix: image learning curves of a regression output showed MAE as a percentage.
- Fix: "val最好" spacing in the chosen-model line.

## 1.20261205.1103111 (v2: images)

- Image columns: a column of image paths (relative to the CSV) or data URIs is typed `image`; pixels are read with
  Pillow (now a dependency), resized to the first image's size, inverted when the background is light; decoded pixels
  are cached in `~/.cache/buildmyml/images/` (`BUILDMYML_CACHE`).
- Image ladder after the baseline: linear (one weight per pixel) → MLP 512×2 → CNN (4 × 3×3 conv + BatchNorm + pool,
  dropout 0.3); mini-batches (`--steps`, `--batch`, `--eval-every`), learning curves, overfitting / not-converged
  diagnoses, images per second; the same models and sampling as the hand-written CAPTCHA experiment.
- Fixed-length string outputs (all values the same length ≤ 32, ≤ 100 characters): one classification per position;
  full-string accuracy, per-character, per-position, most common confusions. `--type col:text` to force it.
- `--val FILE` (a separate validation file) and `--limit N` (first N training rows).
- `make captcha OUT --count N --seed S`: reproducible CAPTCHA images + `labels.csv`, with label and pixel fingerprints
  (`pip install 'buildMyML[captcha]'`).
- `colab run --gpu L4,A100 [--retry-for 2h] [--make …] [--upload PATH] [--wheel auto] -- <run arguments>`: the same run
  on a Colab GPU through the Colab CLI; failed starts are retried for free, the VM is always stopped, a lost connection
  no longer leaves it running, results come back to `runs/<name>/`. Provisioning code copied from buildMyGPT.
- Saved image models: `predict` (paths relative to the CSV, `--row "image=…"`), Python, `serve`, `mcp` (paths or
  `data:image/png;base64,…`); string outputs return the string, the chance it is all right, and each position's.
- Reports: separate validation file, the device actually used, per-character accuracy and images per second.

## 1.20261205.1010405

- `run` saves the chosen model in `runs/<name>/model/` (`model.pt` + `recipe.json`: column types, expressions, train
  statistics, outputs). Chosen = best 5-fold mean (or val); within 0.5 points the simpler model wins.
- `predict RUN FILE` / `predict RUN --row "col=value, ..."`: use a trained model on new rows, the same transforms with
  train's statistics; missing columns and unseen categories are reported; scores the file when it has the answer
  (and warns when it is the training file); `--explain` for a linear model; `--json`.
- Python: `buildmyml.load(run_dir).predict(rows)`.
- `serve`: HTTP JSON API (`GET /models`, `GET /models/<name>`, `POST /models/<name>/predict`), localhost by default.
- `mcp`: MCP server over stdio with `list_models`, `describe_model`, `predict`.
- `skill install [--user]`: the build-my-ml Claude Code skill.
- **Renamed**: writing predictions before a run is now `guess NAME` (was `predict NAME`); `predict` uses a model.

## 1.20261204.1212513

- v1 (tabular): `inspect`, `run`, `predict`, `report`, `bench`.
- Type guessing with a reason per column (number / category / boolean / text / date / id), `--type` overrides.
- Column expressions for inputs and outputs (`--feature "name = expr"`), parsed with a whitelist — never executed as code.
- Model ladder: baseline → single-column rules → linear → MLP 16 → MLP 512×2 when worth it (`--ladder all` to force); several outputs get one head each; classification and regression.
- Diagnoses: data leakage (single column near-perfect, or "present → always the same answer"; dropped from inputs by default, `--keep` to override), overfitting, not converged, cannot learn, small validation set, where the errors are.
- 5-fold cross-validation below 5,000 rows, `--sweep` for parameter comparisons, predictions written before a run and checked after it.
- Known teaching datasets are recognised by sha256 (titanic3), with source and terms; the tool never downloads data.
- MPS memory capped at the recommended working set (high / low watermark 1.0 / 0.8), so a too-big job errors out instead of hanging the Mac.

## 1.20261204.1204910

- Project skeleton: `buildmyml doctor` (python / torch / device), planned commands stubbed, design in `docs/DESIGN.md`, CI and PyPI publish workflows.
