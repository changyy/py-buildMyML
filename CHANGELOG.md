# Changelog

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
