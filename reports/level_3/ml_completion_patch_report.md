# Level 3 ML Completion — Patch Report

Scope: Level 3 (Machine Learning) subsystem only. The Level 4
Operations Research / recovery-optimization subsystem
(`src/optimization/`) was **not modified** — see Section 11.

Patch file: `patches/level_3_ml_completion.patch`

---

## 1. Summary of current ML implementation (as inspected)

| Component | Script(s) | Target | Status before this patch |
|---|---|---|---|
| Binary delay classification | `train_delay_classifier.py`, `train_delay_classifier_advanced.py` | `DepDel15` | Deployed artifact trained on Q1+Q2, selected by Q2 PR-AUC, evaluated on Q3. **No feature_schema.json / metadata file existed at all.** |
| Delay-probability calibration | `calibrate_delay_classifier.py`, `analyze_calibrated_thresholds.py` | n/a | Experiment only. Calibrated a *different* model than the deployed one and never saved an artifact or wired a threshold into `inference.py`. |
| Delay severity (5-class) | — | — | **No implementation exists anywhere in the repository.** See Section 2.1. |
| Delay regression | `train_delay_regressor.py` | `DepDelayMinutes` | Deployed; weak (Q3 R² ≈ 0.003, confirmed). Has `feature_schema.json` but with no training/validation periods, seed, or library versions. |
| Cancellation prediction (v1 baseline + v2) | `train_cancellation_classifier.py`, `build_cancellation_features_v2.py`, `evaluate_cancellation_v2_features.py` | `Cancelled` | Deployed v2 model; feature/model selection via chronological CV folds inside Q1+Q2, single Q3 retrospective snapshot. Inspected in detail — found leakage-safe. |
| Unified inference | `inference.py` (`DisruptionPredictor`) | — | Combined all of the above; mixed the weak regression estimate into the same risk-level rule as the classifier probability, using hardcoded, unexplained thresholds (0.60 / 0.35 / 45.0 / 20.0 minutes). |
| Tests | `tests/test_airrecover.py` | — | 4 tests; one of them **fails on a true fresh clone** (confirmed by running `pytest` immediately after `git clone`). |

---

## 2. Findings from repository inspection

### 2.1 Severity classification does not exist (CRITICAL — scope mismatch)

The task brief assumes a deployed 5-class delay-severity classifier
with a "sampling-intensity experiment" that miscalculated loss-class
factors from resampled rather than original labels. A repository-wide
search (`grep -ril severity`, `grep -ril sampling`, directory listings
of `src/ml/`, `models/`, `reports/level_3/`) found:

- No `train_delay_severity*.py` or equivalent script.
- No 5-class model artifact under `models/`.
- No sampling-intensity experiment report under `reports/level_3/`.
- `inference.py` derives `delay_severity_minutes` directly from the
  **regression** model, not a classifier.

**Severity: Critical (blocks Phase A as specified).** This is not a
bug to fix — it is a feature that was never built. Per the task's own
instruction ("do not assume a previously described implementation
still exists"), I did not fabricate a sampling-intensity fix for code
that doesn't exist. Implementing a 5-class severity classifier from
scratch is new model-development work, not a "completion" patch, and
is out of scope for this patch. **This needs an explicit decision from
the team** on whether/when to build it.

### 2.2 Calibration is disconnected from the deployed model (High)

`calibrate_delay_classifier.py`:
- Trains its own Random Forest on only the first 80% of Q1 (`fit_mask`),
  calibrates on the remaining 20% of Q1.
- This is **not** the deployed model: `train_delay_classifier.py`
  trains the deployed `best_delay_classifier.joblib` on **Q1+Q2
  combined**, selected by **Q2** PR-AUC.
- The calibration script **never calls `joblib.dump`** — no calibrated
  artifact is ever saved.

`analyze_calibrated_thresholds.py` then searches for an F1-optimal
threshold using `calibrated_q2_predictions.csv`, which was produced by
the above *disconnected* experiment. That threshold is never read by
`inference.py`.

Meanwhile, `inference.py`'s `_derive_risk_level` hardcoded
`delay_prob >= 0.60` / `>= 0.35` directly in the function body with no
comment, test, or report tying those numbers to any validation data.

**Severity: High.** The deployed model is effectively uncalibrated and
its "threshold" is an unexplained magic number, not a validated
operating point.

### 2.3 Regression mixed into risk-level derivation (High)

`_derive_risk_level(delay_prob, severity_min)` returned `HIGH` if
`delay_prob >= 0.60 OR severity_min >= 45.0`, mixing a discriminative
classifier probability with a near-noise regression estimate
(confirmed Q3 retrospective R² ≈ 0.0027, Q2 validation R² ≈ 0.011 —
both essentially at the level of predicting the mean) in a single
boolean-OR rule. Because of the `OR`, a single bad regression
prediction could independently force `risk_level = HIGH` regardless of
how confident (or not) the classifier was.

**Severity: High.** This directly contradicts Phase C/E requirements
("do not mix raw classifier probabilities and regression estimates in
a single risk-level rule").

### 2.4 No metadata for the deployed delay classifier (Medium)

`models/delay_classification/` had only the `.joblib` file — no
`feature_schema.json`, unlike `delay_regression/` and
`cancellation_classification/`, which have schemas (though even those
lacked training/validation/evaluation periods, seeds, and library
versions).

### 2.5 Test suite fails on a genuine fresh clone (High — reproducibility)

`data/processed/` is gitignored (`.gitignore` line "Raw and generated
datasets" → `data/processed/`). `test_unified_inference_validation_and_prediction`
read `data/processed/ml/cancellation_v2/cancellation_q3_v2.csv` as its
only input fixture. **Confirmed by actually running `pytest` on this
fresh `git clone`:**

```
FAILED tests/test_airrecover.py::test_unified_inference_validation_and_prediction
E   FileNotFoundError: [Errno 2] No such file or directory:
    'data/processed/ml/cancellation_v2/cancellation_q3_v2.csv'
1 failed, 3 passed in 2.45s
```

**Severity: High.** A clean checkout cannot pass its own test suite
without first regenerating gitignored derived data, which the fresh-clone
testing requirement (Phase G.6) explicitly calls out.

### 2.6 Things found to be correct and left unchanged

- **Rolling/history features** (`build_cancellation_history_features.py`,
  `build_cancellation_features_v2.py`): use `.shift(1).rolling(...)`
  throughout — verified leakage-safe, and this is explicitly covered by
  the existing test `test_no_future_leakage_in_rolling_features`.
- **Bayesian smoothing** (`evaluate_cancellation_v2_features.py`,
  `inference.py`): the smoothing prior is computed from the training
  fold only (`prior = float(tr[TARGET].mean())` inside `run_fold`, and
  from Q1+Q2 only for the final fit) — not leaked from validation/test.
- **Cancellation model/feature-set selection**: chosen via 4
  chronological monthly CV folds entirely inside Q1+Q2
  (`"Jan-Feb -> Mar"` … `"Jan-May -> Jun"`); Q3 is used only once, for
  the final retrospective snapshot. This already satisfies "avoid
  selecting a model based on Q3."
- **Delay regression model selection**: chosen by Q2 RMSE, evaluated
  once on Q3 — already correct.
- **`origin_sched_flights_day` / `origin_sched_flights_hour`** (v2
  cancellation features): computed from the published schedule (flight
  counts, not outcomes), so same-day values are legitimately knowable
  ahead of departure — not a leakage bug, despite not using `.shift()`.

No changes were made to any of the above.

---

## 3. Changes included in the patch

1. **`src/utils/artifact_metadata.py` (new)** — shared helper that
   reports only measured/caller-supplied values (installed library
   versions, git commit, caller-supplied periods/seed/metrics). Never
   fabricates a value for historical artifacts.
2. **`src/ml/build_calibrated_delay_classifier.py` (new)** — trains the
   same classifier family as the deployed model on the chronologically-
   earliest ~85% of Q1+Q2, calibrates (sigmoid/isotonic/raw, selected by
   Brier score) and selects an F1-maximizing threshold on the
   chronologically-latest ~15% of Q1+Q2 (never fit on), evaluates once
   on Q3 retrospectively, and saves a real deployable artifact +
   metadata.
3. **`src/ml/inference.py` (modified)** — loads the calibrated artifact
   when present and uses its validated threshold
   (`delay_threshold_source = "q1q2_holdout_validated"`); falls back to
   the uncalibrated model with an explicit, warned
   `"provisional_unvalidated"` threshold otherwise. `risk_level` is now
   derived only from `delay_probability` vs `delay_threshold`; the
   regression estimate is still returned (`delay_severity_minutes`) but
   is explicitly excluded from risk derivation and flagged in
   `warnings`. Adds `delay_prediction`, `delay_threshold`,
   `delay_threshold_source`, `calibrated` to the output contract.
4. **`src/ml/train_delay_classifier.py` (modified)** — now writes
   `models/delay_classification/feature_schema.json` with full
   metadata (previously none existed).
5. **`src/ml/train_delay_regressor.py` (modified)** — enriches its
   existing schema with metadata, including an explicit reliability
   warning carried into the artifact itself (not just a report).
6. **`src/ml/evaluate_cancellation_v2_features.py` (modified)** —
   enriches its existing schema with metadata. No change to the
   (already-correct) selection logic.
7. **`src/ml/calibrate_delay_classifier.py`,
   `src/ml/analyze_calibrated_thresholds.py` (modified, comments only)**
   — header notes explaining these are retained historical experiments
   disconnected from deployment, pointing to
   `build_calibrated_delay_classifier.py` for the real artifact. No
   logic changed; existing reports are preserved.
8. **`tests/fixtures/sample_flights.csv` (new)** — small, synthetic,
   checked-in fixture covering every feature `DisruptionPredictor`
   requires, replacing a dependency on gitignored real data.
9. **`tests/test_airrecover.py` (modified)** — the inference test now
   reads the fixture instead of a gitignored path. Two new tests added:
   `test_risk_level_excludes_regression_output` (forces an extreme
   regression output and asserts `risk_level` is unchanged) and
   `test_delay_threshold_fallback_is_labeled_provisional` (asserts the
   fallback threshold is explicit and warned, not silent).
10. **`docs/level_3_ml_documentation.md` (modified)** — new Section 12
    documenting current status, the calibration fix, the inference
    contract, and known gaps (including the absent severity model),
    correcting stale claims in the original Sections 9–10.
11. **`reports/level_3/ml_completion_patch_report.md` (new)** — this
    file.

---

## 4. Files intentionally left unchanged, and why

- `src/ml/build_cancellation_history_features.py`,
  `build_cancellation_features_v2.py`,
  `train_cancellation_classifier.py` (v1 baseline) — inspected, found
  leakage-safe / correctly scoped; v1 baseline is historical comparison
  for v2, not deployed.
- `src/ml/train_delay_classifier_advanced.py`, `tune_lightgbm.py`,
  `analyze_delay_errors.py`, `analyze_cancellation_*.py`,
  `diagnose_cancellation_baselines.py`, `eda.py`,
  `prepare_ml_datasets.py`, `prepare_cancellation_dataset.py`,
  `test_cancellation_month_features.py`,
  `train_cancellation_history_ablation.py`,
  `evaluate_cancellation_ablation_cv.py`,
  `evaluate_cancellation_history_q3.py` — exploratory/diagnostic
  scripts or already-correct historical ablations; no defect found that
  the task's requirements call for fixing, and rewriting working
  exploratory code without a concrete reason is explicitly out of
  scope.
- `src/optimization/*` — explicitly out of scope (Level 4 OR layer);
  not touched. `optimize_recovery.py` and `run_ml_to_recovery_demo.py`
  consume `delay_probability` and `delay_severity_minutes` from
  `predict_batch`, both of which are still returned with the same
  meaning as before, so no interface break.
- No existing model artifacts were deleted or overwritten by this
  patch. `train_delay_classifier.py` and `train_delay_regressor.py`
  still write to the same `best_*.joblib` paths they always did — that
  behavior is unchanged; only their saved metadata is enriched. The new
  calibrated artifact is saved to a **new** path
  (`calibrated_delay_classifier.joblib`) so the existing uncalibrated
  artifact is preserved as the fallback.
- No existing report CSVs/JSONs were deleted.

---

## 5. Experiments that must be rerun after applying the patch

1. `python -m src.ml.train_delay_classifier` — to regenerate
   `best_delay_classifier.joblib` with the new
   `models/delay_classification/feature_schema.json` metadata file
   (the model itself is unchanged; only metadata is newly written).
2. `python -m src.ml.build_calibrated_delay_classifier` — **required**
   to produce `models/delay_classification/calibrated_delay_classifier.joblib`
   and `calibrated_feature_schema.json`. Until this is run in a given
   environment, `inference.py` will correctly fall back to the
   uncalibrated model with the labeled provisional threshold — this is
   intentional, not a bug, but it means the "real" calibrated behavior
   has not yet been exercised end-to-end against the full dataset in
   this review (no raw BTS data was available in this sandbox; see
   Section 10).
3. `python -m src.ml.train_delay_regressor` and
   `python -m src.ml.evaluate_cancellation_v2_features` — to regenerate
   their artifacts with enriched metadata (models unchanged; only
   metadata newly written).

None of these reruns change model training logic or hyperparameters —
only metadata is added and the new calibration script is introduced.

---

## 6. Commands required to apply the patch

```bash
cd AirRecover-AI
git apply --check patches/level_3_ml_completion.patch   # dry run
git apply patches/level_3_ml_completion.patch
```

## 7. Commands required to validate the changes

```bash
# Install test/runtime deps if not already present
pip install --break-system-packages pytest scikit-learn lightgbm pandas numpy joblib

# Run the full test suite (uses the new synthetic fixture; no data
# regeneration required)
python -m pytest tests/ -q

# Rebuild metadata-enriched artifacts and the calibrated classifier
# (requires the raw/processed BTS data pipeline to have been run first
# -- data/processed/ml/modeling/*.csv must exist)
python -m src.ml.train_delay_classifier
python -m src.ml.build_calibrated_delay_classifier
python -m src.ml.train_delay_regressor
python -m src.ml.evaluate_cancellation_v2_features
```

Confirmed in this review: `python -m pytest tests/ -q` passes 6/6 on a
genuinely fresh clone with the patch applied (previously 1 of 4 tests
failed, and the two new tests did not exist).

---

## 8. Remaining limitations

1. **No 5-class severity classifier exists** (Section 2.1) — delay
   magnitude is only available via the weak regression. This is the
   single largest gap relative to the task brief and needs a scoping
   decision, not a patch.
2. The delay regression model has not been shown to add value over
   predicting the mean (Q3 R² ≈ 0.003). It remains in the artifact set
   for visibility but should not be treated as an operational delay-
   minutes forecast.
3. The cancellation model remains low-confidence by design (PR-AUC
   ≈ 0.025–0.045 on schedule+history features alone); this patch did
   not attempt to improve its discrimination, only its metadata.
4. The calibrated delay classifier could not be trained end-to-end in
   this review environment because the raw/processed BTS CSVs are
   gitignored and were not present in the sandbox used to build this
   patch (only `data/processed/historical/` existed; `data/processed/ml/`
   did not). The calibration script's logic was verified by: (a)
   syntax/compile checks, (b) exercising `inference.py`'s loading and
   threshold-selection code paths against a temporary stand-in artifact
   (built and then removed, not included in the patch), and (c) mirroring
   the exact preprocessing/hyperparameters already proven to work in
   `train_delay_classifier.py` and `calibrate_delay_classifier.py`. It
   has **not** been run against the real Q1-Q3 datasets — that is listed
   as a required rerun in Section 5.
5. `train_delay_classifier.py`'s model-family selection logic itself
   (comparing dummy/logreg/tree/RF/HGB by Q2 PR-AUC) was not changed —
   only its saved metadata. If the team wants calibration to consider
   model families beyond Random Forest, that would be a further
   extension of `build_calibrated_delay_classifier.py`.
6. Large trained model binaries (`*.joblib`, up to ~48MB) are currently
   tracked directly in git despite `models/` appearing in `.gitignore`
   (they were evidently force-added before the ignore rule existed).
   This patch does not change that, since removing tracked history is
   outside a forward-only patch's scope, but it is worth the team's
   attention for repo hygiene.

---

## 9. Patch validation performed

- `git apply --check` run against a pristine clone of the repository
  at the commit this patch was generated from — applies cleanly, no
  conflicts.
- Every file referenced in the patch exists in the pre-patch tree
  (modifications) or is intentionally new (additions); none are
  deletions.
- Patch touches only files under `src/ml/`, `src/utils/`, `tests/`,
  `docs/`, and `reports/level_3/` (new report) — no files under
  `src/optimization/` are included.
- `python -m pytest tests/ -q` passes (6/6) against the patched tree.
- No binary model artifacts (`*.joblib`) or large datasets are included
  in the patch.
- No secrets or machine-specific absolute paths are present (`ROOT` is
  always computed via `Path(__file__).resolve().parents[2]`).

---

## 10. Confirmation: Level 4 OR implementation was not modified

No file under `src/optimization/` appears in the patch. The two
consumers of ML output in that directory
(`optimize_recovery.py`, `run_ml_to_recovery_demo.py`) were inspected
and continue to read `delay_probability` and `delay_severity_minutes`
from `predict_batch`'s output, both of which are still present with
the same semantics as before this patch (additive fields were appended
to the output dict; no field was removed or renamed). No OR algorithm,
synthetic network, recovery-action logic, or Level 4 code was touched.
