# AirRecover AI — Execution Log

## Phase 0: Repository Audit & Baseline Preservation
- **Verified datasets** (`data/processed/ml/modeling/`):
  - Cancellation: Q1=227,500 (2.190%), Q2=253,803 (1.806%), Q3=248,182 (2.214%); Total=729,485 (2.064%).
  - Delay classification: Q1=222,518, Q2=249,220, Q3=242,687; Total=714,425.
  - Delay regression: `DepDelayMinutes` (floored at 0.0; Q1 mean 17.32, Q2 mean 23.16, Q3 mean 27.15; max 3,403–4,352).
- **Verified baseline cancellation results**:
  - `Q1 -> Q2`: LogReg PR-AUC 0.02610, RF 0.02399, LightGBM 0.02209 (severe overfitting to `day_of_month` = 1,146 splits, Q1 PR-AUC 0.69664 -> Q2 0.02209).
  - `Q1+Q2 -> Q3`: Baseline LGBM PR-AUC 0.03937, Top-5% prec 5.23%; Enhanced LGBM PR-AUC 0.04103, Top-5% prec 4.94%.
- **Preservation policy**: All existing `reports/level_3/cancellation_model_comparison/`, `models/cancellation_classification/baselines/`, and `models/delay_classification/` artifacts are preserved untouched. New cancellation experiments write to `reports/level_3/cancellation_v2/`.
