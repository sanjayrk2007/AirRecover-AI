# AirRecover-AI

Explore how an airline can respond to a departure delay. Choose a disruption, run the optimizer and inspect which flights operate, which aircraft serve them and what the plan costs.

**Local demo** · 16 synthetic flights · 4 aircraft · 1 operating day

[Quick start](#quick-start) · [Dashboard walkthrough](frontend/README.md) · [Assistant guide](docs/assistant_briefings.md) · [Research notes](#research-notes)

![A confirmed custom scenario reaches the recovery API. The synthetic schedule feeds ML scoring, weighted scenarios, MILP optimization, validation and the console.](docs/architecture.svg)

The models estimate disruption risk. A mixed-integer linear program (MILP) chooses aircraft assignments and cancellations. The backend checks constraints and independently recomputes the objective before reporting a successful plan.

## Quick start

From a macOS or Linux terminal, install the Python dependencies and check that PuLP can find CBC.

```bash
git clone https://github.com/sanjayrk2007/AirRecover-AI.git
cd AirRecover-AI
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import pulp; print(pulp.COIN_CMD().available())"
```

A solver path means CBC is available. If the check returns an empty value, install CBC and repeat the check. On Debian or Ubuntu use `sudo apt-get install coinor-cbc`. The project also tested `python -m pip install 'pulp[cbc]'` with PuLP 4.3.1.

**Terminal 1** · Start the API. [Enable local Qwen](docs/assistant_briefings.md) if you want natural-language drafting or advice.

```bash
python -m src.api.server
```

**Terminal 2** · From the repository root, serve the dashboard.

```bash
python3 -m http.server 4173 --bind 127.0.0.1 --directory frontend
```

Open the [operations console](http://127.0.0.1:4173), select **Baseline Operations** and click **Run Recovery**. Then try **Cancellation Stress**. A higher risk score can still lead to zero cancellations.

## Read a recovery plan

| Question | Where to look |
|---|---|
| Which flights deserve attention? | **Operations Overview** shows base ML scores and plan delays. |
| What did the solver decide? | **Recovery Management** shows assignments, cancellations and costs. |
| How do runs compare? | **Analytics** shows session trends and the selected cost breakdown. |
| What supports the result? | **AI Operations Assistant** shows validation and recorded facts. |

**Example from the DFW demo** · A 120-minute window with a 60-minute departure floor affected F001. All 16 flights operated. The modeled cost was **$592.57**.

| Expected delay | Excess-delay penalties | Cancellations |
|---:|---:|---:|
| $458.49 | $134.08 | $0.00 |

[Recreate this scenario](frontend/README.md#try-a-dfw-disruption) to see how the result changes with your local artifacts.

## Research notes

The historical study uses **729,485** American Airlines flight records from US BTS, January–September 2025. The operational demo scores a separate synthetic schedule. Costs illustrate the model's assumptions. Passenger connections, airport closures and live service outages are outside its scope.

| Explore | Documentation |
|---|---|
| Historical data | [Dictionary](docs/data_dictionary.md) · [Audit](docs/historical_data_audit.md) · [Exploration](reports/level_3/eda_report.md) |
| Prediction | [Models and evaluation](docs/level_3_ml_documentation.md) |
| Optimization | [Scenario methodology](docs/level_4_recovery_optimization_methodology.md) · [MILP formulation](docs/level_4_milp_formulation.md) |
| Assistant | [Evidence context](docs/level_7_assistant_backend.md) · [Benchmark](docs/level_8_llm_benchmark_specification.md) · [Integration](docs/level_9_production_llm.md) |

<details>
<summary>Historical evaluation and optional model artifacts</summary>

Q1 supplied training data, Q2 supported model selection and Q3 served as the test period after refitting on Q1 and Q2. The delay classifier targets departures at least 15 minutes late across 714,425 eligible operated flights. Cancellation modeling includes all scheduled flights.

**Q3 delay classification at the original 0.5 cutoff**

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.4720 | 0.7040 | 0.3845 | 0.8120 | 0.5219 |
| LightGBM | 0.4490 | 0.6915 | 0.3846 | 0.7979 | 0.5190 |
| Logistic Regression | 0.4312 | 0.6806 | 0.3543 | 0.8709 | 0.5037 |

The demo uses checked-in models and synthetic fixtures. Without local calibration, inference marks the 0.50 delay threshold as `provisional_unvalidated`. Without the severity table, scenarios flag `quantile_table_is_fallback`. The weak delay-minutes regression (Q3 R² ≈ 0.003) is diagnostic only.

To rebuild the optional artifacts, first process the BTS archives through cleaning, historical features and dataset preparation into `data/processed/ml/modeling/`. Then run these commands.

```bash
python -m src.ml.build_calibrated_delay_classifier
python -m src.ml.build_delay_severity_scenarios
```

</details>
