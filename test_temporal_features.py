import pandas as pd
import numpy as np

raw_path = "data/processed/historical/staging_q1_q3/aa_flights_2025_q1_q3.csv"
advanced_path = "data/processed/ml/advanced/aa_advanced_q3_2025.csv"

raw = pd.read_csv(
    raw_path,
    usecols=[
        "FlightDate", "Origin", "Dest",
        "DepDelay", "DepDelayMinutes", "Cancelled"
    ]
)

raw["FlightDate"] = pd.to_datetime(raw["FlightDate"])

for col in ["DepDelay", "DepDelayMinutes", "Cancelled"]:
    raw[col] = pd.to_numeric(raw[col], errors="coerce")

raw = raw[
    (raw["Cancelled"] == 0)
    & raw["DepDelay"].notna()
    & raw["DepDelayMinutes"].notna()
].copy()

advanced = pd.read_csv(advanced_path)
advanced["FlightDate"] = pd.to_datetime(advanced["FlightDate"])

samples = (
    advanced[["FlightDate", "Origin", "Dest"]]
    .drop_duplicates()
)

samples = samples.iloc[
    [0, len(samples) // 2, len(samples) - 1]
]

for _, sample in samples.iterrows():

    date = sample["FlightDate"]
    origin = sample["Origin"]
    dest = sample["Dest"]

    row = advanced[
        (advanced["FlightDate"] == date)
        & (advanced["Origin"] == origin)
        & (advanced["Dest"] == dest)
    ].iloc[0]

    print(f"\n{date.date()} | {origin} -> {dest}")

    for window in [7, 28]:

        start = date - pd.Timedelta(days=window)

        previous = raw[
            (raw["FlightDate"] >= start)
            & (raw["FlightDate"] < date)
        ]

        histories = {
            "origin": previous[previous["Origin"] == origin],
            "route": previous[
                (previous["Origin"] == origin)
                & (previous["Dest"] == dest)
            ]
        }

        for name, history in histories.items():

            expected = [
                len(history),
                (history["DepDelay"] >= 15).mean()
                if len(history) else np.nan,
                history["DepDelayMinutes"].mean()
                if len(history) else np.nan
            ]

            actual = [
                row[f"{name}_flights_{window}d"],
                row[f"{name}_delay_rate_{window}d"],
                row[f"{name}_avg_dep_delay_{window}d"]
            ]

            assert np.allclose(
                expected, actual, equal_nan=True, atol=1e-6
            ), f"FAILED: {date.date()} {origin}-{dest} {name} {window}d"

            print(
                f"{name:6} {window:2}d | "
                f"Flights: {actual[0]:.0f} | "
                f"Delay rate: {actual[1]:.4f} | "
                f"Average delay: {actual[2]:.2f}"
            )

print("\nPASSED: All selected samples match independently reconstructed history.")
