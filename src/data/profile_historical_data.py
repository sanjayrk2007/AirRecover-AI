from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "historical"
    / "aa_flights_q1_2025.csv"
)


def main():

    df = pd.read_csv(DATA_FILE)

    print("\nAIRRECOVER AI — DELAY PROFILE")
    print("=" * 60)

    # 1. Departure delay distribution
    print("\n1. DEPARTURE DELAY DISTRIBUTION")

    print(
        df["DepDelay"]
        .quantile([0.50, 0.75, 0.90, 0.95, 0.99])
        .to_string()
    )

    # 2. Extreme departure delays
    print("\n2. TOP 10 DEPARTURE DELAYS")

    columns = [
        "FlightDate",
        "Flight_Number_Reporting_Airline",
        "Origin",
        "Dest",
        "Tail_Number",
        "DepDelay",
        "ArrDelay",
        "Cancelled",
        "Diverted",
    ]

    available = [c for c in columns if c in df.columns]

    extreme = df.nlargest(10, "DepDelay")

    print(extreme[available].to_string(index=False))

    # 3. Departure delay classification
    print("\n3. DEPARTURE DELAY CLASS BALANCE")

    if "DepDel15" in df.columns:

        counts = df["DepDel15"].value_counts(dropna=False)

        print(counts.to_string())

        print("\nClass percentages:")

        print(
            (df["DepDel15"].value_counts(normalize=True) * 100)
            .round(2)
            .to_string()
        )

    # 4. Cancellation distribution
    print("\n4. CANCELLATION DISTRIBUTION")

    print(
        df["Cancelled"]
        .value_counts(dropna=False)
        .to_string()
    )

    # 5. Monthly flight volume
    print("\n5. MONTHLY FLIGHT VOLUME")

    df["FlightDate"] = pd.to_datetime(df["FlightDate"])

    print(
        df.groupby(df["FlightDate"].dt.month)
        .size()
        .to_string()
    )

    print("\n" + "=" * 60)
    print("PROFILE COMPLETED")


if __name__ == "__main__":
    main()
