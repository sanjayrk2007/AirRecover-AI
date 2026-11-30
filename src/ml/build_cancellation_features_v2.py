from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HISTORICAL_FILE = ROOT / "data/processed/historical/staging_q1_q3/aa_flights_2025_q1_q3.csv"
MODELING_DIR = ROOT / "data/processed/ml/modeling"
OUTPUT_DIR = ROOT / "data/processed/ml/cancellation_v2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_dep_hour(series):
    vals = pd.to_numeric(series, errors="coerce")
    hrs = np.floor(vals / 100)
    hrs = hrs.where((hrs >= 0) & (hrs <= 24), np.nan)
    return hrs.where(hrs != 24, 0)


def compute_rolling_group_stats(df, group_cols, prefix, windows, date_index, include_delay=True):
    df = df.copy()
    df["is_operated"] = (df["Cancelled"] == 0).astype(int)
    df["is_delayed_op"] = ((df["Cancelled"] == 0) & (df["DepDelay"].fillna(0) >= 15)).astype(int)

    daily = (
        df.groupby(group_cols + ["FlightDate"], as_index=False)
        .agg(
            sched=("Cancelled", "size"),
            canc=("Cancelled", "sum"),
            op=("is_operated", "sum"),
            delayed=("is_delayed_op", "sum"),
        )
    )

    results = []
    for key, group in daily.groupby(group_cols, sort=False):
        if not isinstance(key, tuple):
            key = (key,)

        idx = group.set_index("FlightDate").reindex(date_index)
        sched = idx["sched"].fillna(0)
        canc = idx["canc"].fillna(0)
        op = idx["op"].fillna(0)
        delayed = idx["delayed"].fillna(0)

        feats = pd.DataFrame(index=date_index)
        feats["FlightDate"] = date_index

        for w in windows:
            past_sched = sched.shift(1).rolling(window=w, min_periods=1).sum()
            past_canc = canc.shift(1).rolling(window=w, min_periods=1).sum()
            valid_sched = past_sched.where(past_sched > 0)

            feats[f"{prefix}_sched_flights_{w}d"] = past_sched
            feats[f"{prefix}_cancelled_{w}d"] = past_canc
            feats[f"{prefix}_cancel_rate_{w}d"] = past_canc / valid_sched

            if include_delay:
                past_op = op.shift(1).rolling(window=w, min_periods=1).sum()
                past_del = delayed.shift(1).rolling(window=w, min_periods=1).sum()
                valid_op = past_op.where(past_op > 0)
                feats[f"{prefix}_delay_rate_{w}d"] = past_del / valid_op

        for col, val in zip(group_cols, key):
            feats[col] = val

        results.append(feats.reset_index(drop=True))

    return pd.concat(results, ignore_index=True)


def main():
    print("=" * 65)
    print("AIRRECOVER AI — CANCELLATION FEATURES V2 (SHORT-HORIZON & COUNTS)")
    print("=" * 65)

    # Note: Tail_Number is intentionally excluded because BTS does not provide
    # assignment timestamps or guarantee pre-departure availability for cancelled flights.
    hist = pd.read_csv(
        HISTORICAL_FILE,
        usecols=["FlightDate", "Origin", "Dest", "CRSDepTime", "Cancelled", "DepDelay"],
    )
    hist["FlightDate"] = pd.to_datetime(hist["FlightDate"], errors="coerce").dt.normalize()
    hist["Cancelled"] = pd.to_numeric(hist["Cancelled"], errors="coerce").astype(int)
    hist["DepDelay"] = pd.to_numeric(hist["DepDelay"], errors="coerce")
    hist["Origin"] = hist["Origin"].astype(str).str.strip()
    hist["Dest"] = hist["Dest"].astype(str).str.strip()
    hist["dep_hour"] = parse_dep_hour(hist["CRSDepTime"])

    date_index = pd.date_range(hist["FlightDate"].min(), hist["FlightDate"].max(), freq="D")

    print("Computing origin rolling stats (1d, 3d, 7d, 28d)...")
    origin_feats = compute_rolling_group_stats(
        hist, ["Origin"], "origin", windows=(1, 3, 7, 28), date_index=date_index, include_delay=True
    )
    # 7d/28d origin delay rates already exist in cancellation_{q}_2025.csv
    origin_feats = origin_feats.drop(columns=["origin_delay_rate_7d", "origin_delay_rate_28d"])

    print("Computing dest rolling stats (7d)...")
    dest_feats = compute_rolling_group_stats(
        hist, ["Dest"], "dest", windows=(7,), date_index=date_index, include_delay=True
    )

    print("Computing route rolling stats (7d, 28d)...")
    route_feats = compute_rolling_group_stats(
        hist, ["Origin", "Dest"], "route", windows=(7, 28), date_index=date_index, include_delay=False
    )

    print("Computing published schedule congestion (Origin-day and Origin-day-hour)...")
    day_cong = (
        hist.groupby(["Origin", "FlightDate"], as_index=False)
        .agg(origin_sched_flights_day=("Cancelled", "size"))
    )
    hour_cong = (
        hist.groupby(["Origin", "FlightDate", "dep_hour"], as_index=False)
        .agg(origin_sched_flights_hour=("Cancelled", "size"))
    )

    for q in ("q1", "q2", "q3"):
        df = pd.read_csv(MODELING_DIR / f"cancellation_{q}_2025.csv")
        df["FlightDate"] = pd.to_datetime(df["FlightDate"]).dt.normalize()
        df["Origin"] = df["Origin"].astype(str).str.strip()
        df["Dest"] = df["Dest"].astype(str).str.strip()
        df["dep_hour"] = parse_dep_hour(df["CRSDepTime"])

        n0 = len(df)
        df = df.merge(origin_feats, on=["Origin", "FlightDate"], how="left", validate="many_to_one")
        df = df.merge(dest_feats, on=["Dest", "FlightDate"], how="left", validate="many_to_one")
        df = df.merge(route_feats, on=["Origin", "Dest", "FlightDate"], how="left", validate="many_to_one")
        df = df.merge(day_cong, on=["Origin", "FlightDate"], how="left", validate="many_to_one")
        df = df.merge(hour_cong, on=["Origin", "FlightDate", "dep_hour"], how="left", validate="many_to_one")

        if len(df) != n0:
            raise ValueError(f"{q}: Row count changed during merge ({n0} -> {len(df)})")

        # Explicit missing-history indicators
        df["origin_has_history_7d"] = (df["origin_sched_flights_7d"].fillna(0) > 0).astype(int)
        df["route_has_history_7d"] = (df["route_sched_flights_7d"].fillna(0) > 0).astype(int)
        df["dest_has_history_7d"] = (df["dest_sched_flights_7d"].fillna(0) > 0).astype(int)

        out_path = OUTPUT_DIR / f"cancellation_{q}_v2.csv"
        df.to_csv(out_path, index=False)
        print(f"Saved {q.upper()}: {len(df):,} rows -> {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
