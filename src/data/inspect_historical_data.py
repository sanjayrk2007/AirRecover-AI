import zipfile
import glob
import pandas as pd

files = sorted(glob.glob("data/raw/historical/*.zip"))

for file in files:
    print("\n" + "━" * 65)
    print(f"📁 ARCHIVE: {file.split('_2025_')[-1]}")
    print("━" * 65)

    with zipfile.ZipFile(file) as archive:
        csv_file = next(
            name for name in archive.namelist()
            if name.endswith(".csv")
        )

        with archive.open(csv_file) as csv:
            df = pd.read_csv(csv, nrows=5)

    print(f"\n📊 Total columns: {len(df.columns)}")

    print("\n✈️ Important columns:")
    important = [
        "Reporting_Airline", "FlightDate",
        "Origin", "Dest",
        "CRSDepTime", "CRSArrTime",
        "DepTime", "ArrTime",
        "DepDelay", "ArrDelay",
        "Cancelled", "Diverted",
        "Tail_Number"
    ]

    for column in important:
        status = "✓ Available" if column in df.columns else "✗ Missing"
        print(f"  {column:<22} {status}")

    print("\n🔎 Sample records:")
    available = [c for c in important if c in df.columns]
    print(df[available].head(3).to_string(index=False))

    print("\n" + "━" * 65)