from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "data/raw/waterconsumption_rawdata.csv"
)

df = pd.read_csv(
    DATA_PATH,
    sep=None,
    engine="python"
)

df.columns = df.columns.str.strip()

print("\nDATASET SHAPE")
print(df.shape)

print("\nCOLUMN NAMES")
print(df.columns.tolist())

print("\nFIRST FIVE ROWS")
print(df.head())

print("\nDATA TYPES")
print(df.dtypes)

print("\nMISSING VALUES")
print(df.isna().sum())

print("\nDUPLICATE ROWS")
print(df.duplicated().sum())

print("\nSUMMARY STATISTICS")
print(df.describe(include="all"))

expected = {
    "Date", "Time", "Consumption",
    "Temperature", "Rain", "Sun"
}

assert expected.issubset(df.columns), (
    "Unexpected dataset columns. Inspect the CSV."
)

print("\nDataset structure verified.")