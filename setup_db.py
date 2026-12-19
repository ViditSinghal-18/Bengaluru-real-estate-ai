import sqlite3
import numpy as np
import pandas as pd

DB_PATH = "bengaluru_real_estate.db"

# 1. Load & clean the Bengaluru dataset (same rules as train_bengaluru.py)
df = pd.read_csv("Bengaluru_House_Data.csv")
df = df[["location", "size", "total_sqft", "bath", "balcony", "price"]].copy()
df = df.dropna(subset=["location", "size", "total_sqft", "price"])

df["bhk"] = df["size"].apply(lambda x: int(str(x).split(" ")[0]))


def parse_sqft(val):
    text = str(val).strip()
    if "-" in text:
        parts = text.split("-")
        try:
            return (float(parts[0]) + float(parts[1])) / 2.0
        except ValueError:
            return np.nan
    try:
        return float(text)
    except ValueError:
        return np.nan


df["total_sqft"] = df["total_sqft"].apply(parse_sqft)
df = df.dropna(subset=["total_sqft"])

df["location"] = df["location"].astype(str).str.strip()
loc_counts = df["location"].value_counts()
rare_locations = loc_counts[loc_counts < 10].index
df["location"] = df["location"].apply(lambda x: "Other" if x in rare_locations else x)

df = df[df["total_sqft"] / df["bhk"] >= 300]
df = df[df["bath"].isna() | (df["bath"] <= df["bhk"] + 2)]
df["bath"] = df["bath"].fillna(df["bhk"]).astype(int)
df["balcony"] = df["balcony"].fillna(1).astype(int)
df["price_per_sqft"] = ((df["price"] * 100_000) / df["total_sqft"]).round(2)


def remove_pps_outliers(frame):
    cleaned = []
    for _, group in frame.groupby("location"):
        mean = group["price_per_sqft"].mean()
        std = group["price_per_sqft"].std()
        if np.isnan(std) or std == 0:
            cleaned.append(group)
        else:
            cleaned.append(
                group[
                    (group["price_per_sqft"] >= mean - std)
                    & (group["price_per_sqft"] <= mean + std)
                ]
            )
    return pd.concat(cleaned, ignore_index=True)


df = remove_pps_outliers(df)
df = df.rename(columns={"price": "price_lakhs"})
df = df[["location", "total_sqft", "bhk", "bath", "balcony", "price_lakhs", "price_per_sqft"]]

# 2. Write tables + index into SQLite
with sqlite3.connect(DB_PATH) as conn:
    df.to_sql("listings", conn, if_exists="replace", index=False)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_loc_bhk ON listings (location, bhk)")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS prediction_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            location TEXT NOT NULL,
            total_sqft REAL NOT NULL,
            bhk INTEGER NOT NULL,
            bath INTEGER NOT NULL,
            balcony INTEGER NOT NULL,
            predicted_lakhs REAL NOT NULL,
            low_lakhs REAL NOT NULL,
            high_lakhs REAL NOT NULL
        )
        """
    )

print(f"Created {DB_PATH} with {len(df):,} cleaned Bengaluru listings and prediction_logs table.")