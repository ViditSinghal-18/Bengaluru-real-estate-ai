import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

# 1. Load & clean raw Kaggle dataset
df = pd.read_csv("Bengaluru_House_Data.csv")
print(f"Raw dataset shape: {df.shape}")

df = df[["location", "size", "total_sqft", "bath", "balcony", "price"]].copy()
df = df.dropna(subset=["location", "size", "total_sqft", "price"])

# Extract integer BHK
df["bhk"] = df["size"].apply(lambda x: int(str(x).split(" ")[0]))

# Clean total_sqft ranges like "2100 - 2850"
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

# Clean location names & group rare localities (< 10 listings) into "Other"
df["location"] = df["location"].astype(str).str.strip()
loc_counts = df["location"].value_counts()
rare_locations = loc_counts[loc_counts < 10].index
df["location"] = df["location"].apply(lambda x: "Other" if x in rare_locations else x)

# Domain outlier removal
df = df[df["total_sqft"] / df["bhk"] >= 300]
df = df[df["bath"].isna() | (df["bath"] <= df["bhk"] + 2)]

df["price_per_sqft"] = (df["price"] * 100_000) / df["total_sqft"]

def remove_pps_outliers(frame):
    cleaned_groups = []
    for _, group in frame.groupby("location"):
        mean = group["price_per_sqft"].mean()
        std = group["price_per_sqft"].std()
        if np.isnan(std) or std == 0:
            cleaned_groups.append(group)
        else:
            filtered = group[
                (group["price_per_sqft"] >= (mean - std))
                & (group["price_per_sqft"] <= (mean + std))
            ]
            cleaned_groups.append(filtered)
    return pd.concat(cleaned_groups, ignore_index=True)

df = remove_pps_outliers(df)
print(f"Cleaned dataset shape: {df.shape} | Localities: {df['location'].nunique()}")

# 2. Split train/test
feature_cols = ["location", "total_sqft", "bhk", "bath", "balcony"]
X = df[feature_cols]
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Shared preprocessing ColumnTransformer
numeric_features = ["total_sqft", "bhk", "bath", "balcony"]
categorical_features = ["location"]

def make_preprocessor():
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                numeric_features,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
        ]
    )

# 4. Benchmark Ridge vs. Random Forest vs. XGBoost
candidates = {
    "Ridge Regression": Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1),
    "XGBoost": XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    ),
}

benchmark = {}
best_name = None
best_pipeline = None
best_r2 = -np.inf

for name, estimator in candidates.items():
    pipe = Pipeline([
        ("preprocessor", make_preprocessor()),
        ("model", estimator),
    ])

    cv_scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2", n_jobs=-1)
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    mae = float(mean_absolute_error(y_test, preds))
    rmse = float(root_mean_squared_error(y_test, preds))
    r2 = float(r2_score(y_test, preds))

    benchmark[name] = {
        "cv_r2_mean": round(float(cv_scores.mean()), 4),
        "cv_r2_std": round(float(cv_scores.std()), 4),
        "test_mae_lakhs": round(mae, 2),
        "test_rmse_lakhs": round(rmse, 2),
        "test_r2": round(r2, 4),
    }

    print(f"\n--- {name} ---")
    print(f"5-Fold CV R²: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")
    print(f"Test MAE:     ₹{mae:.2f} Lakhs | RMSE: ₹{rmse:.2f} Lakhs | R²: {r2:.3f}")

    if r2 > best_r2:
        best_r2 = r2
        best_name = name
        best_pipeline = pipe

print(f"\nWinning Model: {best_name} (Test R² = {best_r2:.3f})")

# 5. Train 10th and 90th percentile XGBoost models for an 80% Confidence Interval
print("\nTraining quantile models for 80% confidence interval...")
low_pipeline = Pipeline([
    ("preprocessor", make_preprocessor()),
    (
        "model",
        XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=0.10,
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            random_state=42,
            n_jobs=-1,
        ),
    ),
])
high_pipeline = Pipeline([
    ("preprocessor", make_preprocessor()),
    (
        "model",
        XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=0.90,
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            random_state=42,
            n_jobs=-1,
        ),
    ),
])

low_pipeline.fit(X_train, y_train)
high_pipeline.fit(X_train, y_train)

# 6. Save evaluation plot, full model bundle, and valid localities
best_preds = best_pipeline.predict(X_test)
plt.figure(figsize=(7, 5))
plt.scatter(y_test, best_preds, alpha=0.3, s=12)
max_val = min(float(y_test.max()), 500.0)
plt.plot([0, max_val], [0, max_val], color="red", linestyle="--", label="Perfect Prediction")
plt.xlim(0, max_val)
plt.ylim(0, max_val)
plt.xlabel("Actual Price (₹ Lakhs)")
plt.ylabel("Predicted Price (₹ Lakhs)")
plt.title(f"Bengaluru House Prices — {best_name} (R² = {best_r2:.3f})")
plt.legend()
plt.tight_layout()
plt.savefig("bengaluru_eval_plot.png", dpi=150)

bundle = {
    "model_name": best_name,
    "pipeline": best_pipeline,
    "low_pipeline": low_pipeline,
    "high_pipeline": high_pipeline,
    "benchmark": benchmark,
    "background_sample": X_train.sample(min(200, len(X_train)), random_state=42),
}
joblib.dump(bundle, "bengaluru_model_bundle.joblib")

locations = sorted([loc for loc in df["location"].unique() if loc != "Other"]) + ["Other"]
with open("locations.json", "w", encoding="utf-8") as f:
    json.dump(locations, f, indent=2)

print("Saved bengaluru_model_bundle.joblib, locations.json, and bengaluru_eval_plot.png")