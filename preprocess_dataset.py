#!/usr/bin/env python3
"""
Preprocessing script for the Wildfire Prediction Dataset
- Keeps all features (including lat, lon, fire_weather_index)
- Uses 'occured' as the classification label
- Performs stratified train/val/test split
- Saves output CSV files into ./preprocessed/
"""

import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# -------------------------------
# 1. Load dataset
# -------------------------------
csv_path = Path("./dataset/wildfire_dataset.csv")
df = pd.read_csv(csv_path)

print("=== Dataset Loaded ===")
print(f"Shape: {df.shape}")
print("Columns:", df.columns.tolist())

# -------------------------------
# 2. Define features & label
# -------------------------------
TARGET = "occured"
assert TARGET in df.columns, f"Target column '{TARGET}' not found!"

X = df.drop(columns=[TARGET])
y = df[TARGET]

print(f"\nFeatures shape: {X.shape}, Target shape: {y.shape}")

# -------------------------------
# 3. Stratified split: Train/Val/Test
# -------------------------------
# Step 1: Train vs Temp (85% train, 15% temp)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)

# Step 2: Split Temp into Validation and Test (50/50 of 30% → 15% each)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
)

print("\n=== Split Summary ===")
print(f"Train: {X_train.shape[0]} rows")
print(f"Validation: {X_val.shape[0]} rows")
print(f"Test: {X_test.shape[0]} rows")

# -------------------------------
# 4. Save preprocessed datasets
# -------------------------------
out_dir = Path("./preprocessed")
out_dir.mkdir(parents=True, exist_ok=True)

X_train.assign(occured=y_train).to_csv(out_dir / "train.csv", index=False)
X_val.assign(occured=y_val).to_csv(out_dir / "val.csv", index=False)
X_test.assign(occured=y_test).to_csv(out_dir / "test.csv", index=False)

print("\n✅ Preprocessed datasets saved in ./dataset/preprocessed/")
print("Files: train.csv, val.csv, test.csv")
