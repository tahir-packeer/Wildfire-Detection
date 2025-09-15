#!/usr/bin/env python3
"""
Analysis script for the Wildfire Prediction Dataset
File: ./dataset/wildfire_dataset.csv
This script only ANALYZES the dataset — no model training.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# -------------------------------
# 1. Load the dataset
# -------------------------------
csv_path = Path("./dataset/wildfire_dataset.csv")
df = pd.read_csv(csv_path)

print("=== Dataset Loaded ===")
print(f"Shape: {df.shape}")
print("Columns:", df.columns.tolist())
print("\n")

# -------------------------------
# 2. Check datatypes & missing values
# -------------------------------
print("=== Data Types & Missing Values ===")
print(df.info())
print("\nMissing values per column:")
print(df.isnull().sum())
print("\n")

# -------------------------------
# 3. Descriptive statistics
# -------------------------------
print("=== Descriptive Statistics ===")
print(df.describe(include="all"))
print("\n")

# -------------------------------
# 4. Class balance of 'occured'
# -------------------------------
if "occured" in df.columns:
    print("=== Class Balance (occured) ===")
    print(df["occured"].value_counts())
    print(df["occured"].value_counts(normalize=True))

    # Plot balance
    plt.figure(figsize=(5,4))
    sns.countplot(x="occured", data=df, palette="coolwarm")
    plt.title("Class Balance: Occured (0 = No Fire, 1 = Fire)")
    plt.savefig("./dataset/class_balance.png")
    plt.close()
    print("Class balance plot saved as ./dataset/class_balance.png")
else:
    print("⚠ 'occured' column not found in dataset!")

print("\n")
