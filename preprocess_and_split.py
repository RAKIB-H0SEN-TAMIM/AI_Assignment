# preprocess_and_split.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_data(path="diabetes.csv"):
    df = pd.read_csv(path)
    return df

def summary(df):
    print("=== Basic info ===")
    print("Shape:", df.shape)
    print("\nFirst 5 rows:\n", df.head())
    print("\nData types:\n", df.dtypes)
    print("\nMissing values (count):\n", df.isnull().sum())

def replace_zeros_with_median(df, cols):
    """Replace zero values in specified columns with the column median."""
    df = df.copy()
    for c in cols:
        # treat zeros as missing for these medical measurements
        mask = df[c] == 0
        nzeros = mask.sum()
        if nzeros > 0:
            med = df.loc[~mask, c].median()  # median of non-zero values
            print(f"Column '{c}': replacing {nzeros} zeros with median = {med}")
            df.loc[mask, c] = med
    return df

def standardize_features(X_train, X_test):
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
    X_test_scaled  = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)
    return X_train_scaled, X_test_scaled, scaler

def main():
    df = load_data("diabetes.csv")
    summary(df)

    # columns where 0 is unrealistic and should be treated as missing
    cols_with_zero_invalid = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

    df_clean = replace_zeros_with_median(df, cols_with_zero_invalid)

    print("\nAfter replacing zeros:")
    print(df_clean.describe().loc[["count", "mean", "std", "min", "50%", "max"]])

    # split X and y
    X = df_clean.drop("Outcome", axis=1)
    y = df_clean["Outcome"]

    # train-test split (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTrain shape: {X_train.shape}, Test shape: {X_test.shape}")
    print("Train class distribution:\n", y_train.value_counts(normalize=True))
    print("Test class distribution:\n", y_test.value_counts(normalize=True))

    # standardize features (fit on train only)
    X_train_scaled, X_test_scaled, scaler = standardize_features(X_train, X_test)

    # save results so you can inspect later
    X_train_scaled.to_csv("X_train.csv", index=False)
    X_test_scaled.to_csv("X_test.csv", index=False)
    y_train.to_csv("y_train.csv", index=False)
    y_test.to_csv("y_test.csv", index=False)

    print("\nSaved: X_train.csv, X_test.csv, y_train.csv, y_test.csv")
    print("Preprocessing complete.")

if __name__ == "__main__":
    main()
