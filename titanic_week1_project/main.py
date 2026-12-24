"""Titanic Survival Prediction - Beginner-friendly Week 1 ML project.
Run from this folder with: python main.py
Dataset: data/train.csv (891 passenger rows, 12 columns).
"""
from pathlib import Path
import warnings
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_score,
                             recall_score, f1_score)

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "train.csv"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

REQUIRED_COLUMNS = [
    "PassengerId", "Survived", "Pclass", "Name", "Sex", "Age",
    "SibSp", "Parch", "Ticket", "Fare", "Cabin", "Embarked"
]


def load_dataset():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}\n"
            "The project ZIP should already contain data/train.csv."
        )
    df = pd.read_csv(DATA_FILE)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df.empty:
        raise ValueError("The dataset is empty.")
    return df


def save_eda_outputs(df):
    sns.set_theme(style="whitegrid")

    # 1. Passenger age distribution
    plt.figure(figsize=(8, 5))
    plt.hist(df["Age"].dropna(), bins=25, edgecolor="black")
    plt.title("Distribution of Passenger Ages")
    plt.xlabel("Age")
    plt.ylabel("Passenger Count")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "age_distribution.png", dpi=150)
    plt.close()

    # 2. Survival count by sex
    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x="Sex", hue="Survived")
    plt.title("Survival Count by Sex")
    plt.xlabel("Sex")
    plt.ylabel("Passenger Count")
    plt.legend(title="Survived", labels=["No", "Yes"])
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "survival_by_sex.png", dpi=150)
    plt.close()

    # 3. Survival count by passenger class
    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x="Pclass", hue="Survived")
    plt.title("Survival Count by Passenger Class")
    plt.xlabel("Passenger Class")
    plt.ylabel("Passenger Count")
    plt.legend(title="Survived", labels=["No", "Yes"])
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "survival_by_class.png", dpi=150)
    plt.close()

    # 4. Correlation heatmap for numeric columns
    plt.figure(figsize=(9, 6))
    sns.heatmap(df.select_dtypes(include="number").corr(), annot=True,
                fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()


def prepare_cleaned_dataset(df):
    cleaned = df.drop_duplicates().copy()
    # Demonstration of simple missing-value handling in a separate EDA file.
    for column in ["Age", "Fare"]:
        cleaned[column] = cleaned[column].fillna(cleaned[column].median())
    cleaned["Embarked"] = cleaned["Embarked"].fillna(
        cleaned["Embarked"].mode().iloc[0]
    )

    # Label Encoding example (Sex: female/male -> numeric labels).
    sex_encoder = LabelEncoder()
    cleaned["Sex_encoded"] = sex_encoder.fit_transform(cleaned["Sex"].astype(str))

    # One-Hot Encoding example for Embarked.
    embarked_dummies = pd.get_dummies(
        cleaned["Embarked"], prefix="Embarked", dtype=int
    )
    cleaned = pd.concat([cleaned, embarked_dummies], axis=1)
    cleaned.to_csv(OUTPUT_DIR / "titanic_cleaned.csv", index=False)
    return cleaned


def train_and_evaluate(df):
    # Use only relevant passenger attributes; exclude identifiers and text fields.
    features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
    X = df[features]
    y = df["Survived"].astype(int)

    numeric_features = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
    categorical_features = ["Sex", "Embarked"]

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model = Pipeline(steps=[
        ("preprocessing", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200, random_state=42, class_weight="balanced"
        )),
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    print("\nMODEL EVALUATION (20% held-out test set)")
    print(f"Accuracy : {accuracy:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall   : {recall:.3f}")
    print(f"F1-score : {f1:.3f}")
    print("\nCLASSIFICATION REPORT")
    print(classification_report(y_test, predictions,
                                target_names=["Did not survive", "Survived"],
                                zero_division=0))

    cm = confusion_matrix(y_test, predictions)
    print("CONFUSION MATRIX\n", cm)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Predicted No", "Predicted Yes"],
                yticklabels=["Actual No", "Actual Yes"])
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    pd.DataFrame({
        "metric": ["accuracy", "precision", "recall", "f1_score"],
        "value": [accuracy, precision, recall, f1],
    }).to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)
    joblib.dump(model, MODEL_DIR / "titanic_survival_model.joblib")
    return accuracy


def main():
    print("=" * 60)
    print("TITANIC SURVIVAL PREDICTION - WEEK 1 ML PROJECT")
    print("=" * 60)
    df = load_dataset()

    print(f"\nDataset loaded successfully: {DATA_FILE.relative_to(ROOT)}")
    print(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")
    print("\nFIRST 5 ROWS")
    print(df.head().to_string(index=False))
    print("\nDATASET INFORMATION")
    df.info()
    print("\nSUMMARY STATISTICS")
    print(df.describe(include="all").T)
    print("\nMISSING VALUES BY COLUMN")
    print(df.isnull().sum().to_string())
    print(f"\nDuplicate rows: {df.duplicated().sum()}")
    print("\nSURVIVAL COUNTS (0 = No, 1 = Yes)")
    print(df["Survived"].value_counts().sort_index().to_string())

    cleaned = prepare_cleaned_dataset(df)
    save_eda_outputs(df)
    accuracy = train_and_evaluate(df)

    print("\n" + "=" * 60)
    print("PROJECT COMPLETED SUCCESSFULLY")
    print(f"Test accuracy: {accuracy:.3f} (your result may vary by library version)")
    print("Cleaned dataset : outputs/titanic_cleaned.csv")
    print("Charts          : outputs/ folder")
    print("Metrics         : outputs/model_metrics.csv")
    print("Trained model   : models/titanic_survival_model.joblib")
    print("=" * 60)


if __name__ == "__main__":
    main()
