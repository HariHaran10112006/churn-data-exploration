"""Explore telecom churn data and train baseline models."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).parent
PLOTS = HERE / "plots"


def load_data():
    df = pd.read_csv(HERE / "churn.csv")
    # TotalCharges is text in the file; blank values become missing.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df.drop(columns="customerID")


def explore(df):
    print("Shape:", df.shape)
    print("Duplicate rows (ignoring ID):", df.duplicated().sum())
    print("\nMissing values:\n", df.isna().sum()[lambda s: s > 0], sep="")
    print("\nChurn share:\n", df["Churn"].value_counts(normalize=True).round(3), sep="")

    PLOTS.mkdir(exist_ok=True)
    churned = df["Churn"].eq("Yes")
    for column in ["Contract", "InternetService", "PaymentMethod"]:
        rate = churned.groupby(df[column]).mean().sort_values()
        print(f"\nChurn rate by {column}:\n{rate.round(3).to_string()}")
        rate.plot.barh(title=f"Churn rate by {column}")
        plt.tight_layout()
        plt.savefig(PLOTS / f"churn_by_{column}.png")
        plt.close()

    for column in ["tenure", "MonthlyCharges"]:
        for label, group in df.groupby("Churn"):
            plt.hist(group[column], bins=30, alpha=0.6, label=f"Churn: {label}")
        plt.title(column)
        plt.legend()
        plt.tight_layout()
        plt.savefig(PLOTS / f"{column}_distribution.png")
        plt.close()


def train(df):
    X = df.drop(columns="Churn")
    y = df["Churn"].eq("Yes").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    numeric = ["tenure", "MonthlyCharges", "TotalCharges"]
    categorical = [c for c in X.columns if c not in numeric]
    # Fitted inside the pipeline on training data only, to avoid leakage.
    prepare = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])

    models = {
        "Majority class": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": LogisticRegression(max_iter=1000),
    }
    results = []
    for name, model in models.items():
        pipeline = make_pipeline(prepare, model).fit(X_train, y_train)
        predicted = pipeline.predict(X_test)
        probability = pipeline.predict_proba(X_test)[:, 1]
        results.append({
            "model": name,
            "accuracy": accuracy_score(y_test, predicted),
            "precision": precision_score(y_test, predicted, zero_division=0),
            "recall": recall_score(y_test, predicted),
            "f1": f1_score(y_test, predicted),
            "roc_auc": roc_auc_score(y_test, probability),
        })

    table = pd.DataFrame(results).round(3)
    print("\nTest results:\n", table.to_string(index=False), sep="")
    table.to_csv(HERE / "results.csv", index=False)

    ConfusionMatrixDisplay.from_predictions(y_test, predicted, display_labels=["Stay", "Churn"])
    plt.title("Logistic regression")
    plt.tight_layout()
    plt.savefig(PLOTS / "confusion_matrix.png")
    plt.close()


if __name__ == "__main__":
    data = load_data()
    explore(data)
    train(data)
