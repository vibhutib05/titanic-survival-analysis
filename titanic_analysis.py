# Titanic Survival Analysis - TechX Internship Assignment
# Author: Vibhuti Bhutalia

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report


def load_and_clean_data():
    """Load Titanic dataset and perform basic cleaning/preprocessing."""
    df = sns.load_dataset("titanic")

    print("Initial dataset shape:", df.shape)
    print("\nMissing values before cleaning:")
    print(df.isnull().sum())

    columns_to_drop = [
        "deck",        # too many missing values
        "embark_town", # duplicate information with embarked
        "alive",       # duplicate of survived
        "class",       # duplicate of pclass
        "who",         # overlaps with sex and age
        "adult_male"   # overlaps with sex and age
    ]
    df = df.drop(columns=columns_to_drop)

    df["age"] = df["age"].fillna(df["age"].median())
    df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])

    df = pd.get_dummies(df, columns=["sex", "embarked"], drop_first=True)
    df["alone"] = df["alone"].astype(int)

    print("\nMissing values after cleaning:")
    print(df.isnull().sum())

    return df


def create_visualizations(raw_df):
    """Create required visualizations for the assignment."""
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(8, 5))
    sns.barplot(data=raw_df, x="class", y="survived", hue="sex")
    plt.title("Survival Rate by Passenger Class and Gender")
    plt.xlabel("Passenger Class")
    plt.ylabel("Survival Rate")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 5))
    sns.histplot(data=raw_df, x="age", hue="survived", bins=30, kde=True)
    plt.title("Age Distribution by Survival Status")
    plt.xlabel("Age")
    plt.ylabel("Passenger Count")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=raw_df, x="survived", y="fare")
    plt.title("Fare Distribution by Survival Status")
    plt.xlabel("Survived: 0 = No, 1 = Yes")
    plt.ylabel("Fare")
    plt.tight_layout()
    plt.show()


def evaluate_model(model_name, y_true, y_pred):
    """Print accuracy, F1 score, classification report, and confusion matrix."""
    accuracy = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    print(f"\n{model_name} Results")
    print("-" * 40)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))
    print("Confusion Matrix:")
    print(cm)

    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

    return accuracy, f1


def main():
    raw_df = sns.load_dataset("titanic")
    create_visualizations(raw_df)

    df = load_and_clean_data()

    X = df.drop("survived", axis=1)
    y = df["survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    logistic_model = LogisticRegression(max_iter=1000, random_state=42)
    logistic_model.fit(X_train_scaled, y_train)
    logistic_predictions = logistic_model.predict(X_test_scaled)

    random_forest_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        max_depth=5
    )
    random_forest_model.fit(X_train, y_train)
    random_forest_predictions = random_forest_model.predict(X_test)

    logistic_accuracy, logistic_f1 = evaluate_model(
        "Logistic Regression", y_test, logistic_predictions
    )

    rf_accuracy, rf_f1 = evaluate_model(
        "Random Forest", y_test, random_forest_predictions
    )

    results = pd.DataFrame({
        "Model": ["Logistic Regression", "Random Forest"],
        "Accuracy": [logistic_accuracy, rf_accuracy],
        "F1 Score": [logistic_f1, rf_f1]
    })

    print("\nModel Comparison")
    print(results)


if __name__ == "__main__":
    main()
