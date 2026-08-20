"""
train.py
----------
Trains and evaluates the fake news detection model:
    TF-IDF -> Passive Aggressive Classifier (+ Logistic Regression comparison)

Run:
    python train.py

Outputs:
    model.pkl            - the best trained classifier
    vectorizer.pkl        - the fitted TF-IDF vectorizer
    confusion_matrix.png  - confusion matrix plot for the best model
"""

import pickle

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from data_loader import load_data_split, load_data_single
from preprocess import preprocess_dataframe

RANDOM_STATE = 42
TEST_SIZE = 0.2

# --- Choose your dataset mode here ---
# Option A: two-file dataset (e.g. classic ISOT Fake.csv / True.csv)
DATASET_MODE = "split"       # "split" or "single"
FAKE_CSV = "Fake.csv"
TRUE_CSV = "True.csv"

# Option B: single-file dataset with its own label column
# (used only if DATASET_MODE = "single")
SINGLE_CSV = "news.csv"
TEXT_COLS = None    # e.g. ["title", "text"] — None = auto-detect
LABEL_COL = None    # e.g. "label" — None = auto-detect
FAKE_VALUE = None   # e.g. "FAKE" or 1 — None = auto-infer


def train_and_evaluate(df):
    X_train, X_test, y_train, y_test = train_test_split(
        df["content"], df["label"],
        test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df["label"]
    )

    vectorizer = TfidfVectorizer(max_df=0.7)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # --- Passive Aggressive Classifier (main model) ---
    pac = PassiveAggressiveClassifier(max_iter=50, random_state=RANDOM_STATE)
    pac.fit(X_train_tfidf, y_train)
    pac_preds = pac.predict(X_test_tfidf)
    pac_acc = accuracy_score(y_test, pac_preds)

    print("\n=== Passive Aggressive Classifier ===")
    print(f"Accuracy: {pac_acc * 100:.2f}%")
    print(classification_report(y_test, pac_preds, target_names=["REAL", "FAKE"]))

    # --- Logistic Regression (comparison model) ---
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train_tfidf, y_train)
    lr_preds = lr.predict(X_test_tfidf)
    lr_acc = accuracy_score(y_test, lr_preds)

    print("\n=== Logistic Regression ===")
    print(f"Accuracy: {lr_acc * 100:.2f}%")
    print(classification_report(y_test, lr_preds, target_names=["REAL", "FAKE"]))

    # Confusion matrix for the main (PAC) model
    cm = confusion_matrix(y_test, pac_preds)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["REAL", "FAKE"], yticklabels=["REAL", "FAKE"])
    plt.title("Passive Aggressive Classifier - Confusion Matrix")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    plt.close()

    if pac_acc >= lr_acc:
        best_model, best_name, best_acc = pac, "Passive Aggressive Classifier", pac_acc
    else:
        best_model, best_name, best_acc = lr, "Logistic Regression", lr_acc

    print(f"\nBest model: {best_name} ({best_acc * 100:.2f}% accuracy)")
    return best_model, vectorizer


def save_model(model, vectorizer, model_path="model.pkl", vec_path="vectorizer.pkl"):
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    with open(vec_path, "wb") as f:
        pickle.dump(vectorizer, f)
    print(f"\nSaved '{model_path}' and '{vec_path}'")


if __name__ == "__main__":
    print("Loading data...")
    if DATASET_MODE == "single":
        df = load_data_single(SINGLE_CSV, text_cols=TEXT_COLS, label_col=LABEL_COL, fake_value=FAKE_VALUE)
    else:
        df = load_data_split(FAKE_CSV, TRUE_CSV)
    print(f"Loaded {len(df)} articles ({(df['label'] == 1).sum()} fake, {(df['label'] == 0).sum()} real)")

    print("\nCleaning text (this may take a minute)...")
    df = preprocess_dataframe(df)

    print("\nTraining models...")
    model, vectorizer = train_and_evaluate(df)

    save_model(model, vectorizer)
