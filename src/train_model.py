from datetime import datetime, timezone
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

try:
    from src.preprocessing import LABEL_MAP
except ImportError:
    from preprocessing import LABEL_MAP


def build_vectorizer() -> TfidfVectorizer:
    """Create the TF-IDF vectorizer used for both CV checks and final training."""
    return TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=50000,
        min_df=3,
        max_df=0.90,
        sublinear_tf=True,
    )


def build_models() -> dict[str, tuple[str, object]]:
    """Return fresh classifier instances so CV and final fits stay isolated."""
    return {
        "logistic_regression": (
            "Logistic Regression",
            # Uses default regularization (alpha=1.0 in sklearn 1.10, equivalent to legacy C=1.0)
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
        "passive_aggressive": (
            "Passive Aggressive (SGD PA-I)",
            # Official sklearn >= 1.10 replacement for removed PassiveAggressiveClassifier
            SGDClassifier(
                loss="hinge",
                penalty=None,
                learning_rate="pa1",
                eta0=0.5,
                max_iter=1000,
                tol=1e-3,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    }


def extract_top_terms(
    vectorizer: TfidfVectorizer,
    model: object,
    top_n: int = 20,
) -> dict[str, list[dict[str, float | str]]]:
    """Extract the highest-weight words/bigrams pushing toward Fake (0) or Real (1)."""
    feature_names = vectorizer.get_feature_names_out()
    coefs = model.coef_[0]

    top_fake_idx = np.argsort(coefs)[:top_n]
    top_real_idx = np.argsort(coefs)[-top_n:][::-1]

    return {
        "fake_indicators": [
            {"term": str(feature_names[i]), "weight": round(float(coefs[i]), 4)}
            for i in top_fake_idx
        ],
        "real_indicators": [
            {"term": str(feature_names[i]), "weight": round(float(coefs[i]), 4)}
            for i in top_real_idx
        ],
    }


def evaluate_model(
    model_key: str,
    display_name: str,
    model: object,
    X_train_tfidf,
    X_test_tfidf,
    y_train: pd.Series,
    y_test: pd.Series,
    X_train_text: pd.Series,
) -> dict:
    """Run leak-free 5-fold CV, fit final model, and compute held-out test metrics."""
    print(f"\n{'=' * 60}")
    print(f"MODEL: {display_name}")
    print(f"{'=' * 60}")

    # 1. Leak-free 5-fold stratified CV on training set (TF-IDF refit per fold)
    cv_model = build_models()[model_key][1]
    cv_pipeline = Pipeline([("tfidf", build_vectorizer()), ("clf", cv_model)])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    print("Running 5-fold cross-validation on training split...")
    cv_scores = cross_val_score(
        cv_pipeline,
        X_train_text,
        y_train,
        cv=skf,
        scoring="f1_macro",
        n_jobs=1,
    )
    print(f"  5-Fold CV Macro F1: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    # 2. Fit final model on full training TF-IDF matrix
    print("Fitting final model on training split...")
    model.fit(X_train_tfidf, y_train)

    # 3. Evaluate on untouched 20% test split
    y_pred = model.predict(X_test_tfidf)
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test_tfidf)[:, 1]
        score_type = "probability"
    else:
        y_score = model.decision_function(X_test_tfidf)
        score_type = "decision_margin"

    accuracy = float(accuracy_score(y_test, y_pred))
    precision_real = float(precision_score(y_test, y_pred, pos_label=1))
    recall_real = float(recall_score(y_test, y_pred, pos_label=1))
    f1_real = float(f1_score(y_test, y_pred, pos_label=1))
    precision_fake = float(precision_score(y_test, y_pred, pos_label=0))
    recall_fake = float(recall_score(y_test, y_pred, pos_label=0))
    f1_fake = float(f1_score(y_test, y_pred, pos_label=0))
    macro_precision = float(precision_score(y_test, y_pred, average="macro"))
    macro_recall = float(recall_score(y_test, y_pred, average="macro"))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    roc_auc = float(roc_auc_score(y_test, y_score))

    # Row 0 = Actual Fake (0), Row 1 = Actual Real (1)
    # Col 0 = Predicted Fake (0), Col 1 = Predicted Real (1)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()

    print("\nHeld-out Test Set Metrics:")
    print(f"  Accuracy         : {accuracy:.4f}")
    print(f"  Precision (Macro): {macro_precision:.4f}")
    print(f"  Recall (Macro)   : {macro_recall:.4f}")
    print(f"  F1-score (Macro) : {macro_f1:.4f}")
    print(f"  ROC-AUC          : {roc_auc:.4f}")
    print("\nConfusion Matrix (rows=Actual [Fake, Real], cols=Predicted [Fake, Real]):")
    print(f"  Actual Fake: {cm[0]}")
    print(f"  Actual Real: {cm[1]}")
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Fake (0)", "Real (1)"], digits=4))

    return {
        "display_name": display_name,
        "has_predict_proba": bool(hasattr(model, "predict_proba")),
        "score_type": score_type,
        "cv_macro_f1_mean": round(float(cv_scores.mean()), 4),
        "cv_macro_f1_std": round(float(cv_scores.std()), 4),
        "accuracy": round(accuracy, 4),
        "precision_macro": round(macro_precision, 4),
        "recall_macro": round(macro_recall, 4),
        "f1_macro": round(macro_f1, 4),
        "roc_auc": round(roc_auc, 4),
        "per_class": {
            "fake": {
                "precision": round(precision_fake, 4),
                "recall": round(recall_fake, 4),
                "f1": round(f1_fake, 4),
            },
            "real": {
                "precision": round(precision_real, 4),
                "recall": round(recall_real, 4),
                "f1": round(f1_real, 4),
            },
        },
        "confusion_matrix": cm,
        "confusion_matrix_labels": ["Fake", "Real"],
    }


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "cleaned_news.csv"
    models_dir = project_root / "models"

    if not data_path.exists():
        print(f"ERROR: Cleaned dataset not found at {data_path}")
        print("Please run 'python src/preprocessing.py' first.")
        return

    print(f"scikit-learn version: {sklearn.__version__}")
    print(f"Loading cleaned dataset from {data_path}...")
    df = pd.read_csv(data_path)
    df["cleaned_text"] = df["cleaned_text"].fillna("").astype(str).str.strip()
    df = df[df["cleaned_text"] != ""].copy()

    X = df["cleaned_text"]
    y = df["label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )
    print(f"Total rows: {len(df):,} | Train: {len(X_train):,} | Test: {len(X_test):,}")

    # Fit TF-IDF strictly on training split to prevent data leakage
    print("\nFitting TF-IDF vectorizer on training split...")
    vectorizer = build_vectorizer()
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    print(
        f"TF-IDF matrix shapes -> Train: {X_train_tfidf.shape} | Test: {X_test_tfidf.shape}"
    )

    models_dir.mkdir(parents=True, exist_ok=True)
    vectorizer_path = models_dir / "tfidf_vectorizer.joblib"
    joblib.dump(vectorizer, vectorizer_path)
    print(f"Saved vectorizer to: {vectorizer_path}")

    metrics_by_model = {}
    trained_models = {}

    for model_key, (display_name, model) in build_models().items():
        model_metrics = evaluate_model(
            model_key=model_key,
            display_name=display_name,
            model=model,
            X_train_tfidf=X_train_tfidf,
            X_test_tfidf=X_test_tfidf,
            y_train=y_train,
            y_test=y_test,
            X_train_text=X_train,
        )
        metrics_by_model[model_key] = model_metrics
        trained_models[model_key] = model

        model_path = models_dir / f"{model_key}.joblib"
        joblib.dump(model, model_path)
        print(f"Saved model to: {model_path}")

    # Pick highest Macro F1; tie-break toward Logistic Regression for native probability scores
    best_model_key = max(
        metrics_by_model.keys(),
        key=lambda k: (
            metrics_by_model[k]["f1_macro"],
            1 if metrics_by_model[k]["has_predict_proba"] else 0,
        ),
    )

    top_terms = extract_top_terms(
        vectorizer,
        trained_models["logistic_regression"],
        top_n=20,
    )

    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "label_map": {str(k): v for k, v in LABEL_MAP.items()},
        "dataset_summary": {
            "name": "ISOT Fake and Real News Dataset (cleaned)",
            "date_range": "March 2015 - February 2018",
            "total_cleaned_rows": int(len(df)),
            "fake_rows": int((y == 0).sum()),
            "real_rows": int((y == 1).sum()),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "tfidf_vocab_size": int(len(vectorizer.vocabulary_)),
            "limitations": (
                "Trained on 2015-2018 political news (Real articles mainly from Reuters wire "
                "reporting, Fake articles from PolitiFact/Wikipedia-flagged sites). High test "
                "metrics partly reflect writing-style differences and do not guarantee real-world "
                "fact-checking accuracy."
            ),
        },
        "best_model_key": best_model_key,
        "best_model_name": metrics_by_model[best_model_key]["display_name"],
        "models": metrics_by_model,
        "logistic_regression_top_terms": top_terms,
    }

    metrics_path = models_dir / "model_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n{'=' * 60}")
    print("TRAINING & SAVING COMPLETE")
    print(f"{'=' * 60}")
    print(f"Best model (by Test Macro F1): {metadata['best_model_name']} ({best_model_key})")
    print(f"Saved metrics & top indicators to: {metrics_path}")

    print("\nSaved files inside models/:")
    for file_path in sorted(models_dir.iterdir()):
        size_mb = file_path.stat().st_size / (1024 * 1024)
        print(f"  - {file_path.name:<30} ({size_mb:.2f} MB)")

    print("\nTop 10 Fake-leaning terms (Logistic Regression):")
    print("  " + ", ".join(item["term"] for item in top_terms["fake_indicators"][:10]))
    print("Top 10 Real-leaning terms (Logistic Regression):")
    print("  " + ", ".join(item["term"] for item in top_terms["real_indicators"][:10]))


if __name__ == "__main__":
    main()
