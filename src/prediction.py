from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd

try:
    from src.preprocessing import LABEL_MAP, combine_and_clean
except ImportError:
    from preprocessing import LABEL_MAP, combine_and_clean

# Thresholds used to communicate input quality and model uncertainty
SHORT_INPUT_WORDS = 30
VERY_SHORT_CLEAN_WORDS = 12
LONG_INPUT_WORDS = 1500
MIN_MATCHED_TERMS = 5
LOW_OVERLAP_RATIO = 0.30
LR_BORDERLINE_LOW = 0.35
LR_BORDERLINE_HIGH = 0.65
PA_BORDERLINE_MARGIN = 0.50

DATASET_LIMITATION_NOTE = (
    "This score reflects text and style patterns learned from the 2015-2018 ISOT "
    "political news dataset (mainly Reuters wire articles vs. flagged opinion/blog "
    "sites). It is NOT a definitive fact-check and can be wrong on modern, non-political, "
    "satirical, or unusually formatted articles."
)


def get_project_root() -> Path:
    """Return the repository root directory regardless of current working directory."""
    return Path(__file__).resolve().parent.parent


def load_artifacts(models_dir: Path | None = None) -> dict[str, Any]:
    """Load the saved vectorizer, trained classifiers, and metrics JSON."""
    if models_dir is None:
        models_dir = get_project_root() / "models"

    required_files = {
        "vectorizer": models_dir / "tfidf_vectorizer.joblib",
        "logistic_regression": models_dir / "logistic_regression.joblib",
        "passive_aggressive": models_dir / "passive_aggressive.joblib",
        "metrics": models_dir / "model_metrics.json",
    }

    missing = [str(path) for path in required_files.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing saved model artifact(s):\n  - "
            + "\n  - ".join(missing)
            + "\nRun 'python src/train_model.py' first to generate them."
        )

    with open(required_files["metrics"], "r", encoding="utf-8") as f:
        metrics = json.load(f)

    return {
        "vectorizer": joblib.load(required_files["vectorizer"]),
        "models": {
            "logistic_regression": joblib.load(required_files["logistic_regression"]),
            "passive_aggressive": joblib.load(required_files["passive_aggressive"]),
        },
        "metrics": metrics,
    }


def _compute_vocab_coverage(cleaned_text: str, vectorizer: Any) -> dict[str, Any]:
    """Measure how many unique non-stopword terms appear in the trained TF-IDF vocabulary."""
    stop_words = vectorizer.get_stop_words() or frozenset()
    candidate_tokens = {
        token
        for token in cleaned_text.split()
        if len(token) >= 2 and token not in stop_words
    }
    vocab = vectorizer.vocabulary_
    matched_tokens = [token for token in candidate_tokens if token in vocab]
    overlap_ratio = (
        len(matched_tokens) / len(candidate_tokens) if candidate_tokens else 0.0
    )

    return {
        "unique_candidate_terms": len(candidate_tokens),
        "matched_unigrams": len(matched_tokens),
        "overlap_ratio": round(overlap_ratio, 4),
    }


def _extract_article_contributions(
    X_vec: Any,
    vectorizer: Any,
    model: Any,
    top_n: int = 8,
) -> dict[str, Any]:
    """Compute per-article TF-IDF feature contributions (tfidf_value * coefficient)."""
    feature_names = vectorizer.get_feature_names_out()
    coefs = np.asarray(model.coef_[0]).ravel()

    row = X_vec.tocsr()[0]
    indices = row.indices
    values = row.data

    fake_signals: list[dict[str, float | str]] = []
    real_signals: list[dict[str, float | str]] = []

    for idx, val in zip(indices, values):
        contrib = float(val * coefs[idx])
        if contrib < 0:
            fake_signals.append(
                {
                    "term": str(feature_names[idx]),
                    "tfidf": round(float(val), 4),
                    "contribution": round(contrib, 4),
                }
            )
        elif contrib > 0:
            real_signals.append(
                {
                    "term": str(feature_names[idx]),
                    "tfidf": round(float(val), 4),
                    "contribution": round(contrib, 4),
                }
            )

    # Most negative values push strongest toward Fake (0); most positive toward Real (1)
    fake_signals.sort(key=lambda item: item["contribution"])
    real_signals.sort(key=lambda item: item["contribution"], reverse=True)

    return {
        "total_active_features": int(len(indices)),
        "fake_signals": fake_signals[:top_n],
        "real_signals": real_signals[:top_n],
    }


def _score_single_model(
    model_key: str,
    display_name: str,
    model: Any,
    X_vec: Any,
    vectorizer: Any,
    top_n: int = 8,
) -> dict[str, Any]:
    """Run one trained classifier and return clearly labeled scores plus term signals."""
    pred_label = int(model.predict(X_vec)[0])
    pred_name = LABEL_MAP.get(pred_label, str(pred_label))

    prob_fake: float | None = None
    prob_real: float | None = None

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_vec)[0]
        class_probs = {int(cls): float(p) for cls, p in zip(model.classes_, probs)}
        prob_fake = round(class_probs.get(0, 0.0), 4)
        prob_real = round(class_probs.get(1, 0.0), 4)
        pred_prob = prob_real if pred_label == 1 else prob_fake

        score_type = "probability"
        score_value = pred_prob
        score_label = "Model Class Probability (not real-world truth probability)"
        score_display = f"{pred_prob * 100:.1f}% ({pred_name} class probability)"
        is_borderline = LR_BORDERLINE_LOW <= prob_real <= LR_BORDERLINE_HIGH
    else:
        margin = float(model.decision_function(X_vec)[0])
        score_type = "decision_margin"
        score_value = round(margin, 4)
        score_label = "Decision Margin (signed distance to boundary; not a probability)"
        score_display = (
            f"{margin:+.3f} margin ({'Real' if margin >= 0 else 'Fake'} side)"
        )
        is_borderline = abs(margin) < PA_BORDERLINE_MARGIN

    contributions = _extract_article_contributions(
        X_vec=X_vec,
        vectorizer=vectorizer,
        model=model,
        top_n=top_n,
    )

    return {
        "model_key": model_key,
        "model_name": display_name,
        "predicted_label": pred_label,
        "predicted_class": pred_name,
        "score_type": score_type,
        "score_value": score_value,
        "score_label": score_label,
        "score_display": score_display,
        "prob_fake": prob_fake,
        "prob_real": prob_real,
        "is_borderline": bool(is_borderline),
        "contributions": contributions,
    }


def predict_article(
    text: str,
    title: str = "",
    model_key: str | None = None,
    artifacts: dict[str, Any] | None = None,
    top_n_terms: int = 8,
) -> dict[str, Any]:
    """Validate, clean, and classify a news article using the trained ML pipeline."""
    raw_title = str(title or "").strip()
    raw_text = str(text or "").strip()

    if not raw_title and not raw_text:
        return {
            "is_valid": False,
            "error": "Please enter an article body or headline before analyzing.",
        }

    cleaned_text = combine_and_clean(text=raw_text, title=raw_title)
    if not cleaned_text:
        return {
            "is_valid": False,
            "error": (
                "No usable words remained after cleaning (input may contain only URLs, "
                "symbols, numbers, or HTML tags)."
            ),
        }

    if artifacts is None:
        artifacts = load_artifacts()

    vectorizer = artifacts["vectorizer"]
    models = artifacts["models"]
    metrics = artifacts["metrics"]

    selected_key = model_key or metrics.get("best_model_key", "passive_aggressive")
    if selected_key not in models:
        return {
            "is_valid": False,
            "error": (
                f"Unknown model key '{selected_key}'. "
                f"Available options: {', '.join(models.keys())}."
            ),
        }

    X_vec = vectorizer.transform([cleaned_text])
    vocab_stats = _compute_vocab_coverage(cleaned_text, vectorizer)

    all_model_results: dict[str, dict[str, Any]] = {}
    for key, model in models.items():
        display_name = metrics["models"][key]["display_name"]
        all_model_results[key] = _score_single_model(
            model_key=key,
            display_name=display_name,
            model=model,
            X_vec=X_vec,
            vectorizer=vectorizer,
            top_n=top_n_terms,
        )

    primary = all_model_results[selected_key]
    active_features = primary["contributions"]["total_active_features"]
    models_agree = (
        len({res["predicted_label"] for res in all_model_results.values()}) == 1
    )

    combined_raw_words = len(f"{raw_title} {raw_text}".split())
    cleaned_words = len(cleaned_text.split())

    warnings: list[str] = []
    high_uncertainty_triggers = 0
    moderate_uncertainty_triggers = 0

    if not raw_text and raw_title:
        warnings.append(
            "Headline-only input: the model was trained on full headline + article text, "
            "so classifying a headline alone is much less reliable."
        )
        high_uncertainty_triggers += 1

    if active_features == 0:
        warnings.append(
            "Zero recognized words/bigrams matched the trained TF-IDF vocabulary. "
            "This prediction falls back strictly on the model bias and should be ignored."
        )
        high_uncertainty_triggers += 2
    elif cleaned_words < VERY_SHORT_CLEAN_WORDS:
        warnings.append(
            f"Very short text ({cleaned_words} cleaned words). Predictions on snippets "
            "this short are highly unstable."
        )
        high_uncertainty_triggers += 1
    elif combined_raw_words < SHORT_INPUT_WORDS:
        warnings.append(
            f"Short input ({combined_raw_words} words). The model works best on full "
            "articles (~200-600 words)."
        )
        moderate_uncertainty_triggers += 1

    if combined_raw_words > LONG_INPUT_WORDS:
        warnings.append(
            f"Long article ({combined_raw_words:,} words). Individual misleading claims "
            "may be diluted across a long body; review the flagged claims closely."
        )
        moderate_uncertainty_triggers += 1

    if active_features > 0 and (
        vocab_stats["matched_unigrams"] < MIN_MATCHED_TERMS
        or vocab_stats["overlap_ratio"] < LOW_OVERLAP_RATIO
    ):
        warnings.append(
            f"Low vocabulary overlap ({vocab_stats['matched_unigrams']}/"
            f"{vocab_stats['unique_candidate_terms']} key terms recognized, "
            f"{vocab_stats['overlap_ratio'] * 100:.0f}%). This article may cover an "
            "unfamiliar topic or modern terminology."
        )
        moderate_uncertainty_triggers += 1

    if primary["is_borderline"]:
        warnings.append(
            "Borderline model score: the text sits close to the decision boundary "
            "between Fake and Real patterns."
        )
        high_uncertainty_triggers += 1

    if not models_agree:
        warnings.append(
            "Model disagreement: Logistic Regression and Passive Aggressive (SGD PA-I) "
            "produced different classifications for this input."
        )
        high_uncertainty_triggers += 1

    if high_uncertainty_triggers >= 1:
        uncertainty_level = "High"
    elif moderate_uncertainty_triggers >= 1:
        uncertainty_level = "Moderate"
    else:
        uncertainty_level = "Low"

    return {
        "is_valid": True,
        "selected_model_key": selected_key,
        "primary_prediction": primary,
        "all_models": all_model_results,
        "models_agree": models_agree,
        "uncertainty_level": uncertainty_level,
        "warnings": warnings,
        "limitation_note": DATASET_LIMITATION_NOTE,
        "input_stats": {
            "raw_word_count": combined_raw_words,
            "cleaned_word_count": cleaned_words,
            "has_title": bool(raw_title),
            "has_body": bool(raw_text),
            "active_tfidf_features": active_features,
            "unique_candidate_terms": vocab_stats["unique_candidate_terms"],
            "matched_unigrams": vocab_stats["matched_unigrams"],
            "vocab_overlap_ratio": vocab_stats["overlap_ratio"],
        },
        "cleaned_text_preview": cleaned_text[:300],
    }


def _print_case(name: str, result: dict[str, Any]) -> None:
    print(f"\n{'-' * 65}")
    print(f"TEST CASE: {name}")
    print(f"{'-' * 65}")
    if not result["is_valid"]:
        print(f"  Rejected safely: {result['error']}")
        return

    primary = result["primary_prediction"]
    lr = result["all_models"]["logistic_regression"]
    pa = result["all_models"]["passive_aggressive"]
    stats = result["input_stats"]

    print(f"  Primary Model : {primary['model_name']}")
    print(f"  Prediction    : {primary['predicted_class']} | {primary['score_display']}")
    print(
        f"  Comparison    : LR -> {lr['predicted_class']} ({lr['score_display']}) | "
        f"PA -> {pa['predicted_class']} ({pa['score_display']})"
    )
    print(
        f"  Words (raw/clean): {stats['raw_word_count']}/{stats['cleaned_word_count']} | "
        f"Active TF-IDF features: {stats['active_tfidf_features']} | "
        f"Vocab overlap: {stats['vocab_overlap_ratio'] * 100:.0f}%"
    )
    print(f"  Uncertainty   : {result['uncertainty_level']} | Models agree: {result['models_agree']}")

    fake_terms = [x["term"] for x in primary["contributions"]["fake_signals"][:5]]
    real_terms = [x["term"] for x in primary["contributions"]["real_signals"][:5]]
    print(f"  Top Fake-leaning terms: {', '.join(fake_terms) or 'none'}")
    print(f"  Top Real-leaning terms: {', '.join(real_terms) or 'none'}")

    if result["warnings"]:
        print("  Warnings:")
        for warning in result["warnings"]:
            print(f"    - {warning}")


def main() -> None:
    """Run local smoke tests covering normal inputs and tricky edge cases."""
    print("Loading saved ML artifacts...")
    artifacts = load_artifacts()
    print(
        f"Loaded successfully! Default best model: {artifacts['metrics']['best_model_name']}"
    )

    test_cases: list[tuple[str, str, str]] = [
        ("1. Empty input", "", ""),
        ("2. Symbols/URL only", "", "https://example.com 12345 !!!"),
        ("3. Very short text", "", "Shocking secret revealed! Watch video now!"),
    ]

    # Load 1 known Fake and 1 known Real article from cleaned_news.csv if available
    cleaned_csv = get_project_root() / "data" / "cleaned_news.csv"
    if cleaned_csv.exists():
        df = pd.read_csv(cleaned_csv)
        fake_row = df[df["label"] == 0].iloc[0]
        real_row = df[df["label"] == 1].iloc[0]
        test_cases.append(
            ("4. Known dataset Fake article", str(fake_row["title"]), str(fake_row["text"]))
        )
        test_cases.append(
            ("5. Known dataset Real article", str(real_row["title"]), str(real_row["text"]))
        )

    test_cases.extend(
        [
            (
                "6. Unseen neutral article",
                "City council approves transit funding for new rail line",
                (
                    "The city council voted Tuesday to approve a five-year municipal bond "
                    "package that funds upgrades to commuter rail stations and electric bus "
                    "depots. Officials said construction will begin next spring after "
                    "environmental reviews conclude. Transit agency directors stated the "
                    "plan will reduce delays during peak commuting hours."
                ),
            ),
            (
                "7. Misleading headline + neutral body",
                "EXPOSED: Government secretly bans ALL cars overnight, SHOCKING video proof!",
                (
                    "The transportation ministry said Thursday it updated emissions inspection "
                    "standards for commercial diesel trucks registered before 2010. A "
                    "spokesperson stated that private passenger vehicles are not affected by "
                    "the rule, which takes effect gradually over three years after public "
                    "comment periods closed on Monday."
                ),
            ),
            (
                "8. Factual tone + emotional language",
                "Families devastated as historic wildfire destroys mountain homes",
                (
                    "Residents broke down in tears on Friday as firefighters battled an "
                    "unprecedented blaze across the valley. The horrifying flames consumed "
                    "dozens of buildings overnight, leaving communities heartbroken and angry "
                    "over slow evacuation alerts. Emergency officials said more than 1,200 "
                    "people remain in temporary shelters as containment reached 35 percent."
                ),
            ),
            (
                "9. Very long article (>1,500 words)",
                "Regional energy grid faces seasonal demand shifts",
                " ".join(
                    [
                        "Energy regulators said Wednesday that regional utilities are "
                        "expanding battery storage facilities to stabilize electricity "
                        "prices during peak summer months. Grid operators published updated "
                        "forecasts showing higher demand from data centers and electric "
                        "vehicle charging stations across several states."
                    ]
                    * 45
                ),
            ),
        ]
    )

    for name, title, body in test_cases:
        result = predict_article(text=body, title=title, artifacts=artifacts)
        _print_case(name, result)


if __name__ == "__main__":
    main()
