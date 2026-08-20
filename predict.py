"""
predict.py
------------
PART 1 of the project: News Headline Verification.

Loads the trained ML model + vectorizer and combines its prediction
with live verification (verify.py) into a final verdict of:
    TRUE          - corroborated by trusted live sources
    FALSE         - style model flagged it AND no live corroboration found
    MISLEADING    - some signals conflict (e.g. style model says fake,
                     but some live coverage exists) or the ML confidence
                     is very low (near the decision boundary)
    UNVERIFIED    - no live coverage found and no strong style signal
                     either way; genuinely unknown, not "probably fake"

Every result includes a 0-100 confidence score and links for manual
verification (PART 2).

CLI usage:
    python predict.py "Some headline or article text here"
"""

import sys
import pickle

from preprocess import clean_text
from verify import verify_claim, build_manual_verification_links


def load_model(model_path="model.pkl", vec_path="vectorizer.pkl"):
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(vec_path, "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer


def _ml_prediction(text: str, model, vectorizer) -> dict:
    """Raw prediction from the trained ML model (style/pattern based)."""
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]
    label = "FAKE" if pred == 1 else "REAL"

    score = None
    if hasattr(model, "decision_function"):
        score = float(model.decision_function(vec)[0])

    return {"label": label, "score": score}


def _ml_confidence_pct(ml_score) -> float:
    """Map the raw decision_function score to a rough 0-100 confidence.

    The raw score is unbounded, so this uses a simple saturating scale:
    a score of 0 -> 50% (pure guess, right at the boundary), growing
    toward 100% as |score| increases, capped at a score of 3.0.
    This is a readability aid for the UI, not a calibrated probability.
    """
    if ml_score is None:
        return 50.0
    scale = min(abs(ml_score), 3.0) / 3.0  # 0 to 1
    return round(50.0 + scale * 50.0, 1)


def predict_news(text: str, model, vectorizer, use_verification: bool = True) -> dict:
    """Hybrid prediction: ML model signal + live verification signal.

    Returns a dict with:
        ml_label, ml_score            - the raw ML model result
        verification                   - full dict from verify_claim()
        final_label                    - TRUE / FALSE / MISLEADING / UNVERIFIED
        confidence_pct                  - 0-100 confidence in final_label
        final_reasoning                - short human-readable explanation
        manual_links                    - dict of {site name: url} for self-verification
    """
    ml_result = _ml_prediction(text, model, vectorizer)

    verification = None
    if use_verification:
        verification = verify_claim(text)

    final_label, confidence_pct, reasoning, source = _combine_signals(ml_result, verification)

    return {
        # backwards-compatible keys
        "label": final_label,
        "score": ml_result["score"],
        # detailed breakdown
        "ml_label": ml_result["label"],
        "ml_score": ml_result["score"],
        "verification": verification,
        "final_label": final_label,
        "confidence_pct": confidence_pct,
        "final_reasoning": reasoning,
        "source": source,
        "manual_links": build_manual_verification_links(text),
    }


def _combine_signals(ml_result: dict, verification: dict) -> tuple:
    """Combine the ML style signal with live corroboration into a
    TRUE / FALSE / MISLEADING / UNVERIFIED verdict + confidence.

    Live corroboration is trusted more than the style model when they
    disagree, since the ML model has no knowledge of current events or
    non-US news and can be confidently wrong.
    """
    ml_label = ml_result["label"]
    ml_conf = _ml_confidence_pct(ml_result["score"])
    ml_low_confidence = ml_conf < 65  # near the decision boundary

    if verification is None or not verification.get("checked"):
        # No live verification available at all.
        reason_prefix = f"Live verification unavailable ({verification['error'] if verification else 'disabled'})."
        if ml_low_confidence:
            return (
                "UNVERIFIED", round(ml_conf * 0.7, 1),
                f"{reason_prefix} The style model's own confidence is also low, "
                f"so this claim could not be reliably classified.",
                "ml_fallback",
            )
        label = "FALSE" if ml_label == "FAKE" else "TRUE"
        return (
            label, ml_conf,
            f"{reason_prefix} Falling back to the style-based model only, which may "
            f"be unreliable for current events or non-US news.",
            "ml_fallback",
        )

    verdict = verification["verdict"]

    if verdict == "corroborated":
        return (
            "TRUE", min(95.0, 70.0 + verification["trusted_count"] * 5),
            f"Corroborated by {verification['trusted_count']} trusted news source(s) "
            f"({', '.join(verification['sources'][:3])}). Treated as TRUE regardless of "
            f"the style model's output ({ml_label}).",
            "verified",
        )

    if verdict == "some_coverage":
        if ml_label == "FAKE":
            # signals actively disagree -> flag as misleading, not a clean verdict
            return (
                "MISLEADING", 55.0,
                f"Found {verification['article_count']} related articles, but not from a "
                f"strongly trusted source, while the style model flagged this as FAKE. "
                f"Signals disagree — treat with caution and verify manually.",
                "verified",
            )
        return (
            "TRUE", 65.0,
            f"Found {verification['article_count']} related articles, though not from a "
            f"strongly trusted source. Leaning TRUE, but with lower confidence.",
            "verified",
        )

    if verdict == "no_coverage":
        if ml_low_confidence:
            return (
                "UNVERIFIED", round(ml_conf * 0.7, 1),
                "No live news coverage found, and the style model's own confidence is "
                "low. This claim could not be reliably classified — it may be old, "
                "niche, very recent, or genuinely unclear.",
                "ml_fallback",
            )
        label = "FALSE" if ml_label == "FAKE" else "TRUE"
        return (
            label, ml_conf,
            "No live news coverage found for this claim. This does not confirm it's "
            f"false — it may simply be old, niche, or very recent. Falling back to "
            f"the style model's result.",
            "ml_fallback",
        )

    # limited_coverage, no_query, error, no_api_key, etc.
    return (
        "UNVERIFIED", round(ml_conf * 0.6, 1),
        f"Live verification was inconclusive ({verdict}). Falling back to the style "
        f"model's result with reduced confidence.",
        "ml_fallback",
    )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python predict.py "headline or article text"')
        sys.exit(1)

    text = " ".join(sys.argv[1:])
    model, vectorizer = load_model()
    result = predict_news(text, model, vectorizer)

    print(f"ML model says:        {result['ml_label']} (score: {result['ml_score']})")
    if result["verification"]:
        v = result["verification"]
        print(f"Live verification:    {v['verdict']} ({v['article_count']} articles, {v['trusted_count']} trusted)")
    print(f"\nFinal verdict:        {result['final_label']}  (confidence: {result['confidence_pct']}%)")
    print(f"Reasoning:             {result['final_reasoning']}")
    print("\nManually verify yourself:")
    for label, url in result["manual_links"].items():
        print(f"  {label}: {url}")
