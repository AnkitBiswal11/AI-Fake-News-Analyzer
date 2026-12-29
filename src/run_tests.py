from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.article_extractor import extract_article_from_url
from src.gemini_service import analyze_with_gemini
from src.prediction import load_artifacts, predict_article
from src.utils import clear_history, generate_pdf_report, load_history, save_history_entry

passed = 0
failed = 0
skipped = 0


def check(name: str, condition: bool, details: str = "") -> None:
    """Record and print one PASS/FAIL test result."""
    global passed, failed
    if condition:
        passed += 1
        status = "PASS"
    else:
        failed += 1
        status = "FAIL"
    suffix = f" | {details}" if details else ""
    print(f"[{status}] {name}{suffix}")


def skip(name: str, reason: str) -> None:
    """Record a skipped check (e.g., when optional CSV or --live flag is absent)."""
    global skipped
    skipped += 1
    print(f"[SKIP] {name} | {reason}")


def main() -> None:
    run_live_gemini = "--live" in sys.argv

    print("=" * 68)
    print("AI FAKE NEWS & MISINFORMATION ANALYZER — TEST SUITE")
    print(f"Live Gemini tests: {'ON (--live)' if run_live_gemini else 'OFF (add --live to enable)'}")
    print("=" * 68)

    artifacts = load_artifacts()

    # 1. Known dataset articles (Fake & Real from data/cleaned_news.csv)
    cleaned_csv = PROJECT_ROOT / "data" / "cleaned_news.csv"
    if cleaned_csv.exists():
        df = pd.read_csv(cleaned_csv)
        fake_row = df[df["label"] == 0].iloc[0]
        real_row = df[df["label"] == 1].iloc[0]

        res_fake = predict_article(str(fake_row["text"]), str(fake_row["title"]), artifacts=artifacts)
        check(
            "1a. Known dataset Fake article",
            res_fake["is_valid"]
            and res_fake["primary_prediction"]["predicted_class"] == "Fake"
            and "not a definitive fact-check" in res_fake["limitation_note"].lower(),
            f"{res_fake['primary_prediction']['predicted_class']} | {res_fake['primary_prediction']['score_display']}",
        )

        res_real = predict_article(str(real_row["text"]), str(real_row["title"]), artifacts=artifacts)
        check(
            "1b. Known dataset Real article",
            res_real["is_valid"]
            and res_real["primary_prediction"]["predicted_class"] == "Real",
            f"{res_real['primary_prediction']['predicted_class']} | {res_real['primary_prediction']['score_display']}",
        )
    else:
        skip("1. Known dataset articles", "data/cleaned_news.csv not found locally")

    # 2. Unseen neutral article
    unseen_title = "City council approves transit funding for new rail line"
    unseen_body = (
        "The city council voted Tuesday to approve a five-year municipal bond package "
        "that funds upgrades to commuter rail stations and electric bus depots. "
        "Officials said construction will begin next spring after environmental reviews "
        "conclude. Transit agency directors stated the plan will reduce delays during "
        "peak commuting hours."
    )
    res_unseen = predict_article(unseen_body, unseen_title, artifacts=artifacts)
    check(
        "2. Unseen article",
        res_unseen["is_valid"]
        and "not a definitive fact-check" in res_unseen["limitation_note"].lower(),
        f"{res_unseen['primary_prediction']['predicted_class']} | uncertainty={res_unseen['uncertainty_level']}",
    )

    # 3. Very short text
    res_short = predict_article("Shocking secret revealed! Watch video now!", "", artifacts=artifacts)
    check(
        "3. Very short text flags High uncertainty",
        res_short["is_valid"]
        and res_short["uncertainty_level"] == "High"
        and any("short" in w.lower() for w in res_short["warnings"]),
        f"uncertainty={res_short['uncertainty_level']} | warnings={len(res_short['warnings'])}",
    )

    # 4. Empty input (and symbols/URL-only input)
    res_empty = predict_article("", "", artifacts=artifacts)
    check(
        "4a. Empty input rejected safely",
        not res_empty["is_valid"] and bool(res_empty.get("error")),
        res_empty.get("error", ""),
    )

    res_noise = predict_article("https://example.com 12345 !!!", "", artifacts=artifacts)
    check(
        "4b. URL/symbols-only input rejected safely",
        not res_noise["is_valid"] and bool(res_noise.get("error")),
        res_noise.get("error", ""),
    )

    # 5. Long article (>1,500 words) + PDF export check
    long_title = "Regional energy grid faces seasonal demand shifts"
    long_body = " ".join(
        [
            "Energy regulators said Wednesday that regional utilities are expanding battery "
            "storage facilities to stabilize electricity prices during peak summer months. "
            "Grid operators published updated forecasts showing higher demand from data "
            "centers and electric vehicle charging stations across several states."
        ]
        * 45
    )
    res_long = predict_article(long_body, long_title, artifacts=artifacts)
    check(
        "5. Long article flags warning",
        res_long["is_valid"]
        and res_long["input_stats"]["raw_word_count"] > 1500
        and res_long["uncertainty_level"] in ("Moderate", "High")
        and any("long" in w.lower() for w in res_long["warnings"]),
        f"words={res_long['input_stats']['raw_word_count']:,} | uncertainty={res_long['uncertainty_level']}",
    )

    # 6. Misleading headline + neutral body
    mislead_title = "EXPOSED: Government secretly bans ALL cars overnight, SHOCKING video proof!"
    mislead_body = (
        "The transportation ministry said Thursday it updated emissions inspection standards "
        "for commercial diesel trucks registered before 2010. A spokesperson stated that "
        "private passenger vehicles are not affected by the rule, which takes effect "
        "gradually over three years after public comment periods closed on Monday."
    )
    res_mislead = predict_article(mislead_body, mislead_title, artifacts=artifacts)
    check(
        "6a. Misleading headline + neutral body (ML)",
        res_mislead["is_valid"]
        and res_mislead["uncertainty_level"] in ("Moderate", "High"),
        f"{res_mislead['primary_prediction']['predicted_class']} | "
        f"{res_mislead['primary_prediction']['score_display']} | "
        f"uncertainty={res_mislead['uncertainty_level']}",
    )

    # 7. Factual report with emotional language
    emo_title = "Families devastated as historic wildfire destroys mountain homes"
    emo_body = (
        "Residents broke down in tears on Friday as firefighters battled an unprecedented "
        "blaze across the valley. The horrifying flames consumed dozens of buildings "
        "overnight, leaving communities heartbroken and angry over slow evacuation alerts. "
        "Emergency officials said more than 1,200 people remain in temporary shelters as "
        "containment reached 35 percent."
    )
    res_emo = predict_article(emo_body, emo_title, artifacts=artifacts)
    check(
        "7. Factual report with emotional language (ML)",
        res_emo["is_valid"] and len(res_emo["all_models"]) == 2,
        f"{res_emo['primary_prediction']['predicted_class']} | {res_emo['primary_prediction']['score_display']}",
    )

    # 8. Article with unsupported claims
    claim_title = "Miracle herb cures all chronic diseases in 48 hours, insiders reveal"
    claim_body = (
        "An unnamed group of retired scientists claims a rare backyard weed completely "
        "eliminates heart disease, diabetes, and cancer in two days with zero side effects. "
        "They allege global pharmaceutical firms paid regulators $90 billion last month to "
        "suppress the discovery, though no published clinical trial or regulatory filing "
        "is cited in the report."
    )
    res_claim = predict_article(claim_body, claim_title, artifacts=artifacts)
    check(
        "8a. Article with unsupported claims (ML)",
        res_claim["is_valid"],
        f"{res_claim['primary_prediction']['predicted_class']} | {res_claim['primary_prediction']['score_display']}",
    )

    # 9. Gemini API failure fallback (simulated invalid key)
    fail_ai = analyze_with_gemini(
        text=mislead_body,
        title=mislead_title,
        ml_result=res_mislead,
        api_key="INVALID_KEY_FOR_FAILURE_TEST",
    )
    check(
        "9. Gemini API failure handled gracefully",
        not fail_ai["available"]
        and fail_ai["error_type"] == "auth_error"
        and bool(fail_ai["error_message"]),
        f"error_type={fail_ai['error_type']}",
    )

    # Optional live Gemini checks (run with --live)
    if run_live_gemini:
        live_mislead = analyze_with_gemini(mislead_body, mislead_title, res_mislead)
        if live_mislead["available"] and live_mislead["data"]:
            data = live_mislead["data"]
            check(
                "6b. Live Gemini on misleading headline",
                bool(data["summary"]) and bool(data["uncertainty_note"]),
                f"verdict={data['ml_model_assessment']} | flags={len(data['suspicious_language'])}",
            )
        else:
            check(
                "6b. Live Gemini on misleading headline",
                False,
                live_mislead.get("error_message", "API unavailable"),
            )

        live_claims = analyze_with_gemini(claim_body, claim_title, res_claim)
        if live_claims["available"] and live_claims["data"]:
            data = live_claims["data"]
            check(
                "8b. Live Gemini flags unsupported claims",
                len(data["claims_to_verify"]) >= 1 and bool(data["uncertainty_note"]),
                f"claims={len(data['claims_to_verify'])} | verdict={data['ml_model_assessment']}",
            )
        else:
            check(
                "8b. Live Gemini flags unsupported claims",
                False,
                live_claims.get("error_message", "API unavailable"),
            )
    else:
        skip("6b & 8b. Live Gemini checks", "Run 'python src/run_tests.py --live' to include API calls")

    # 10. Invalid URLs
    bad_urls = [
        ("empty", ""),
        ("missing scheme", "not-a-valid-url"),
        ("ftp scheme", "ftp://example.com/news"),
        ("localhost", "http://localhost:8501/"),
        ("private IP", "http://127.0.0.1/test"),
        ("unreachable domain", "https://this-domain-does-not-exist-12345.invalid/story"),
    ]
    all_blocked = True
    failed_case = ""
    for label, url in bad_urls:
        out = extract_article_from_url(url)
        if out["ok"] or not out.get("error"):
            all_blocked = False
            failed_case = label
            break
    check(
        "10. Invalid URLs rejected safely (6 cases)",
        all_blocked,
        "All blocked with readable messages" if all_blocked else f"Failed on: {failed_case}",
    )

    # Bonus: PDF export (even when Gemini failed) + temporary history save/load/clear
    pdf_bytes = generate_pdf_report(long_title, "Long test", res_long, fail_ai)
    check(
        "11a. PDF report generates cleanly on long article + Gemini failure",
        pdf_bytes.startswith(b"%PDF") and len(pdf_bytes) > 500,
        f"{len(pdf_bytes):,} bytes",
    )

    temp_history = PROJECT_ROOT / "data" / "_temp_test_history.json"
    try:
        save_history_entry(unseen_title, unseen_body, "Test suite", res_unseen, fail_ai, path=temp_history)
        loaded = load_history(path=temp_history)
        clear_history(path=temp_history)
        after_clear = load_history(path=temp_history)
        check(
            "11b. History save, load, and clear (temp file)",
            len(loaded) == 1 and len(after_clear) == 0,
            "Real analysis_history.json untouched",
        )
    finally:
        if temp_history.exists():
            temp_history.unlink()

    print("=" * 68)
    print(f"SUMMARY: {passed} passed | {failed} failed | {skipped} skipped")
    print("=" * 68)

    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
