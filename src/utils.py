from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any
from fpdf import FPDF

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HISTORY_PATH = PROJECT_ROOT / "data" / "analysis_history.json"
MAX_HISTORY_ITEMS = 25

# Replace smart punctuation so built-in PDF Helvetica font never crashes
CHAR_REPLACEMENTS = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "--",
    "\u2022": "-",
    "\u2026": "...",
    "\u00a0": " ",
}


def load_history(path: Path = HISTORY_PATH) -> list[dict[str, Any]]:
    """Read saved analysis history from disk. Returns empty list if missing/corrupt."""
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def save_history_entry(
    title: str,
    text: str,
    source: str,
    ml_res: dict[str, Any],
    ai_res: dict[str, Any] | None,
    path: Path = HISTORY_PATH,
) -> dict[str, Any]:
    """Add one check to the top of analysis_history.json (keeps latest 25)."""
    primary = ml_res["primary_prediction"]
    ai_ok = bool(ai_res and ai_res.get("available"))
    ai_data = ai_res["data"] if ai_ok and ai_res else None

    if ai_res is None:
        ai_status = "Skipped"
    elif not ai_ok:
        ai_status = "Unavailable"
    else:
        ai_status = ai_data["ml_model_assessment"] if ai_data else "Unavailable"

    clean_title = (title or "").strip() or (text or "").strip()[:70] + "..."
    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "source": source or "Pasted text",
        "title": clean_title[:100],
        "model": primary["model_name"],
        "prediction": primary["predicted_class"],
        "score": primary["score_display"],
        "uncertainty": ml_res["uncertainty_level"],
        "ai_review": ai_status,
        "summary": (ai_data["summary"][:220] if ai_data else ""),
    }

    history = load_history(path)
    history.insert(0, entry)
    history = history[:MAX_HISTORY_ITEMS]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
    return entry


def clear_history(path: Path = HISTORY_PATH) -> None:
    """Delete the saved history file if it exists."""
    if path.exists():
        path.unlink()


def safe_pdf_text(text: Any) -> str:
    """Convert text safely to Latin-1 for standard fpdf2 core fonts."""
    out = str(text or "")
    for bad, good in CHAR_REPLACEMENTS.items():
        out = out.replace(bad, good)
    return out.encode("latin-1", errors="replace").decode("latin-1")


def generate_pdf_report(
    title: str,
    source: str,
    ml_res: dict[str, Any],
    ai_res: dict[str, Any] | None,
) -> bytes:
    """Generate a clean, downloadable PDF summary of one analysis."""
    primary = ml_res["primary_prediction"]
    stats = ml_res["input_stats"]
    ai_ok = bool(ai_res and ai_res.get("available"))
    ai_data = ai_res["data"] if ai_ok and ai_res else None

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    def write_heading(label: str) -> None:
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(30, 58, 95)
        pdf.set_x(pdf.l_margin)
        pdf.cell(pdf.epw, 8, safe_pdf_text(label), new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(30, 30, 30)

    def write_body(text: str, style: str = "", size: int = 10) -> None:
        pdf.set_font("Helvetica", style, size)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 6, safe_pdf_text(text), new_x="LMARGIN", new_y="NEXT")

    # Header
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(20, 28, 40)
    pdf.cell(pdf.epw, 10, "News Analyzer Report", new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(95, 105, 120)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    pdf.cell(pdf.epw, 6, safe_pdf_text(f"Generated: {timestamp} | Source: {source or 'Pasted text'}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    write_body(
        "Important: Results reflect writing-style patterns from the 2015-2018 ISOT news dataset "
        "and AI text review. This report is NOT a definitive fact-check.",
        style="I",
        size=9,
    )

    # Article title
    write_heading("Article Headline")
    write_body(title.strip() or "(No headline provided)")

    # ML section
    write_heading("1. Machine Learning Style Check")
    write_body(f"Model: {primary['model_name']}")
    write_body(f"Predicted Pattern: {primary['predicted_class']}  |  Score: {primary['score_display']}")
    write_body(f"Uncertainty Level: {ml_res['uncertainty_level']}  |  Models Agree: {'Yes' if ml_res['models_agree'] else 'No'}")
    write_body(
        f"Input Stats: {stats['raw_word_count']} raw words, {stats['cleaned_word_count']} cleaned words, "
        f"{stats['vocab_overlap_ratio'] * 100:.0f}% word overlap"
    )

    if ml_res["warnings"]:
        write_body("Warnings:", style="B")
        for w in ml_res["warnings"]:
            write_body(f"- {w}", size=9)

    fake_terms = [x["term"] for x in primary["contributions"].get("fake_signals", [])[:5]]
    real_terms = [x["term"] for x in primary["contributions"].get("real_indicators", primary["contributions"].get("real_signals", []))[:5]]
    write_body(f"Top Fake-leaning words: {', '.join(fake_terms) or 'none'}", size=9)
    write_body(f"Top Real-leaning words: {', '.join(real_terms) or 'none'}", size=9)

    # Gemini section
    write_heading("2. Independent Gemini AI Review")
    if ai_res is None:
        write_body("AI review was skipped for this check.")
    elif not ai_ok or not ai_data:
        write_body(ai_res.get("error_message", "AI review was unavailable."))
    else:
        write_body(f"Model: {ai_res['model_name']}  |  Assessment: {ai_data['ml_model_assessment']}")
        write_body("Summary:", style="B")
        write_body(ai_data["summary"])
        write_body("Why the ML Model Leaned This Way:", style="B")
        write_body(ai_data["ml_explanation"])
        write_body("Headline vs. Article Check:", style="B")
        write_body(ai_data["headline_body_check"])
        write_body("Tone:", style="B")
        write_body(ai_data["writing_style_tone"])

        suspicious = ai_data.get("suspicious_language", [])
        if suspicious:
            write_body("Suspicious or Emotional Language:", style="B")
            for item in suspicious:
                write_body(f'- "{item["phrase"]}" - {item["reason"]}', size=9)

        claims = ai_data.get("claims_to_verify", [])
        if claims:
            write_body("Claims Requiring Verification:", style="B")
            for idx, item in enumerate(claims, start=1):
                write_body(f"{idx}. {item['claim']}", size=9)
                write_body(f"   How to verify: {item['how_to_verify']}", size=9)

        write_body(f"Uncertainty Note: {ai_data['uncertainty_note']}", style="I", size=9)

    return bytes(pdf.output())


def main() -> None:
    """Smoke-test PDF generation with smart quotes and dashes."""
    try:
        from src.prediction import load_artifacts, predict_article
    except ImportError:
        from prediction import load_artifacts, predict_article

    artifacts = load_artifacts()
    sample = predict_article(
        title="City council’s transit bond — update",
        text="Officials said Tuesday they approved a five-year municipal bond for commuter rail upgrades.",
        artifacts=artifacts,
    )
    pdf_bytes = generate_pdf_report("City council’s transit bond — update", "Pasted text", sample, None)
    print(f"PDF generated successfully: {len(pdf_bytes):,} bytes")
    print(f"Current saved history entries: {len(load_history())}")


if __name__ == "__main__":
    main()
