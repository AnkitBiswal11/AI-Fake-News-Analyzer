from __future__ import annotations

from pathlib import Path
import sys
from typing import Any
import pandas as pd
import streamlit as st

# Make sure Python can import from src/
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.article_extractor import extract_article_from_url
from src.charts import (
    COLOR_FAKE,
    COLOR_REAL,
    make_confusion_matrix_chart,
    make_model_comparison_chart,
    make_score_scale,
    make_top_words_chart,
    make_word_impact_chart,
)
from src.gemini_service import analyze_with_gemini, get_api_key, get_model_name
from src.prediction import PA_BORDERLINE_MARGIN, load_artifacts, predict_article
from src.utils import clear_history, generate_pdf_report, load_history, save_history_entry

# Built-in examples for quick testing
SAMPLES: dict[str, tuple[str, str]] = {
    "Misleading headline, calm article": (
        "EXPOSED: Government secretly bans ALL cars overnight, SHOCKING video proof!",
        "The transportation ministry said Thursday it updated emissions inspection standards "
        "for commercial diesel trucks registered before 2010. A spokesperson stated that private "
        "passenger vehicles are not affected by the rule, which takes effect gradually over "
        "three years after public comment periods closed on Monday.",
    ),
    "Real-sounding story, emotional words": (
        "Families devastated as historic wildfire destroys mountain homes",
        "Residents broke down in tears on Friday as firefighters battled an unprecedented blaze "
        "across the valley. The horrifying flames consumed dozens of buildings overnight, leaving "
        "communities heartbroken and angry over slow evacuation alerts. Emergency officials said "
        "more than 1,200 people remain in temporary shelters as containment reached 35 percent.",
    ),
    "Big claims with no proof": (
        "Miracle herb cures all chronic diseases in 48 hours, insiders reveal",
        "An unnamed group of retired scientists claims a rare backyard weed completely eliminates "
        "heart disease, diabetes, and cancer in two days with zero side effects. They allege "
        "global pharmaceutical firms paid regulators $90 billion last month to suppress the "
        "discovery, though no published clinical trial or regulatory filing is cited in the report.",
    ),
    "Normal local news report": (
        "City council approves transit funding for new rail line",
        "The city council voted Tuesday to approve a five-year municipal bond package that funds "
        "upgrades to commuter rail stations and electric bus depots. Officials said construction "
        "will begin next spring after environmental reviews conclude. Transit agency directors "
        "stated the plan will reduce delays during peak commuting hours.",
    ),
    "Very short text": ("", "Shocking secret revealed! Watch video now!"),
}

MODEL_NAMES = {
    "passive_aggressive": "Passive Aggressive (Default)",
    "logistic_regression": "Logistic Regression",
}

AI_VERDICT = {
    "Agrees with ML pattern": "Agrees",
    "Partially agrees": "Partly agrees",
    "Disagrees with ML pattern": "Disagrees",
    "Uncertain": "Unsure",
}

NO_TOOLBAR = {"displayModeBar": False}


@st.cache_resource(show_spinner="Loading models...")
def get_models() -> dict[str, Any]:
    return load_artifacts()


def get_secret(key: str) -> str | None:
    try:
        return str(st.secrets[key]).strip() or None
    except Exception:
        return None


def load_sample() -> None:
    choice = st.session_state.get("sample_choice")
    if not choice:
        return
    title, body = SAMPLES[choice]
    st.session_state["headline"] = title
    st.session_state["article_body"] = body
    st.session_state["source_label"] = f"Sample: {choice}"
    st.session_state["fetch_status"] = None
    st.session_state["last_result"] = None


def fetch_url() -> None:
    url = st.session_state.get("url_input", "").strip()
    res = extract_article_from_url(url)
    if not res["ok"]:
        st.session_state["fetch_status"] = ("error", res["error"])
        return
    st.session_state["headline"] = res["title"]
    st.session_state["article_body"] = res["text"]
    st.session_state["source_label"] = res["url"]
    st.session_state["sample_choice"] = None
    st.session_state["last_result"] = None
    st.session_state["fetch_status"] = ("success", f"Loaded {res['word_count']:,} words from URL.")


def clear_inputs() -> None:
    st.session_state["sample_choice"] = None
    st.session_state["url_input"] = ""
    st.session_state["headline"] = ""
    st.session_state["article_body"] = ""
    st.session_state["source_label"] = "Pasted text"
    st.session_state["fetch_status"] = None
    st.session_state["last_result"] = None


def short_score_text(primary: dict[str, Any]) -> str:
    label = primary["predicted_class"].lower()
    if primary["score_type"] == "probability":
        return f"{round(primary['score_value'] * 100)}% match to {label} style"
    margin = primary["score_value"]
    if abs(margin) < PA_BORDERLINE_MARGIN:
        return f"Very close call ({margin:+.2f})"
    return f"Leans {label} ({margin:+.2f})"


def show_results(saved: dict[str, Any]) -> None:
    ml_res = saved["ml"]
    ai_res = saved["ai"]
    primary = ml_res["primary_prediction"]
    stats = ml_res["input_stats"]
    ai_ok = bool(ai_res and ai_res.get("available"))
    ai = ai_res["data"] if ai_ok and ai_res else None

    # 1. Top summary card + visual Fake <-> Real track
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        style_text = "Borderline" if primary["is_borderline"] else f"{primary['predicted_class']} style"
        c1.metric("Writing Style", style_text)
        c1.caption(short_score_text(primary))

        rel_map = {
            "High": ("Low", "Close call or short text"),
            "Moderate": ("Medium", "Double-check carefully"),
            "Low": ("Fair", "Clearer style match"),
        }
        rel_val, rel_note = rel_map.get(ml_res["uncertainty_level"], ("Medium", ""))
        c2.metric("How Reliable?", rel_val)
        c2.caption(rel_note)

        if ai_res is None:
            c3.metric("AI Review", "Skipped")
            c3.caption("Checkbox was off")
        elif not ai_ok:
            c3.metric("AI Review", "Unavailable")
            c3.caption("Style check still ran")
        else:
            c3.metric("AI Review", AI_VERDICT.get(ai["ml_model_assessment"], "Review") if ai else "Review")
            c3.caption("Independent text check")

        st.plotly_chart(make_score_scale(primary), width="stretch", config=NO_TOOLBAR, key="score_scale")

    col_note, col_dl = st.columns([3.0, 1.1], vertical_alignment="center")
    col_note.caption("Checks writing patterns from 2015-2018 news articles -- not whether the story is actually true.")
    col_dl.download_button(
        "Download PDF Report",
        data=saved["pdf"],
        file_name="news_analysis_report.pdf",
        mime="application/pdf",
    )

    if ml_res["warnings"]:
        st.warning("\n".join(f"- {w}" for w in ml_res["warnings"]))

    if ai_res is not None and not ai_ok:
        st.info(ai_res.get("error_message", "AI review is temporarily unavailable."))

    # 2. Gemini summary, tone, suspicious phrasing, and claims
    if ai:
        st.subheader("Quick Summary")
        st.write(ai["summary"])

        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("**Headline vs. article**")
            st.write(ai["headline_body_check"])
            st.markdown("**Tone**")
            st.write(ai["writing_style_tone"])
        with right:
            st.markdown("**Words or phrases to watch**")
            if ai["suspicious_language"]:
                for item in ai["suspicious_language"]:
                    st.markdown(f'- **"{item["phrase"]}"** - {item["reason"]}')
            else:
                st.write("No obvious clickbait wording stood out.")

        st.markdown("**Claims to double-check**")
        if ai["claims_to_verify"]:
            for i, item in enumerate(ai["claims_to_verify"], start=1):
                st.markdown(f"{i}. **{item['claim']}**  \n   *How to check:* {item['how_to_verify']}")
        else:
            st.write("No specific facts were found to double-check.")
        st.divider()

    # 3. Words pushing this article's ML score
    st.subheader("Words that moved the score")
    if ai:
        st.write(ai["ml_explanation"])

    word_chart = make_word_impact_chart(primary)
    if word_chart:
        with st.container(border=True):
            st.plotly_chart(word_chart, width="stretch", config=NO_TOOLBAR, key="word_chart")
    else:
        st.write("Not enough recognizable words to draw a chart.")

    # 4. Technical details kept out of the way
    with st.expander("Technical details & model comparison"):
        rows = [
            {
                "Model": MODEL_NAMES.get(k, v["model_name"]),
                "Result": v["predicted_class"],
                "Raw Score": v["score_display"],
                "Borderline": "Yes" if v["is_borderline"] else "No",
            }
            for k, v in ml_res["all_models"].items()
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Raw words", f"{stats['raw_word_count']:,}")
        m2.metric("Cleaned words", f"{stats['cleaned_word_count']:,}")
        m3.metric("Matched terms", f"{stats['active_tfidf_features']:,}")
        m4.metric("Word overlap", f"{stats['vocab_overlap_ratio'] * 100:.0f}%")
        st.caption(f"Source: {saved['source']}")
        if ai and ai_res:
            st.caption(f"AI model: `{ai_res['model_name']}` - {ai['uncertainty_note']}")
        st.code(ml_res["cleaned_text_preview"] or "(empty)", language="text")


def show_history() -> None:
    history = load_history()
    head_col, btn_col = st.columns([3.5, 1.0], vertical_alignment="center")
    head_col.subheader("Recent Checks")
    if history:
        btn_col.button("Clear History", on_click=clear_history, width="stretch")

    if not history:
        st.info("No articles checked yet. Results appear here automatically after you analyze an article.")
        return

    rows = [
        {
            "Time": item.get("timestamp", ""),
            "Headline": item.get("title", ""),
            "Source": item.get("source", ""),
            "Style Result": item.get("prediction", ""),
            "Uncertainty": item.get("uncertainty", ""),
            "AI Review": item.get("ai_review", ""),
        }
        for item in history
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption("Saved locally in data/analysis_history.json (keeps the latest 25 checks; resets if a cloud server restarts).")


def show_model_results(metrics: dict[str, Any]) -> None:
    ds = metrics["dataset_summary"]
    best = metrics["models"][metrics["best_model_key"]]
    cm = best["confusion_matrix"]

    st.subheader("How well did the models test?")
    st.caption(f"Tested on {ds['test_rows']:,} unseen articles (best model: {best['display_name']}).")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best Accuracy", f"{best['accuracy'] * 100:.1f}%")
    c2.metric("Articles Used", f"{ds['total_cleaned_rows']:,}")
    c3.metric("Test Articles", f"{ds['test_rows']:,}")
    c4.metric("Test Mistakes", f"{cm[0][1] + cm[1][0]:,}")

    with st.container(border=True):
        st.plotly_chart(make_model_comparison_chart(metrics), width="stretch", config=NO_TOOLBAR, key="cmp")

    st.subheader("Correct guesses vs. mistakes")
    st.caption("Teal tiles are correct. Red tiles are mistakes.")
    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.plotly_chart(
                make_confusion_matrix_chart(
                    metrics["models"]["passive_aggressive"]["confusion_matrix"],
                    "Passive Aggressive (Default)",
                ),
                width="stretch",
                config=NO_TOOLBAR,
                key="cm_pa",
            )
    with col2:
        with st.container(border=True):
            st.plotly_chart(
                make_confusion_matrix_chart(
                    metrics["models"]["logistic_regression"]["confusion_matrix"],
                    "Logistic Regression",
                ),
                width="stretch",
                config=NO_TOOLBAR,
                key="cm_lr",
            )

    st.subheader("Words the model learned most strongly")
    top = metrics.get("logistic_regression_top_terms", {})
    if top:
        t1, t2 = st.columns(2)
        with t1:
            with st.container(border=True):
                st.plotly_chart(
                    make_top_words_chart(top.get("fake_indicators", []), "Top Fake-style words", COLOR_FAKE),
                    width="stretch",
                    config=NO_TOOLBAR,
                    key="fake_top",
                )
        with t2:
            with st.container(border=True):
                st.plotly_chart(
                    make_top_words_chart(top.get("real_indicators", []), "Top Real-style words", COLOR_REAL),
                    width="stretch",
                    config=NO_TOOLBAR,
                    key="real_top",
                )


def show_about(metrics: dict[str, Any]) -> None:
    ds = metrics["dataset_summary"]
    st.subheader("How this app works")
    st.markdown(
        "1. **Writing style check (ML):** Compares article wording against patterns from "
        f"{ds['total_cleaned_rows']:,} cleaned news articles using TF-IDF with Passive Aggressive and Logistic Regression.\n"
        "2. **Independent AI review (Gemini):** Summarizes the story, checks headline vs. body match, "
        "flags loaded phrasing, and lists claims to double-check.\n\n"
        "**Limits:** Does not search the live web, cannot prove truth or falsehood, and was trained "
        f"on {ds['date_range']} political news (after removing duplicates, `subject`, `date`, URLs, and `Reuters` tags)."
    )


def main() -> None:
    st.set_page_config(page_title="News Analyzer", layout="wide", initial_sidebar_state="collapsed")
    st.markdown(
        "<style>.block-container { max-width: 1020px; padding-top: 2rem; } "
        "[data-testid='stMetricValue'] { font-size: 1.75rem; }</style>",
        unsafe_allow_html=True,
    )

    # Set defaults once so callbacks and reruns stay clean
    defaults = [
        ("url_input", ""),
        ("headline", ""),
        ("article_body", ""),
        ("source_label", "Pasted text"),
        ("fetch_status", None),
        ("last_result", None),
    ]
    for key, val in defaults:
        st.session_state.setdefault(key, val)

    try:
        artifacts = get_models()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    metrics = artifacts["metrics"]
    api_key = get_api_key(get_secret("GEMINI_API_KEY"))
    model_name = get_model_name(get_secret("GEMINI_MODEL"))

    with st.sidebar:
        st.subheader("Settings")
        options = list(metrics["models"].keys())
        selected = st.selectbox(
            "Style model",
            options,
            index=options.index(metrics["best_model_key"]),
            format_func=lambda k: MODEL_NAMES.get(k, k),
        )
        st.caption(f"AI summary: {'Ready' if api_key else 'Off (no API key)'}")

    st.title("News Analyzer")
    st.caption("Check an article's writing style, get a quick summary, and spot claims worth verifying.")

    tab_check, tab_history, tab_results, tab_about = st.tabs(
        ["Check Article", "History", "Model Results", "About"]
    )

    with tab_check:
        with st.container(border=True):
            s1, s2, s3 = st.columns([4.2, 1.1, 0.9], vertical_alignment="bottom")
            s1.selectbox(
                "Try an example",
                list(SAMPLES.keys()),
                index=None,
                placeholder="Choose an example...",
                key="sample_choice",
            )
            s2.button("Load", on_click=load_sample, width="stretch")
            s3.button("Clear", on_click=clear_inputs, width="stretch")

            with st.expander("Import article from a URL (optional)"):
                u1, u2 = st.columns([4.2, 1.1], vertical_alignment="bottom")
                u1.text_input(
                    "Article URL",
                    key="url_input",
                    placeholder="https://example.com/news-story",
                    label_visibility="collapsed",
                )
                u2.button("Fetch", on_click=fetch_url, width="stretch")

            status = st.session_state["fetch_status"]
            if status:
                level, msg = status
                if level == "success":
                    st.success(msg)
                else:
                    st.error(msg)

            headline = st.text_input("Headline (optional)", key="headline", placeholder="Paste the headline here")
            body = st.text_area("Article text", key="article_body", height=175, placeholder="Paste the article text here")

            a1, a2 = st.columns([2.5, 1.1], vertical_alignment="center")
            use_gemini = a1.checkbox("Include AI summary & claim check", value=True)
            clicked = a2.button("Check Article", type="primary", width="stretch")

        if clicked:
            with st.spinner("Checking writing style..."):
                ml_res = predict_article(text=body, title=headline, model_key=selected, artifacts=artifacts)

            if not ml_res["is_valid"]:
                st.session_state["last_result"] = None
                st.error(ml_res["error"])
            else:
                ai_res = None
                if use_gemini:
                    with st.spinner("Reading and summarizing..."):
                        ai_res = analyze_with_gemini(
                            text=body,
                            title=headline,
                            ml_result=ml_res,
                            api_key=api_key,
                            model_name=model_name,
                        )
                source = st.session_state["source_label"]
                pdf_bytes = generate_pdf_report(title=headline, source=source, ml_res=ml_res, ai_res=ai_res)
                save_history_entry(title=headline, text=body, source=source, ml_res=ml_res, ai_res=ai_res)
                st.session_state["last_result"] = {
                    "ml": ml_res,
                    "ai": ai_res,
                    "model": selected,
                    "title": headline,
                    "source": source,
                    "pdf": pdf_bytes,
                }

        saved = st.session_state["last_result"]
        if saved:
            if saved["model"] != selected:
                st.info("Model changed in Settings. Click **Check Article** to refresh.")
            show_results(saved)

    with tab_history:
        show_history()

    with tab_results:
        show_model_results(metrics)

    with tab_about:
        show_about(metrics)


if __name__ == "__main__":
    main()
