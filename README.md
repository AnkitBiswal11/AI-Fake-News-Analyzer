<div align="center">

<img src="./docs/banner.svg" alt="AI Fake News & Misinformation Analyzer" width="100%" />

<br />

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10.0-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dark_UI-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Gemini API](https://img.shields.io/badge/Gemini_API-google--genai-4285F4?style=flat-square&logo=google&logoColor=white)](https://ai.google.dev/)
[![Tests](https://img.shields.io/badge/Tests-16%2F16_Passed-34B38A?style=flat-square)](#tests)

**Checks an article's writing style with ML, then gets an independent second opinion from Gemini AI — built to flag uncertainty instead of pretending to fact-check.**

</div>

---

## How It Works

```mermaid
flowchart LR
    A[Headline, Text or URL] --> B[Text Cleaning]
    B --> C[Layer 1: TF-IDF + ML<br/>PA-I & Logistic Regression]
    C --> D[Uncertainty Check<br/>Margin • Length • Overlap]
    D --> E[Layer 2: Gemini AI<br/>Summary • Tone • Claims]
    D & E --> F[Streamlit Dashboard<br/>Charts • History • PDF]
```

## Features

- **Dual ML Style Check** — Compares **Passive Aggressive (SGD PA-I)** and **Logistic Regression** on 50,000 TF-IDF features, showing which words pushed the score Fake or Real.
- **Independent Gemini Review** — Summarizes the story, checks headline vs. body mismatch, spots loaded language, and lists claims to verify (structured JSON output).
- **Honest Uncertainty Flags** — Warns on short snippets, long articles (>1,500 words), borderline scores, and model disagreements.
- **Built-in Extras** — Safe URL import (`newspaper3k`, blocks private/local IPs), local check history (latest 25), and downloadable PDF reports (`fpdf2`).
- **Graceful Fallback** — Still runs ML-only if the Gemini API key is missing or fails.

## Model Results

Trained on **38,208** cleaned articles from the [ISOT dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) (2015–2018) after dropping `subject`/`date`, duplicates, blanks, URLs, and `Reuters` tags (`30,566` train / `7,642` test).

| Model | Test Accuracy | Macro F1 | ROC-AUC | Mistakes / 7,642 |
| :--- | :---: | :---: | :---: | :---: |
| **Passive Aggressive (SGD PA-I)** *(Default)* | **99.23%** | **99.22%** | **0.9994** | **59** |
| Logistic Regression | 98.65% | 98.64% | 0.9987 | 103 |

> **Why dual-layer helps:** On a *misleading headline + calm article* test, ML returned a borderline **Real (`+0.144`, High uncertainty)**, while Gemini independently **disagreed** and caught the headline exaggeration.

## Run Locally

```powershell
git clone [https://github.com/AnkitBiswal11/AI-Fake-News-Analyzer.git](https://github.com/AnkitBiswal11/AI-Fake-News-Analyzer.git)
cd AI-Fake-News-Analyzer
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Add a `.env` file in the root folder to enable Gemini reviews (optional):

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

*(On macOS/Linux, activate with `source .venv/bin/activate`.)*

## Tests

```powershell
python src/run_tests.py         # Offline ML, URL, PDF & history checks
python src/run_tests.py --live  # Full 16/16 suite including Gemini API
```

## Project Layout

```text
├── app.py                   # Streamlit UI (4 tabs, dark mode)
├── docs/banner.svg          # Animated README header
├── models/                  # Saved TF-IDF vectorizer, models & metrics JSON
├── src/
│   ├── preprocessing.py     # Shared text cleaner (training + inference)
│   ├── prediction.py        # ML inference, word weights & uncertainty rules
│   ├── gemini_service.py    # Gemini API structured review + error handling
│   ├── charts.py            # Dark-mode Plotly charts
│   ├── article_extractor.py # Safe URL fetcher (newspaper3k)
│   ├── utils.py             # History JSON & PDF report generator
│   ├── explore_data.py      # Raw dataset & leakage audit
│   ├── train_model.py       # 5-fold CV training & export
│   └── run_tests.py         # 16-case verification script
└── requirements.txt         # Pinned scikit-learn==1.10.0 & dependencies
```

## Disclaimer

This app is **not** a definitive fact-checker. ML scores reflect 2015–2018 political writing styles (wire reporting vs. blogs), and Gemini reviews text without live web search. Verify important claims with primary sources.

---

**Ankit Biswal** · [@AnkitBiswal11](https://github.com/AnkitBiswal11)
