<div align="center">

<img src="./docs/banner.svg" alt="AI Fake News &amp; Misinformation Analyzer Banner" width="100%" />

<br />

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10.0-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Gemini API](https://img.shields.io/badge/Google_Gemini-Interactions_API-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive_Charts-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)
[![Tests](https://img.shields.io/badge/Tests-16%2F16_Passing-34B38A?style=for-the-badge&logo=checkmarx&logoColor=white)](#verification--test-results)

<p>
  <strong>A news-literacy web app that pairs leak-audited supervised ML classifiers with an independent Gemini AI critique — surfacing writing-style patterns, uncertainty warnings, and claims worth verifying.</strong>
</p>

<p>
  <a href="#why-this-project-stands-out">Overview</a> •
  <a href="#system-architecture">Architecture</a> •
  <a href="#dataset-audit--cleaning-pipeline">Data Audit</a> •
  <a href="#model-evaluation">Model Results</a> •
  <a href="#dual-layer-disagreement-showcase">Disagreement Demo</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#limitations--disclaimer">Limitations</a>
</p>

</div>

---

## Why This Project Stands Out

Most student "fake news detectors" fall into one of two traps: either they wrap a single LLM prompt around raw text, or they train a black-box classifier on leaky Kaggle CSVs and report `99.9%` as proof of truth. This project intentionally separates **statistical style detection** from **critical language review**:

| Capability | What It Does | Why It Matters |
| :--- | :--- | :--- |
| **Dual Supervised ML Layer** | Trains & compares **Passive Aggressive (SGD PA-I)** and **Logistic Regression** on 50,000 TF-IDF features | Real ML predictions with honest score labels (`decision margin` vs. `class probability`) |
| **Leakage-Audited Data Pipeline** | Drops `subject`/`date`, removes **5,628** exact duplicates, **631** blank texts, and strips **every** `Reuters` tag (`0` remaining) | Prevents the model from memorizing metadata shortcuts instead of text |
| **Independent Gemini AI Layer** | Uses the `google-genai` Interactions API (`gemini-3.5-flash-lite`, `store=False`, Pydantic JSON schema) | Does **not** blindly agree with ML — catches headline-vs-body contradictions & unsupported claims |
| **Uncertainty First** | Flags short texts, long articles (`>1,500` words), low vocabulary overlap, borderline scores, and model disagreement | Communicates when the model is likely guessing instead of displaying false confidence |
| **Explainable Visual UI** | Dark-mode Streamlit dashboard with Fake ↔ Real score track, per-article word impact bars, confusion matrices, and learned weights | Easy for non-technical readers to understand in seconds; technical details tucked into expanders |
| **Practical Extras** | Safe URL import (`newspaper3k` with local/private IP blocking), local analysis history (`data/analysis_history.json`), and downloadable **PDF reports** (`fpdf2`) | Graceful degradation when URLs are blocked or the Gemini API fails |

---

## System Architecture

```mermaid
flowchart LR
    subgraph Input["User Input Layer"]
        A1["Paste Headline &amp; Body"]
        A2["Built-in Edge-Case Samples"]
        A3["Optional News URL<br/>(newspaper3k + SSRF Guard)"]
    end

    subgraph Core["Dual-Layer Analysis Engine"]
        B1["src/preprocessing.py<br/>Clean Text &amp; Strip Tags"]
        B2["src/prediction.py<br/>TF-IDF (50k) + PA-I &amp; LR"]
        B3["Uncertainty Engine<br/>Borderline • Length • Overlap • Agreement"]
        B4["src/gemini_service.py<br/>Interactions API • Pydantic JSON"]
    end

    subgraph Output["Interactive Streamlit UI &amp; Exports"]
        C1["src/charts.py<br/>Score Track &amp; Plotly Visuals"]
        C2["app.py<br/>Dark-Mode Dashboard (4 Tabs)"]
        C3["src/utils.py<br/>PDF Export &amp; History Log"]
    end

    A1 & A2 --> B1
    A3 -->|Safe public HTTP/S only| B1
    B1 --> B2 --> B3
    B3 -->|ML signals + raw text| B4
    B4 -->|Graceful fallback on API error| C2
    B3 --> C1 --> C2
    C2 --> C3
```

> **Note on scikit-learn 1.10.0 compatibility:** `PassiveAggressiveClassifier` was removed in `scikit-learn 1.10`. This project uses its official replacement: `SGDClassifier(loss="hinge", penalty=None, learning_rate="pa1", eta0=0.5, class_weight="balanced")`.

---

## Dataset Audit & Cleaning Pipeline

Built on the [**ISOT Fake and Real News Dataset**](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) (**44,898** raw articles spanning 2015–2018). Running `src/explore_data.py` exposed four major data traps before a single model was trained:

> [!IMPORTANT]
> **What our data audit caught in the raw CSVs:**
> - **100% metadata leakage:** Zero overlap between `subject` labels in `Fake.csv` (`News`, `politics`, `left-news`, `Government News`, `US_News`, `Middle-east`) and `True.csv` (`politicsNews`, `worldnews`). Both `subject` and `date` were dropped completely.
> - **Reuters source leakage:** **21,106** of **21,417** real articles (~98.5%) mentioned `Reuters` in the first 60 characters (`21,378` anywhere), vs. just `8` and `308` in `Fake.csv`. All datelines and mentions were stripped (`0` remaining).
> - **Duplicate inflation:** **5,402** duplicate non-empty texts in `Fake.csv` and **226** in `True.csv` (**5,628** total). Removing them prevents train/test leakage.
> - **Blanks & stubs:** **630** blank bodies in `Fake.csv` and **1** in `True.csv`, plus **10** unparseable dates in `Fake.csv`.

<div align="center">

```mermaid
flowchart TD
    R["Raw ISOT Dataset<br/>44,898 rows (23,481 Fake • 21,417 Real)"] --> D1["Drop metadata columns (subject, date)<br/>Remove 631 blank article bodies → 44,267"]
    D1 --> D2["Remove 5,628 exact duplicate texts<br/>→ 38,639"]
    D2 --> D3["Clean HTML, URLs, @mentions &amp; Reuters tags<br/>Drop 0 cross-label conflicts"]
    D3 --> D4["Drop 160 short stubs (&lt;10 cleaned words)<br/>Drop 271 post-cleaning duplicates"]
    D4 --> F["Clean Modeling Dataset<br/>38,208 unique articles • 0 'reuters' mentions"]
    F --> S1["80% Stratified Train<br/>30,566 rows"]
    F --> S2["20% Untouched Test<br/>7,642 rows"]
```

</div>

```mermaid
pie showData
    title Cleaned Dataset Class Balance (38,208 Articles)
    "Real (Label 1 — 54.8%)" : 20921
    "Fake (Label 0 — 45.2%)" : 17287
```

---

## Model Evaluation

`TF-IDF` (unigrams + bigrams, English stop words removed, `50,000` max features, `min_df=3`, `max_df=0.90`, `sublinear_tf=True`) was fitted **strictly on the training split** (`30,566` rows). Both classifiers were validated with **leak-free 5-fold stratified cross-validation** (`Pipeline` refits TF-IDF inside each fold) and tested on **7,642** unseen articles.

### Benchmark Summary

| Model | Default | 5-Fold CV Macro F1 | Test Accuracy | Precision (Macro) | Recall (Macro) | F1 (Macro) | ROC-AUC | Test Mistakes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Passive Aggressive (SGD PA-I)** | Yes | `0.9910 ± 0.0003` | **99.23%** | **99.25%** | **99.20%** | **99.22%** | **0.9994** | **59** / 7,642 |
| **Logistic Regression** | — | `0.9831 ± 0.0007` | 98.65% | 98.70% | 98.59% | 98.64% | 0.9987 | 103 / 7,642 |

### Confusion Matrices (Held-Out Test Split: 7,642 Articles)

```text
  Passive Aggressive (SGD PA-I)              Logistic Regression
  ┌──────────────────┬──────────────┐        ┌──────────────────┬──────────────┐
  │                  │ Pred: Fake   │ Pred: Real │ │                  │ Pred: Fake   │ Pred: Real │
  ├──────────────────┼──────────────┼────────────┤ ├──────────────────┼──────────────┼────────────┤
  │ Actual: Fake     │  3,419 ✅    │    39 ❌   │ │ Actual: Fake     │  3,385 ✅    │    73 ❌   │
  │ Actual: Real     │     20 ❌    │ 4,164 ✅   │ │ Actual: Real     │     30 ❌    │ 4,154 ✅   │
  └──────────────────┴──────────────┴────────────┘ └──────────────────┴──────────────┴────────────┘
  Fake F1: 0.9914 | Real F1: 0.9930                Fake F1: 0.9850 | Real F1: 0.9878
```

### What the Model *Actually* Learned

Inspecting the top Logistic Regression coefficients reveals why high offline accuracy should **never** be mistaken for real-world fact-checking:

| Top 10 Fake-Leaning Terms | Top 10 Real-Leaning Terms |
| :--- | :--- |
| `video`, `image`, `just`, `featured image`, `featured`, `read`, `gop`, `president trump`, `obama`, `watch` | `said`, `president donald`, `wednesday`, `tuesday`, `thursday`, `friday`, `republican`, `monday`, `nov`, `minister` |

Even with every `"Reuters"` mention removed, **wire-service reporting habits** (attribution verb `"said"`, weekdays) vs. **blog-embed formatting** (`"featured image"`, `"video"`, `"watch"`) still strongly separate the two classes. The app displays this caveat openly so users read predictions as **style signals**, not verdicts.

---

## Dual-Layer Disagreement Showcase

Here is an actual live test run from `python src/run_tests.py --live` on a **misleading headline attached to a calm article body**:

- **Headline:** `"EXPOSED: Government secretly bans ALL cars overnight, SHOCKING video proof!"`
- **Body:** Routine emissions update for pre-2010 commercial diesel trucks — private cars unaffected.

```mermaid
sequenceDiagram
    actor User
    participant App as Streamlit UI
    participant ML as TF-IDF + PA-I
    participant AI as Gemini 3.5 Flash-Lite

    User->>App: Submit misleading headline + neutral body
    App->>ML: Classify cleaned headline + body
    ML-->>App: Real (+0.144 margin) • Uncertainty: HIGH<br/>Pulled Real by "said", "thursday" • Pulled Fake by "video", "shocking"
    App->>AI: Independent review (raw text + ML diagnostics)
    AI-->>App: Verdict: DISAGREES WITH ML PATTERN<br/>Flags "EXPOSED", "secretly bans ALL cars", "SHOCKING video proof!"<br/>Catches headline vs. body contradiction
    App-->>User: Score Scale + Warning + Summary + Claims to Verify + PDF
```

---

## Verification & Test Results

All **16 automated checks** pass via `python src/run_tests.py --live` (no extra test framework required):

| # | Test Case | Result | Observed Outcome |
| :-: | :--- | :---: | :--- |
| 1a–1b | Known dataset Fake & Real articles | PASS | Fake (`-2.151` margin) & Real (`+1.482` margin) |
| 2 | Unseen neutral local-news article | PASS | Real, `uncertainty=Low`, limitation disclaimer attached |
| 3 | Very short snippet (6 words) | PASS | Flagged `uncertainty=High` with short-text warning |
| 4a–4b | Empty input & URL/symbols-only input | PASS | Rejected cleanly with readable validation message |
| 5 | Very long article (1,762 words) | PASS | `uncertainty=Moderate` + long-article warning |
| 6a–6b | Misleading headline + neutral body (ML + live Gemini) | PASS | ML borderline (`+0.144`, `High` uncertainty); Gemini **Disagrees** |
| 7 | Factual wildfire report with emotional language | PASS | Real (`+0.984` margin); both models executed |
| 8a–8b | Unsupported miracle-cure claims (ML + live Gemini) | PASS | ML Fake (`-0.150`); Gemini **Agrees**, lists **2** claims to check |
| 9 | Simulated Gemini API failure (invalid key) | PASS | Caught cleanly as `auth_error`; ML output unaffected |
| 10 | 6 invalid/blocked URLs (empty, `ftp://`, `localhost`, `127.0.0.1`, bad domain) | PASS | All 6 blocked with safe, plain-English messages |
| 11a–11b | PDF generation (long article + failed AI) & history lifecycle | PASS | Valid `2,091`-byte PDF; temp history save/load/clear passed |

---

## Project Structure

Every module has one clear responsibility to keep the codebase compact and maintainable:

```text
AI-Fake-News-Analyzer/
├── .streamlit/
│   └── config.toml                 # Dark-slate theme & viewer toolbar (hides Deploy button)
├── docs/
│   └── banner.svg                  # Animated SVG README header
├── models/                         # Saved ML artifacts (~2.73 MB total)
│   ├── logistic_regression.joblib  # 0.38 MB — Logistic Regression model
│   ├── model_metrics.json          # 0.01 MB — Eval metrics, confusion matrices & top terms
│   ├── passive_aggressive.joblib   # 0.38 MB — Default SGD PA-I model
│   └── tfidf_vectorizer.joblib     # 1.96 MB — Fitted 50k-feature TF-IDF vectorizer
├── src/
│   ├── __init__.py
│   ├── article_extractor.py        # Safe URL fetcher (newspaper3k + private IP blocking)
│   ├── charts.py                   # Dark-mode Plotly visuals (score scale, word impact, CM tiles)
│   ├── explore_data.py             # Raw Kaggle dataset audit script
│   ├── gemini_service.py           # google-genai Interactions API + structured JSON + error mapping
│   ├── prediction.py               # Dual-model inference, TF-IDF contributions & uncertainty rules
│   ├── preprocessing.py            # Shared text cleaner (training & inference parity)
│   ├── run_tests.py                # 16-case verification suite (offline or --live)
│   ├── train_model.py              # Leak-free 5-fold CV training & artifact exporter
│   └── utils.py                    # Local JSON history (latest 25) & fpdf2 PDF generator
├── app.py                          # Clean Streamlit dashboard (4 tabs)
├── requirements.txt                # Pinned scikit-learn==1.10.0 & dependencies
├── .gitignore                      # Blocks .env, .venv/, raw CSVs & local history
└── README.md
```

---

## Quick Start

### 1. Clone & Set Up Python Environment (Python 3.12)

**Windows (PowerShell):**
```powershell
git clone [https://github.com/AnkitBiswal11/AI-Fake-News-Analyzer.git](https://github.com/AnkitBiswal11/AI-Fake-News-Analyzer.git)
cd AI-Fake-News-Analyzer
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

<details>
<summary><strong>macOS / Linux commands</strong></summary>

```bash
git clone [https://github.com/AnkitBiswal11/AI-Fake-News-Analyzer.git](https://github.com/AnkitBiswal11/AI-Fake-News-Analyzer.git)
cd AI-Fake-News-Analyzer
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

</details>

### 2. Configure Your Gemini API Key

Create a `.env` file in the project root (free key available at [Google AI Studio](https://aistudio.google.com/)). Even without a key, the app still runs in **ML-only mode**:

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

*(For Streamlit Community Cloud deployment, add these same keys in **Settings → Secrets** using TOML double quotes: `GEMINI_API_KEY = "..."` and `GEMINI_MODEL = "gemini-3.5-flash-lite"`.)*

### 3. Run the App

Pre-trained artifacts are already inside `models/`, so you can launch immediately:

```powershell
streamlit run app.py
```

### 4. Optional: Retrain Models or Run Tests

To reproduce the training pipeline from scratch, download `Fake.csv` and `True.csv` from [Kaggle](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) into `data/`, then run:

```powershell
python src/explore_data.py      # Audit raw data & leakage markers
python src/preprocessing.py     # Generate data/cleaned_news.csv (38,208 rows)
python src/train_model.py       # 5-fold CV, train, evaluate & save to models/
python src/run_tests.py         # Offline verification checks (no API calls)
python src/run_tests.py --live  # Full 16/16 suite including live Gemini calls
```

---

## Limitations & Disclaimer

> [!WARNING]
> **This application is NOT a definitive fact-checker.**
> - Predictions reflect **writing-style patterns** learned from **2015–2018 political news** (mainly Reuters wire articles vs. PolitiFact/Wikipedia-flagged websites) and can be wrong on modern, non-political, regional, satirical, or short articles.
> - Gemini evaluates linguistic cues, internal consistency, and claims from the text alone — it has **no live web search access** inside this app and cannot independently verify breaking news.
> - On Streamlit Community Cloud, local `data/analysis_history.json` storage is ephemeral and typically resets whenever the container restarts or sleeps.
> - Always verify important claims using primary or independent sources.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Language & Data** | Python 3.12, Pandas, NumPy |
| **Machine Learning** | scikit-learn `1.10.0` (TF-IDF, `SGDClassifier` PA-I, `LogisticRegression`, `StratifiedKFold`), Joblib |
| **Generative AI** | Google Gemini API (`google-genai` Interactions API, `gemini-3.5-flash-lite`), Pydantic |
| **Frontend & Visuals** | Streamlit, Plotly |
| **Utilities & Safety** | `newspaper3k`, `lxml_html_clean`, `fpdf2`, `python-dotenv` |

---

## Roadmap

- Add newer, multi-domain, non-political datasets (health, science, regional news) to reduce 2015–2018 era bias.
- Calibrate `SGDClassifier` PA-I decision margins with Platt scaling / `CalibratedClassifierCV` for comparable probability ranges.
- Support multilingual news analysis (starting with Hindi and regional Indian news sources).
- Add optional citation-grounded verification against trusted public APIs or fact-check feeds.

---

## Author & Acknowledgements

**Ankit Biswal** — [@AnkitBiswal11](https://github.com/AnkitBiswal11)

- Dataset: [ISOT Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) (Clément Bisaillon / University of Victoria ISOT Research Lab).
- LLM Reviews: Powered by the [Google Gemini API](https://ai.google.dev/).
