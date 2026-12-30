<div align="center">

<img src="./docs/banner.svg" alt="AI Fake News &amp; Misinformation Analyzer Banner" width="100%" />

<br />

[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit_App-10B981?style=for-the-badge&logo=streamlit&logoColor=white)](https://ai-fake-news-analyzer.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.12-3B82F6?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10.0-F59E0B?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dark_UI-E06363?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Gemini](https://img.shields.io/badge/Gemini_API-Interactions-A855F7?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive-06B6D4?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)
[![Tests](https://img.shields.io/badge/Tests-16%2F16_Passing-10B981?style=for-the-badge&logo=checkmarx&logoColor=white)](#verification--tests)

<br />

**Checks an article's writing style with leak-audited ML classifiers, then runs an independent Gemini AI critique — surfacing uncertainty and claims worth verifying instead of pretending to fact-check.**

<p>
  <a href="https://ai-fake-news-analyzer.streamlit.app/"><b>Live Demo</b></a> •
  <a href="#architecture"><b>Architecture</b></a> •
  <a href="#features"><b>Features</b></a> •
  <a href="#data-audit--split"><b>Data Audit</b></a> •
  <a href="#model-results"><b>Model Results</b></a> •
  <a href="#disagreement-showcase"><b>Live Disagreement</b></a> •
  <a href="#quick-start"><b>Quick Start</b></a>
</p>

</div>

---

## Architecture

Every article passes through two separate lenses so statistical style scores and critical language review can **agree or challenge each other**:

```mermaid
flowchart LR
    A["Headline, Text\nor News URL"]:::input --> B["preprocessing.py\nStrip HTML, URLs & Tags"]:::clean
    B --> C["Layer 1: TF-IDF (50k)\nPA-I & Logistic Regression"]:::ml
    C --> D["Uncertainty Engine\nMargin • Length • Overlap"]:::warn
    D --> E["Layer 2: Gemini AI\nSummary • Tone • Claims"]:::ai
    D & E --> F["Streamlit Dark UI\nCharts • History • PDF"]:::ui

    classDef input fill:#78350F,stroke:#F59E0B,stroke-width:2px,color:#FEF3C7
    classDef clean fill:#164E63,stroke:#06B6D4,stroke-width:2px,color:#CFFAFE
    classDef ml fill:#1E3A8A,stroke:#3B82F6,stroke-width:2px,color:#DBEAFE
    classDef warn fill:#4C1D95,stroke:#A855F7,stroke-width:2px,color:#F3E8FF
    classDef ai fill:#065F46,stroke:#34D399,stroke-width:2px,color:#D1FAE5
    classDef ui fill:#881337,stroke:#FB7185,stroke-width:2px,color:#FFE4E6
```

---

## Features

| Area | Highlight | Detail |
| :--- | :--- | :--- |
| ![ML](https://img.shields.io/badge/ML_Layer-3B82F6?style=flat-square) | **Dual Classifiers** | Compares **Passive Aggressive (`SGD PA-I`)** and **Logistic Regression** on 50,000 unigram/bigram TF-IDF features — with per-word impact bars |
| ![AI](https://img.shields.io/badge/GenAI_Layer-A855F7?style=flat-square) | **Independent Critique** | `google-genai` Interactions API (`gemini-3.5-flash-lite`, `store=False`, Pydantic schema) checks headline vs. body match, tone, and claims |
| ![Risk](https://img.shields.io/badge/Uncertainty-F59E0B?style=flat-square) | **Honest Flags** | Warns on short snippets, long articles (`>1,500` words), low word overlap, borderline scores, and model disagreement |
| ![Safe](https://img.shields.io/badge/URL_Guard-06B6D4?style=flat-square) | **Safe Web Import** | `newspaper3k` fetcher blocks `localhost`, private/loopback IPs, non-HTTP schemes, and unreachable hosts |
| ![Export](https://img.shields.io/badge/PDF_&_Logs-10B981?style=flat-square) | **History & Reports** | Keeps the latest 25 checks in `data/analysis_history.json` and exports downloadable reports via `fpdf2` |
| ![Fallback](https://img.shields.io/badge/Resilience-E06363?style=flat-square) | **Graceful Fallback** | Automatically continues in ML-only mode if the Gemini API key is missing or fails |

---

## Data Audit & Split

Raw [**ISOT Fake and Real News Dataset**](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) (`2015–2018`) audited with `src/explore_data.py` before modeling:

```mermaid
flowchart LR
    R["Raw ISOT\n44,898 rows\n23,481 Fake • 21,417 Real"]:::raw --> D1["Drop metadata\n& 631 blanks\n44,267 left"]:::step1
    D1 --> D2["Remove 5,628\nexact duplicates\n38,639 left"]:::step2
    D2 --> D3["Strip Reuters tags,\nURLs & 431 stubs/dups\n0 'reuters' left"]:::step3
    D3 --> F["Clean Corpus\n38,208 articles\n30,566 Train • 7,642 Test"]:::final

    classDef raw fill:#7F1D1D,stroke:#F87171,stroke-width:2px,color:#FEE2E2
    classDef step1 fill:#78350F,stroke:#FBBF24,stroke-width:2px,color:#FEF3C7
    classDef step2 fill:#1E3A8A,stroke:#60A5FA,stroke-width:2px,color:#DBEAFE
    classDef step3 fill:#581C87,stroke:#C084FC,stroke-width:2px,color:#F3E8FF
    classDef final fill:#064E3B,stroke:#34D399,stroke-width:2px,color:#D1FAE5
```

```mermaid
%%{init: {"theme": "base", "themeVariables": {"pie1": "#34B38A", "pie2": "#E06363", "pieTitleTextColor": "#94A3B8", "pieSectionTextColor": "#FFFFFF", "pieLegendTextColor": "#94A3B8"}}}%%
pie showData
    title Cleaned Class Balance (38,208 Articles)
    "Real News (54.8%)" : 20921
    "Fake News (45.2%)" : 17287
```

> [!IMPORTANT]
> **Leakage removed during audit:** `subject` (no overlap between classes) and `date` were dropped completely; **5,628** duplicate texts were removed; and `Reuters` datelines/mentions (**21,106** in the first 60 characters of `True.csv`) were stripped down to **0**.

---

## Model Results

<div align="center">
  <img src="./docs/results_card.svg" alt="Model Metrics Comparison, Confusion Matrices, and Top Learned Terms" width="100%" />
</div>

<br />

| Model | Test Accuracy | Precision | Recall | Macro F1 | ROC-AUC | 5-Fold CV F1 | Mistakes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Passive Aggressive (`SGD PA-I`)** *(Default)* | **99.23%** | **99.25%** | **99.20%** | **99.22%** | **0.9994** | `0.9910 ± 0.0003` | **59** / 7,642 |
| Logistic Regression | 98.65% | 98.70% | 98.59% | 98.64% | 0.9987 | `0.9831 ± 0.0007` | 103 / 7,642 |

> [!TIP]
> **Why `SGDClassifier` instead of `PassiveAggressiveClassifier`?** `scikit-learn 1.10.0` removed `PassiveAggressiveClassifier`, so this project uses its official equivalent: `SGDClassifier(loss="hinge", penalty=None, learning_rate="pa1", eta0=0.5, class_weight="balanced")`.

---

## Disagreement Showcase

Actual output from `python src/run_tests.py --live` on a **misleading headline over a calm truck-emissions story**:

```mermaid
sequenceDiagram
    actor User
    participant App as Streamlit UI
    participant ML as TF-IDF + PA-I
    participant AI as Gemini 3.5 Flash-Lite

    rect rgba(59, 130, 246, 0.14)
        User->>App: Submit headline + neutral body
        App->>ML: Classify cleaned text
        ML-->>App: Real (+0.144 margin) • High Uncertainty
    end

    rect rgba(168, 85, 247, 0.14)
        App->>AI: Raw article + ML diagnostics
        AI-->>App: Verdict: DISAGREES WITH ML<br/>Catches headline exaggeration (1 flag)
    end

    rect rgba(16, 185, 129, 0.14)
        App-->>User: Score Scale + Warning + Claims + PDF
    end
```

---

## Verification & Tests

Run `python src/run_tests.py --live` (or drop `--live` for offline-only checks without API calls):

| Test Suite Group | Cases | Result | Key Observed Result |
| :--- | :---: | :---: | :--- |
| **Known & Unseen Articles** | 1a–1b, 2 | ![PASS](https://img.shields.io/badge/PASS-10B981?style=flat-square) | Fake (`-2.151`), Real (`+1.482`), Unseen Real (`Low` uncertainty) |
| **Edge & Invalid Inputs** | 3, 4a–4b, 5 | ![PASS](https://img.shields.io/badge/PASS-10B981?style=flat-square) | Short text (`High`), empty/junk rejected, 1,762-word warning |
| **Dual-Layer & Live Gemini** | 6a–6b, 7, 8a–8b | ![PASS](https://img.shields.io/badge/PASS-10B981?style=flat-square) | Misleading headline **disagreement**; 2 unsupported claims flagged |
| **Safety & Resilience** | 9, 10 | ![PASS](https://img.shields.io/badge/PASS-10B981?style=flat-square) | Invalid key → `auth_error`; 6 bad/private URLs blocked |
| **PDF & History Lifecycle** | 11a–11b | ![PASS](https://img.shields.io/badge/PASS-10B981?style=flat-square) | `2,091`-byte PDF exported; temp save/load/clear passed |

---

## Quick Start

Try the hosted version right away at **[ai-fake-news-analyzer.streamlit.app](https://ai-fake-news-analyzer.streamlit.app/)**, or run it locally:

```powershell
git clone [https://github.com/AnkitBiswal11/AI-Fake-News-Analyzer.git](https://github.com/AnkitBiswal11/AI-Fake-News-Analyzer.git)
cd AI-Fake-News-Analyzer
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

<details>
<summary><strong>macOS / Linux activation & optional commands</strong></summary>

```bash
# Activate venv
source .venv/bin/activate

# Optional: run tests or retrain models (requires ISOT CSVs in data/)
python src/run_tests.py --live
python src/explore_data.py
python src/preprocessing.py
python src/train_model.py
```

</details>

Create a `.env` file in the root folder to enable Gemini reviews (optional — the app still runs in ML-only mode without one):

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

For **Streamlit Community Cloud** deployments, add the same keys under **Settings → Secrets** in TOML format:

```toml
GEMINI_API_KEY = "your_gemini_api_key_here"
GEMINI_MODEL = "gemini-3.5-flash-lite"
```

---

## Project Layout

```text
├── .streamlit/config.toml     # Dark slate theme & viewer toolbar
├── app.py                     # Streamlit dashboard (4 tabs)
├── docs/
│   ├── banner.svg             # Animated README header
│   └── results_card.svg       # Metrics, confusion matrices & cue pills
├── models/                    # Saved TF-IDF vectorizer, models & metrics JSON (~2.73 MB)
├── src/
│   ├── preprocessing.py       # Shared text cleaner (training + inference)
│   ├── prediction.py          # Dual-model scoring, word weights & uncertainty rules
│   ├── gemini_service.py      # Interactions API + structured JSON + fallback
│   ├── charts.py              # Dark-mode Plotly charts
│   ├── article_extractor.py   # Safe URL fetcher (newspaper3k + IP guard)
│   ├── utils.py               # History JSON & fpdf2 PDF generator
│   ├── explore_data.py        # Raw dataset leakage audit
│   ├── train_model.py         # Leak-free 5-fold CV training script
│   └── run_tests.py           # 16-case verification suite
├── requirements.txt           # Pinned scikit-learn==1.10.0 & dependencies
└── README.md
```

---

## Disclaimer

> [!WARNING]
> **This app is NOT a definitive fact-checker.** ML predictions reflect **2015–2018 political writing styles** (news-wire reporting vs. blog posts) and typically do not generalize identically to newer or non-political articles. Gemini reviews the text without live web search, and local `data/analysis_history.json` storage on cloud containers usually resets on restart. Always verify important claims with primary sources.

---

<div align="center">

Built by **Ankit Biswal** • [@AnkitBiswal11](https://github.com/AnkitBiswal11)

<sub><a href="https://ai-fake-news-analyzer.streamlit.app/">Live App</a> • Dataset: <a href="https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset">ISOT Fake and Real News</a> • AI Reviews: <a href="https://ai.google.dev/">Google Gemini API</a></sub>

</div>
