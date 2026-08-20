# 📰 Fake News & Image-Context Detector

A multimodal misinformation-detection system built around three parts:

1. **News Headline Verification** — TRUE / FALSE / MISLEADING / UNVERIFIED,
   with a confidence score, for any claim.
2. **Confidence Score + Manual Verification** — every result links out to
   real fact-checking and news sites so the user can dig in themselves.
3. **Image-Based News & Caption Verification** — checks whether an
   uploaded image actually matches its caption (catching old/unrelated
   photos reused with false captions), plus reverse image search to
   find the image's original context.

## Overview

A single model reasoning in isolation can't independently confirm
anything against the real world. This project combines **multiple
independent signals** per input — the way a human fact-checker would —
for both text claims and images.

### Part 1 — Text pipeline
- **ML style model**: TF-IDF + Passive Aggressive Classifier, trained on
  ~40,000 labeled articles (Kaggle ISOT dataset). Fast, offline, free.
- **Live verification**: searches real-time news via NewsAPI to check
  whether a claim is corroborated by trusted outlets *right now*, for
  any country or topic the ML model never saw.
- These combine into one of four verdicts:
  - **TRUE** — corroborated by trusted live sources, or the style model
    is confident and nothing contradicts it.
  - **FALSE** — the style model confidently flags it, and no live
    coverage corroborates it.
  - **MISLEADING** — the two signals actively disagree (e.g. style model
    says fake, but some coverage exists) — flagged for caution rather
    than forced into a clean answer.
  - **UNVERIFIED** — no live coverage and low model confidence; honestly
    unknown rather than guessed.

### Part 3 — Image pipeline
- **Image-caption match (core feature)**: uses a pretrained **CLIP**
  model (OpenAI, zero-shot, via Hugging Face `transformers`) to embed
  the image and its caption into the same vector space and measure how
  well they actually match. This is the same core technique used in
  published out-of-context-misinformation research (see Datasets below).
- **AI-generated image detection**: a pretrained Hugging Face classifier
  flags likely synthetic/AI-generated images.
- **Reverse image search**: via SerpApi (if configured) plus always-
  available manual links (Google Lens, Google Images, TinEye, Yandex)
  so the user can find every other place the image has appeared, and
  in what original context.

**Reported ML-only text accuracy: ~99.4%** on the held-out test set
(Passive Aggressive Classifier), on data matching the training
distribution (2016-17 US political news).

## Why Not Just Use ChatGPT?

A fair question judges will ask. The answer is architectural, not
"our model is smarter":

- **Speed & cost at scale** — the ML model runs in milliseconds for
  free; screening thousands of posts through an LLM costs money and
  adds latency.
- **Explainable, not a black box** — every verdict shows *why*:
  confidence score, live sources found, image-caption similarity score.
- **Two+ independent signals that have to agree** — a single LLM call
  is one model reasoning about itself. Here, trained pattern models,
  live source-checks, and CLIP embeddings are combined, with
  disagreement surfaced explicitly (the MISLEADING category) rather
  than hidden.
- **Multimodal, purpose-built** — checking whether an *image* matches
  its *caption* is a distinct, well-studied research problem
  ("out-of-context misinformation") that a general chat interface
  isn't structured to do systematically.

## Datasets — Research Findings

For Part 3 specifically, the relevant academic field is called
**"out-of-context (OOC) multimodal misinformation detection."** Current
datasets in this space:

| Dataset | Description | Notes |
|---|---|---|
| **NewsCLIPpings** (2021) | Large-scale OOC benchmark built on real image-caption pairs from BBC, USA Today, The Guardian, Washington Post, with automatically mismatched pairs | The standard benchmark; requires scraping images via URLs |
| **COSMOS** (2021/2023) | Self-supervised dataset purpose-built for "same image, different caption" detection | Closest match to this project's exact use case |
| **VERITE** (2023) | Smaller, manually-verified, real-world evaluation benchmark | Good for testing, not large-scale training |
| **Factify2** (2023) | 50,000 claims from fact-checking platforms like PolitiFact, including manipulated content | More claim-verification focused |
| **M4FC** (Oct 2025) | Multimodal, multilingual, multicultural real-world fact-checking dataset | Newest available; targets OOC + manipulated images |

**Design decision:** rather than training a new model on these datasets
(which needs GPU time and days most hackathon teams don't have), this
project uses a **pretrained CLIP model zero-shot** — computing
image-caption similarity directly, no training required. This mirrors
a technique used in the published research itself (multiple papers in
this space use multimodal embedding similarity as their core signal).
This is a legitimate, documented approach, not a shortcut hack — and
it means the system works today without needing to source/train on
any of the datasets above.

**Future improvement path**: fine-tuning on NewsCLIPpings or COSMOS
would likely improve accuracy over the current zero-shot approach —
noted in Future Improvements below.

## Tech Stack

| Purpose               | Tool                                   |
|------------------------|-----------------------------------------|
| Language               | Python                                  |
| Data handling           | Pandas, NumPy                           |
| Text preprocessing      | NLTK (stopwords, PorterStemmer), Regex  |
| Feature extraction      | TF-IDF (scikit-learn)                   |
| Text classification     | Passive Aggressive Classifier, Logistic Regression |
| Live text verification  | NewsAPI (requests)                      |
| Image-caption matching  | CLIP (openai/clip-vit-base-patch32, via transformers) |
| AI-image detection      | Pretrained Hugging Face classifier      |
| Reverse image search    | SerpApi (Google Reverse Image) + manual links |
| Evaluation              | Accuracy, Confusion Matrix, Classification Report |
| Web app                 | Streamlit                               |
| Dataset source (Part 1) | Kaggle (ISOT)                           |

## Project Structure

```
fake-news-detector/
├── data_loader.py            # loads & merges Fake.csv / True.csv (or single-file datasets)
├── preprocess.py               # text cleaning (regex + stopwords + stemming)
├── train.py                    # trains, evaluates, and saves the Part 1 ML model
├── verify.py                    # live news search + corroboration scoring + manual links (Parts 1-2)
├── predict.py                  # combines ML + verification -> TRUE/FALSE/MISLEADING/UNVERIFIED + confidence (+ CLI)
├── image_check.py              # AI-generated detection + reverse image search + manual links (Part 3)
├── image_caption_check.py      # CLIP-based image-caption match scoring (Part 3 core)
├── app.py                       # Streamlit web app (3-part UI)
├── requirements.txt
└── README.md
```

## Setup (VS Code)

1. Open this folder in VS Code.
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate
   ```
3. Select the venv interpreter: `Ctrl+Shift+P` → "Python: Select Interpreter".
4. Install dependencies (includes `torch`/`transformers` for CLIP and
   image detection — a large download, ~1-2 GB, do this well ahead of
   your demo):
   ```bash
   pip install -r requirements.txt
   ```
5. Get a dataset for Part 1 training (`Fake.csv` + `True.csv` from
   [Kaggle's ISOT dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset))
   and place both files in this folder.
6. **Get a free NewsAPI key** for live text verification (Part 1):
   [https://newsapi.org/register](https://newsapi.org/register)
   ```bash
   # macOS/Linux
   export NEWSAPI_KEY="your_key_here"
   # Windows PowerShell (current session only)
   $env:NEWSAPI_KEY = "your_key_here"
   # Windows (permanent, restart terminal after)
   setx NEWSAPI_KEY "your_key_here"
   ```
7. **Get a SerpApi key** for automated reverse image search (Part 3,
   optional — manual search links and CLIP matching work without it):
   [https://serpapi.com/](https://serpapi.com/)
   ```bash
   export SERPAPI_KEY="your_key_here"
   ```

## Run It

**Train the Part 1 ML model:**
```bash
python train.py
```

**CLI text verification:**
```bash
python predict.py "Narendra Modi announced demonetisation of 500 and 1000 rupee notes"
```

**CLI image-caption check:**
```bash
python image_caption_check.py path/to/image.jpg "Today's flood in Delhi"
```

**Launch the full web app:**
```bash
streamlit run app.py
```
Opens at `http://localhost:8501` with two tabs:
- **Part 1+2: Verify a Headline** — enter a claim, get a verdict +
  confidence score + manual verification links.
- **Part 3: Verify an Image + Caption** — upload an image and its
  caption, get a match/mismatch verdict + AI-generation check +
  reverse image search links.

## How It Works

### Part 1 — Headline verification
1. Articles are cleaned and converted to TF-IDF vectors; a Passive
   Aggressive Classifier learns stylistic patterns from the training data.
2. For a new claim, `verify.py` extracts a search query, searches
   NewsAPI, and checks how many results come from trusted outlets.
3. `predict.py` combines both into TRUE / FALSE / MISLEADING /
   UNVERIFIED with a confidence percentage — corroboration by trusted
   sources wins over the ML model when they disagree; disagreement
   between signals surfaces as MISLEADING rather than a forced answer.

### Part 2 — Manual verification
Every text result includes direct links (Google News, Google Search,
Google Fact Check Explorer) pre-filled with the claim, so the user can
explore full context and verify independently.

### Part 3 — Image + caption verification
1. `image_caption_check.py` embeds the uploaded image and its caption
   with CLIP and computes cosine similarity — a low score flags a
   likely mismatch (e.g. an old photo with a new, false caption).
2. `image_check.py` additionally checks whether the image looks
   AI-generated, and (with a SerpApi key) searches the web for other
   appearances of the image.
3. Manual reverse-search links (Google Lens, Google Images, TinEye,
   Yandex) are always available so the user can dig further and find
   the image's original context and any existing fact-checks.

## Known Limitations

- **Live text verification depends on NewsAPI's coverage and rate
  limits.** Free tier: 500 requests/day, doesn't index every small or
  non-English outlet.
- **No live coverage found ≠ confirmed false** — the app never treats
  missing search results as proof; it downgrades to UNVERIFIED when
  the model is also unsure, rather than defaulting to FALSE.
- **CLIP's image-caption match is zero-shot, not fine-tuned** on
  news-specific out-of-context datasets — it catches clear mismatches
  well but is less precise on subtle cases (e.g. correct location,
  wrong date).
- **AI-image detection isn't perfect** — pretrained detectors can be
  fooled by newer generation models or heavily edited real photos.
- **Automated reverse image search needs a public image URL** — a
  fresh local upload with no prior web presence won't show past
  matches even for a genuine reuse case; manual search links partly
  cover this gap since the user can upload directly to Google Lens etc.
- **The Part 1 ML model alone remains style-biased** toward 2016-17 US
  political news — it's a fallback signal, not the sole verdict.

## Future Improvements

- Fine-tune the image-caption matcher on NewsCLIPpings or COSMOS for
  higher precision on subtle out-of-context cases
- Swap TF-IDF for transformer embeddings (BERT) for a stronger text
  fallback signal
- Add source/domain credibility scoring beyond a fixed trusted-list
- Support multilingual verification for both text and image sources
  (relevant given regional misinformation patterns)
- Deploy publicly (Streamlit Community Cloud / Hugging Face Spaces)
- Cache verification results to reduce API usage during a live demo
- Wire into a browser extension or moderation pipeline for real deployment

## Team / Credits

Part 1 ML training dataset: Kaggle — ISOT Fake and Real News Dataset
Part 1 live verification: NewsAPI.org
Part 3 image-caption matching: CLIP (OpenAI), via Hugging Face transformers
Part 3 reverse image search: SerpApi.com
Datasets research: NewsCLIPpings (Luo et al. 2021), COSMOS (Aneja et al.
2021/2023), VERITE (Papadopoulos et al. 2023), Factify2 (Suryavardan et
al. 2023), M4FC (2025)
