# Multimodal Multilingual Misinformation Buster (English, Urdu, Pashto & Roman Script)

An experimental **multimodal, multilingual credibility-screening platform** supporting **URLs**, **direct text**, **news screenshots / TV tickers**, and **news videos / reels** across **English**, **Urdu**, **Pashto**, and **Roman script**. The classifier uses a third-party pretrained XLM-RoBERTa checkpoint (not fine-tuned by this project); video transcription uses Gemini audio or optional local `faster-whisper`; image text extraction uses Gemini Vision or optional local OCR. Live search/RSS evidence is ranked with TF-IDF character n-grams (FAISS when available), with Google Fact Check lookup optional. Outputs are experimental signals, not proof or a guaranteed fact-check.

## Multimodal Architecture

```mermaid
flowchart LR
    U[User Inputs: URL / Text / Image / Video] --> R{FastAPI Router /api/v1}
    R -->|URL| US[url_scraper: Trafilatura + Newspaper + BS4]
    R -->|Image| IV[image_verifier: Multilingual OCR + OpenCV/Pillow ELA Forensics]
    R -->|Video / Reel| VV[video_verifier: FFmpeg + yt-dlp + Gemini audio or faster-whisper + Keyframe OCR]
    US --> CL[Multilingual XLM-RoBERTa Classifier]
    IV --> CL
    VV --> CL
    R -->|Direct Text| CL
    CL --> RAG[rag_pipeline: DuckDuckGo + trusted RSS + optional Google Fact Check + TF-IDF/FAISS]
    CL --> XAI[xai_explainer: LIME Perturbation + Roman/Ur/Ps/En Explanations]
    RAG --> RESP[Unified Multimodal Verdict + Citations + PDF Audit Report]
    XAI --> RESP
```

## Repository Structure

```text
MISINFORMATION BUSTER FOR ENGLISH NEWS/
├── misinformation-buster-backend/
│   ├── frontend/                 # React + Vite UI (Tabs: URL | Text | Image | Video)
│   ├── url_scraper/              # Trafilatura, Newspaper4k & BeautifulSoup4 extractor
│   ├── image_verifier/           # Multilingual OCR + Pillow/OpenCV ELA visual forensics
│   ├── video_verifier/           # FFmpeg + yt-dlp + Gemini/faster-whisper + keyframe OCR
│   ├── rag_pipeline/             # DuckDuckGo + trusted RSS + optional Google Fact Check + TF-IDF/FAISS
│   ├── xai_explainer/            # LIME token perturbation + Roman/Urdu/Pashto/English XAI
│   ├── tests/                    # Unit & multimodal API tests
│   └── main.py                   # FastAPI server + Auth + Analytics + PDF audit export
├── misinformation-buster-extension/ # Chrome Extension (Manifest V3)
├── datasets/                     # Samples, dataset validation/splits, and training scaffold
└── package.json                  # Workspace scripts (`npm run dev`, `npm run build`, `npm start`)
```

## Run the Full App (Windows)

```powershell
.\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r .\misinformation-buster-backend\requirements.txt
npm run install:frontend
npm run build
npm run dev
```

Open `http://127.0.0.1:8000` in your browser.

## Model selection and training preparation

The backend loads `desirekkorda/multilingual-fake-news-xlmr-v3` by default.
Set `XLM_MODEL_ID` before starting the backend to select another compatible
checkpoint; leave it unset (or set it back to the default ID) to roll back.
The checkpoint label IDs are `0=Legit/REAL` and `1=Fake/FAKE`. Training and
evaluation resolve those meanings from the active checkpoint configuration and
stop if the mapping is not explicit.

No training corpus is included. Prepare a reviewed CSV or JSONL file with
`id`, `text`, `title`, `language`, `label`, `source`, and ISO `date` fields;
`event_id` is optional. The preparation command checks labels, required values,
duplicates, and grouped splits before writing anything:

```powershell
python .\datasets\prepare_dataset.py .\datasets\labeled_news.csv --output-dir .\datasets\prepared
```

It writes approximate 70/15/15 `train.jsonl`, `validation.jsonl`, and
`test.jsonl` splits while keeping event/title and duplicate groups together.
The default minimum is 10 rows for every language/class combination in each
split; this is a data-integrity gate, not a guarantee of statistically reliable
results.

For evaluation only, use a prepared labeled split:

```powershell
python .\datasets\evaluate.py --dataset .\datasets\prepared\validation.jsonl
```

Fine-tuning is a separate, explicit operation in a CUDA-enabled environment
with PyTorch, Transformers, `datasets`, `accelerate`, and scikit-learn installed.
The backend's CPU-only requirements are intentionally unchanged. The scaffold
first evaluates the active checkpoint on validation data, then fine-tunes with
early stopping, checks the `UNVERIFIED` threshold on validation data, and
evaluates the held-out test split. Training must be explicitly requested with
`--run`; outputs go to `artifacts/xlmr_finetuned/`, not over the backend model:

```powershell
python .\datasets\train_xlmr_prep.py --run `
  --train .\datasets\prepared\train.jsonl `
  --validation .\datasets\prepared\validation.jsonl `
  --test .\datasets\prepared\test.jsonl
```

Training uses a 448-token window, matching the backend's 448-token inference
chunks; inference on longer articles additionally uses a 64-token overlap.
`train_xlmr_multimodal.py` is deprecated because its old label IDs were reversed.
The existing eight multilingual samples are demonstrations, not a training or
independent test dataset.

## News source matching

The live RAG pipeline searches Pakistani fact checks (Soch Fact Check and AFP Pakistan) and reporting (Dawn, Geo, The News, Express Tribune), plus international reporting (BBC, Reuters, AP, Al Jazeera). ARY and Samaa are also recognized as news domains. It ranks retrieved headlines and snippets with character n-gram TF-IDF similarity and shows source links in `rag_evidence`. Google Fact Check ratings are queried when `GOOGLE_FACT_CHECK_API_KEY` is configured. The XLM-R classifier supplies a preliminary REAL/FAKE signal, but returns `UNVERIFIED` when its larger class score is 60% or lower. This abstention threshold is provisional and unvalidated; neither the model score nor source similarity proves a claim true or false. Without a clear source comparison, RAG also returns `UNVERIFIED`.

## API Endpoints (`/api/v1`)

- `POST /api/v1/analyze` — Analyze a news article URL, social video URL, or direct text (`en`, `ur`, `ps`, `roman`)
- `POST /api/v1/analyze/image` — Upload a screenshot/TV ticker (`multipart/form-data`) for OCR + ELA tampering forensics + RAG + XAI
- `POST /api/v1/analyze/video` — Upload a video clip or provide a `video_url` for Gemini audio or optional `faster-whisper` transcription + keyframe ticker OCR + RAG + XAI
- `POST /api/v1/chat` — Context-aware AI media-literacy assistant
- `GET /api/v1/analytics` — Account analytics with modality breakdown
- `POST /api/v1/report/pdf` — Downloadable PDF credibility audit report including XAI & RAG citations
