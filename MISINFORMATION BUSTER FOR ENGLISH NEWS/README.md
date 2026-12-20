# Multimodal Multilingual Misinformation Buster (English, Urdu, Pashto & Roman Script)

An AI-powered **Multimodal & Multilingual Fact-Checking Platform** supporting **URLs**, **Direct Text**, **News Screenshots / TV Tickers**, and **News Videos / Reels** across **English**, **Urdu**, **Pashto**, and **Roman script** — backed by **XLM-RoBERTa**, **Whisper ASR**, **Multilingual OCR + ELA Visual Forensics**, **Live Agentic RAG (FAISS + DuckDuckGo + Trusted RSS + Google Fact Check)**, and **Explainable AI (XAI)**.

## Multimodal Architecture

```mermaid
flowchart LR
    U[User Inputs: URL / Text / Image / Video] --> R{FastAPI Router /api/v1}
    R -->|URL| US[url_scraper: Trafilatura + Newspaper + BS4]
    R -->|Image| IV[image_verifier: Multilingual OCR + OpenCV/Pillow ELA Forensics]
    R -->|Video / Reel| VV[video_verifier: FFmpeg + yt-dlp + Whisper ASR + Keyframe OCR]
    US --> CL[Multilingual XLM-RoBERTa Classifier]
    IV --> CL
    VV --> CL
    R -->|Direct Text| CL
    CL --> RAG[rag_pipeline: DuckDuckGo + BBC/Dawn/Reuters RSS + Google Fact Check + FAISS]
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
│   ├── video_verifier/           # FFmpeg + yt-dlp + Whisper ASR + OpenCV keyframe OCR
│   ├── rag_pipeline/             # DuckDuckGo + Trusted News RSS + Google Fact Check + FAISS
│   ├── xai_explainer/            # LIME token perturbation + Roman/Urdu/Pashto/English XAI
│   ├── tests/                    # Unit & multimodal API tests
│   └── main.py                   # FastAPI server + Auth + Analytics + PDF audit export
├── misinformation-buster-extension/ # Chrome Extension (Manifest V3)
├── datasets/                     # Multilingual samples, evaluation harness & Colab trainer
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

## News source matching

The live RAG pipeline searches Pakistani fact checks (Soch Fact Check and AFP Pakistan) and reporting (Dawn, Geo, The News, Express Tribune), plus international reporting (BBC, Reuters, AP, Al Jazeera). ARY and Samaa are also recognized as news domains. It ranks retrieved headlines and snippets with character n-gram TF-IDF similarity and shows source links in `rag_evidence`. Google Fact Check ratings are queried when `GOOGLE_FACT_CHECK_API_KEY` is configured. The XLM-R classifier supplies a preliminary REAL/FAKE signal, but returns `UNVERIFIED` when its larger class score is 60% or lower. This abstention threshold is provisional and unvalidated; neither the model score nor source similarity proves a claim true or false. Without a clear source comparison, RAG also returns `UNVERIFIED`.

## API Endpoints (`/api/v1`)

- `POST /api/v1/analyze` — Analyze a news article URL, social video URL, or direct text (`en`, `ur`, `ps`, `roman`)
- `POST /api/v1/analyze/image` — Upload a screenshot/TV ticker (`multipart/form-data`) for OCR + ELA tampering forensics + RAG + XAI
- `POST /api/v1/analyze/video` — Upload a video clip or provide a `video_url` for Whisper ASR + keyframe ticker OCR + RAG + XAI
- `POST /api/v1/chat` — Context-aware AI media-literacy assistant
- `GET /api/v1/analytics` — Account analytics with modality breakdown
- `POST /api/v1/report/pdf` — Downloadable PDF credibility audit report including XAI & RAG citations
