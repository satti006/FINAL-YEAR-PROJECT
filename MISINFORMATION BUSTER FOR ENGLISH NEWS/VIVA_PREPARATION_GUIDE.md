# FYP Viva Preparation Guide — Multimodal Multilingual Misinformation Buster

> **Purpose of this file:** Yeh complete viva handbook aap ko har module, library, algorithm, formula, database design, aur expected viva questions ko detail aur asaan Urdu/English mein samjhane ke liye banaya gaya hai, taake aap apne FYP panel aur supervisor ke samne har cheez confidence se explain kar sakein.

---

## 1. Two-Minute Viva Intro (Elevator Pitch)

Jab teacher/panel pooche *"Apne project ka introduction dein"* to aap is tarah shuru karein:

> **"Sir/Ma'am, hamara Final Year Project ek AI-powered Multimodal aur Multilingual Misinformation Detection System hai jo English, Urdu, Pashto aur Roman Urdu/Pashto ko support karta hai. Pehle hamara baseline system sirf English news URLs aur plain text verify karta tha. Lekin Pakistan mein real-world fake news WhatsApp, TikTok aur Facebook par edited news screenshots, fake TV tickers aur manipulated/dubbed videos ke zariye phailti hai. Isliye hum ne isko 4-input Multimodal platform mein upgrade kiya hai: News URLs, Direct Text, Images/Screenshots, aur Videos/Reels. Is mein hum ne Multilingual XLM-RoBERTa transformer, Multilingual OCR + Error Level Analysis (ELA) visual forensics, Whisper ASR + Keyframe OCR, FAISS-based Live Agentic RAG (Dawn, BBC Urdu/Pashto, Reuters, Google Fact Check), aur LIME-style Explainable AI (XAI) integrate kiya hai—tamaam features ek React web app, FastAPI backend, SQLite analytics dashboard, PDF audit report aur Chrome Extension ke zariye kaam karte hain."**

### Baseline vs. Upgraded System (Quick Comparison)

| Dimension | Baseline System (Purana) | Upgraded Multimodal System (Naya) |
|---|---|---|
| **Inputs** | Sirf Article URL aur Direct Text | **4 Modes:** News URLs, Direct Text, News Images/Screenshots, News Videos/Reels |
| **Languages** | English + basic Urdu/Pashto | **English, Urdu, Pashto, aur Roman Script (Roman Urdu/Pashto)** |
| **Image Check** | Mojood nahi tha | **Multilingual OCR + ELA Visual Forensics + EXIF Metadata Check** |
| **Video Check** | Mojood nahi tha | **FFmpeg Audio Extraction + Whisper ASR + OpenCV Keyframe Ticker OCR** |
| **Fact-Checking** | Sirf optional Google Fact Check API | **Live Agentic RAG:** DuckDuckGo + BBC/Dawn RSS + Google Fact Check + **FAISS Vector Ranking** |
| **Explainability (XAI)** | Sirf sentence regex flags | **LIME-style Token Perturbation** + keyword weights + multilingual XAI summary |

---

## 2. Complete System Architecture

```mermaid
flowchart TB
    FE["React + Vite Frontend (4 Tabs: URL | Text | Image | Video) & Chrome Extension"]
    API["FastAPI Backend (/api/v1) + JWT Auth + SQLite"]
    
    FE -->|REST / Multipart Upload| API

    API -->|Article URL| US["1. url_scraper (Trafilatura -> Newspaper -> BS4)"]
    API -->|Image Upload| IV["2. image_verifier (Multilingual OCR + Pillow/OpenCV ELA)"]
    API -->|Video Upload / Link| VV["3. video_verifier (yt-dlp + FFmpeg + Whisper ASR + Keyframe OCR)"]
    API -->|Direct Text| CL

    US --> CL["4. XLM-RoBERTa Classifier (448-token overlapping chunks)"]
    IV --> CL
    VV --> CL

    CL --> RAG["5. rag_pipeline (DuckDuckGo + Trusted RSS + Google Fact Check + FAISS)"]
    CL --> XAI["6. xai_explainer (LIME Token Perturbation + Roman/Ur/Ps/En Summary)"]

    RAG --> OUT["Unified Result + ELA Heatmap + Keyframes + Citations + PDF Report"]
    XAI --> OUT
```

### Folder Structure (Aap ke Project Mein Har File Kahan Hai)

- `MISINFORMATION BUSTER FOR ENGLISH NEWS/misinformation-buster-backend/`
  - `main.py` — Central FastAPI server, JWT Auth, SQLite database, classification, RAG/XAI orchestration, aur PDF audit export.
  - `url_scraper/extractor.py` — Multi-engine news article scraper (`Trafilatura`, `Newspaper`, `BeautifulSoup4`) aur video URL detector.
  - `image_verifier/ocr.py` — Multilingual OCR (`OpenAI Vision`, `Gemini Vision`, `PaddleOCR`, `Tesseract`, `EasyOCR`).
  - `image_verifier/forensics.py` — Visual tampering forensics (ELA Heatmap, 4×4 regional variance, Laplacian sharpness contrast, EXIF/software check).
  - `video_verifier/processor.py` — `yt-dlp` download, FFmpeg WAV audio extraction, Whisper ASR (`openai-whisper-1` / `faster-whisper`), aur OpenCV keyframe ticker OCR.
  - `rag_pipeline/engine.py` — Live Agentic RAG (`ddgs`, trusted RSS feeds, Google Fact Check API, `FAISS IndexFlatIP` + TF-IDF ranking, LLM corroboration).
  - `xai_explainer/explainer.py` — Roman script detection, multilingual lexical heuristics, LIME-style perturbation weights, aur XAI explanation generator.
  - `frontend/src/` — React + Vite Web UI (`App.jsx`, `AnalysisBreakdown.jsx`, `Dashboard.jsx`, `ChatAssistant.jsx`, `apiClient.js`, `styles.css`).
  - `tests/test_auth_flow.py` — 25 automated unit & endpoint tests.
- `MISINFORMATION BUSTER FOR ENGLISH NEWS/misinformation-buster-extension/` — Chrome Extension (Manifest V3: `manifest.json`, `popup.html`, `popup.js`).
- `MISINFORMATION BUSTER FOR ENGLISH NEWS/datasets/` — `multilingual_samples.json`, `evaluate.py`, aur Colab/Kaggle fine-tuning script `train_xlmr_multimodal.py`.

---

## 3. Har Module Ki Tafseel (Step-by-Step Technical Explanation)

### Module 1: Multi-Engine URL Scraper (`url_scraper/extractor.py`)

**Kya kaam karta hai?**
Jab user koi news link paste karta hai, to aksar websites ads, menus, sidebars ya bot-blocking ki wajah se single scraper ko fail kar deti hain. Isliye hum ne **3-stage waterfall extractor** banaya hai:

1. **HTTP Fetch:** `requests.get()` realistic browser `User-Agent` aur `Accept-Language: en-US,en;q=0.9,ur;q=0.8,ps;q=0.7` headers ke sath HTML fetch karta hai (timeout 12s).
2. **Stage 1 — Trafilatura (`_extract_with_trafilatura`):** Sab se pehle `trafilatura.bare_extraction(..., favor_precision=True)` HTML se clean headline, body text, author, date aur top image nikalta hai (navigation/comments hata kar).
3. **Stage 2 — Newspaper Fallback (`_extract_with_newspaper`):** Agar Trafilatura fail ho ya 50 characters se kam text mile, to `newspaper.Article` run hota hai.
4. **Stage 3 — BeautifulSoup4 Fallback (`_extract_with_bs4`):** Agar dono fail hon, to BeautifulSoup `<script>`, `<style>`, `<nav>`, `<footer>`, `<header>`, `<aside>` tags remove karke `<p>` paragraphs (>= 25 chars) aur OpenGraph `og:title` / `article:published_time` meta tags se text nikalta hai.
5. **Smart Video Link Detection (`is_likely_video_url`):** Agar URL YouTube, TikTok, Facebook Watch/Reel, Instagram Reel, X/Twitter, Dailymotion, Vimeo ya `.mp4`/`.webm` ka ho, to `/api/v1/analyze` automatically usay article ki bajaye **Video Verification pipeline** par route kar deta hai!

> **Viva Tip:** Agar teacher pooche *"Trafilatura aur Newspaper dono kyun lagaye?"* → Jawab: *"Trafilatura modern news boilerplate removal mein best hai, lekin kuch dynamic ya unusual HTML layouts par Newspaper ya BeautifulSoup4 fallback reliability ensure karta hai — isliye 3-layer fallback design kiya gaya hai."*

---

### Module 2: Image / Screenshot Verification (`image_verifier/`)

Real-world fake news aksar WhatsApp forwards ya fake TV breaking news tickers ki shakal mein aati hai. Iske **2 hissay** hain:

#### Part A: Visual Tampering Forensics (`image_verifier/forensics.py`)
Is mein **Error Level Analysis (ELA)** use hoti hai:
1. **ELA Principle (Main Concept):** Jab koi JPEG image save hoti hai, poori image par ek uniform compression error hota hai. Agar koi shakhs Photoshop/Canva/PicsArt mein purane TV screenshot par **naya fake text ticker paste** kare aur dubara save kare, to pasted hisse aur original background ki compression residual density alag hoti hai.
2. **Hamari Implementation (`analyze_image_forensics`):**
   - Original image ko RGB mein convert karke in-memory **JPEG Quality = 90** par recompress kiya jata hai.
   - `ImageChops.difference(rgb_image, recompressed)` se pixel-wise absolute difference nikala jata hai.
   - Metrics calculate hote hain:
     - `mean_ela` aur `max_ela`
     - `high_diff_ratio`: Kitne % pixels ka average ELA residual `12.0` se zyada hai.
     - `regional_ela_variance`: Image ko **4×4 grid (16 regions)** mein divide karke har region ke mean ELA ka standard deviation (`np.std(cell_means)`) nikala jata hai. Agar ek corner (jaise bottom ticker) mein editing hui ho to regional variance high ho jata hai!
   - **Overlay Sharpness Contrast (`_compute_overlay_sharpness_variance`):** OpenCV `cv2.Laplacian` se 4×4 regions ki edge sharpness ka coefficient of variation (`std / mean`) check hota hai — crisp pasted text background se sharp contrast dikhata hai.
   - **Metadata & Software Check (`_extract_metadata`):** EXIF aur PNG info tags scan hote hain (`photoshop`, `canva`, `picsart`, `gimp`, `snapseed`, `pixellab`, `capcut`, etc.). JPEG mein EXIF stripped hona bhi WhatsApp/social re-encoding warning deta hai.
   - **Tampering Score (0–100) & Heatmap:** In signals ko combine karke `tampering_score` aur `tampering_risk` (`low < 25`, `medium 25–54.99`, `high >= 55`) banta hai, aur `ImageEnhance.Brightness` se amplified **ELA Heatmap PNG (base64 data URL)** frontend par dikhaya jata hai.

#### Part B: Multilingual OCR (`image_verifier/ocr.py`)
1. **Provider Chain (`extract_text_from_image`):**
   - **Primary:** **OpenAI Vision (`gpt-4o-mini`)** — Urdu **Nastaliq** aur Pashto scripts standard OCR tools ke liye mushkil hoti hain, jabke Vision LLM Nastaliq tickers, headlines, aur channel branding (jaise Geo, Dawn, ARY, BBC Urdu) high accuracy se JSON format mein read karta hai bina translate kiye.
   - **Secondary Cloud Fallback:** **Gemini Vision (`gemini-2.0-flash`)** agar `GEMINI_API_KEY` set ho.
   - **Local Open-Source Fallbacks:** `PaddleOCR` → `Tesseract (eng+urd+pus)` → `EasyOCR` (agar system mein installed hon).
2. **Integration with Classifier (`POST /api/v1/analyze/image`):**
   - Pehle forensics aur OCR run hote hain.
   - Extracted text ko XLM-RoBERTa classifier par chalaya jata hai.
   - Agar `tampering_risk == "high"` ho, to authenticity score mein visual penalty apply hoti hai: `adjusted_score = max(0.0, score - min(20.0, tampering_score * 0.25))`.

---

### Module 3: Video / Reel Verification (`video_verifier/processor.py`)

Fake news videos ya to AI/dubbed audio use karti hain ya purani video par naya breaking ticker laga deti hain. Hamara pipeline **Audio + Visual** dono verify karta hai:

1. **Video Ingestion:**
   - Direct upload (`verify_video_bytes`, max **60 MB**, formats: `.mp4`, `.mov`, `.webm`, `.mkv`, `.avi`)
   - Ya social media URL (`verify_video_url`) via **`yt-dlp`** (max 50 MB mp4 stream download karta hai `tempfile.TemporaryDirectory` mein).
2. **Audio Extraction (`_extract_audio_wav`):**
   - System `ffmpeg` ya pip-installed `imageio-ffmpeg` binary use karke video se **16 kHz, mono, 16-bit PCM WAV** audio extract ki jati hai (first 180 seconds tak cap for fast response).
3. **Speech-to-Text (`_transcribe_audio`):**
   - Supports **OpenAI Whisper (`whisper-1`)** aur local open-source **`faster-whisper`** (`CTranslate2` CPU `int8`, configurable via `ASR_PROVIDER=auto|faster_whisper` aur `WHISPER_MODEL_SIZE=base`).
   - English, Urdu aur Pashto spoken audio ko text mein convert karta hai.
4. **Keyframe Extraction & Chyron OCR (`_extract_keyframes`):**
   - OpenCV `cv2.VideoCapture` video duration ke mutabiq har ~4 seconds par up to **4 keyframes** capture karta hai (960px width par resize karke JPEG thumbnails banata hai).
   - Pehle 3 keyframes par `image_verifier.extract_text_from_image` run hota hai taake screen par chalne wali breaking news strips/tickers aur channel logo read ho sakein.
5. **Audio-Visual Fusion & Consistency Check:**
   - Spoken `transcript` + `on_screen_text` ko combine karke XLM-RoBERTa, RAG, aur XAI ko diya jata hai.
   - Agar spoken audio aur on-screen ticker ke keywords mein overlap zero ho (for English clips), to system out-of-context/dubbed clip ki warning note add karta hai.

---

### Module 4: Multilingual NLP Classifier (`main.py`)

- **Model:** Hugging Face checkpoint `desirekkorda/multilingual-fake-news-xlmr-v3` (jo **XLM-RoBERTa** architecture par based hai — cross-lingual transformer jo 100+ languages including English, Urdu, Pashto aur Latin/Roman script tokenize kar sakta hai).
- **Long-Article Sliding Window (`split_model_chunks`):**
  - Transformer ki 512-token limit hoti hai. Isliye hum up to **50,000 characters** tak ke text ko **448 tokens** ke chunks mein split karte hain with **64 tokens overlap** (`stride = 384`).
  - Har chunk ka weight uske newly covered tokens (`new_tokens`) ke barabar hota hai, aur final `authenticity_score` token-weighted average se nikalta hai:
    $$\text{Score} = \frac{\sum (P(\text{REAL}_i) \times \text{weight}_i)}{\sum \text{weight}_i} \times 100$$
- **Verdict & Risk Thresholds:**
  - `score > 60` → `REAL` (Likely credible); `score < 40` → `FAKE` (Potential misinformation); `40 <= score <= 60` → `UNVERIFIED`.
  - `confidence = max(score, 100 - score)`
  - `UNVERIFIED` is a provisional abstention for borderline scores, not a fact-check or an accuracy guarantee.
  - `risk_level`: `low` (`score >= 70`), `medium` (`40 <= score < 70`), `high` (`score < 40`).
- **In-Memory Caching:** Same `(language, text)` dobara aane par `analysis_cache` (thread-safe via `cache_lock`) fast response deta hai.

---

### Module 5: Live Agentic RAG Fact-Checking Engine (`rag_pipeline/engine.py`)

Sirf ML classifier style aur wording dekhta hai — woh yeh nahi jaanta ke aaj kya news real hai. Is gap ko **RAG (Retrieval-Augmented Generation)** fill karta hai:

1. **Claim Extraction & Query Rewriting (`_extract_search_query`, `_rewrite_query_for_search`):**
   - Headline ya pehli meaningful sentence (max 220 chars) nikali jati hai.
   - Agar `OPENAI_API_KEY` mojood ho, to LLM query ko 2 concise web-search queries mein rewrite karta hai (e.g., agar claim Urdu/Pashto/Roman Urdu mein ho to ek original keywords query aur ek English news search query banata hai taake international aur Pakistani outlets dono match hon).
2. **Multi-Source Live Retrieval:**
   - **DuckDuckGo (`ddgs`):** Pehli query reputable news domains (`bbc.com`, `dawn.com`, `reuters.com`, `geo.tv`, `sochfactcheck.com`) par search hoti hai, aur fallback mein open web search.
   - **Trusted News RSS Feeds (`_fetch_trusted_rss`):** Agar search results kam hon to live XML RSS fetch hota hai:
     - English: `Dawn News`, `BBC World`
     - Urdu: `BBC Urdu`
     - Pashto: `BBC Pashto`
   - **Google Fact Check Tools API (`search_fact_checks`):** Agar `GOOGLE_FACT_CHECK_API_KEY` set ho to existing fact-checker ratings fetch karta hai.
3. **FAISS Vector Indexing & Semantic Ranking (`_rank_evidence_with_faiss`):**
   - Tamam retrieved titles + snippets aur query ko **TF-IDF character n-gram vectorizer** (`analyzer="char_wb"`, `ngram_range=(3, 5)`, `max_features=4096`) se vectors mein convert kiya jata hai (character n-grams English, Urdu, Pashto aur Roman Urdu spelling variations par fast aur language-agnostic kaam karte hain bina GPU ke!).
   - Vectors ko L2-normalize karke **`faiss.IndexFlatIP`** (Inner Product = Cosine Similarity) mein add kiya jata hai.
   - Trusted domain (`TRUSTED_DOMAINS`) wale results ko `+0.08` boost milta hai aur top 5 evidence items return hote hain.
4. **RAG Synthesis (`_synthesize_rag_verdict`):**
   - LLM (ya fallback FAISS threshold `>= 0.35` with trusted outlet hit) retrieved evidence ko claim se compare karke verdict deta hai:
     - `SUPPORTED` (reputable news confirms the claim)
     - `CONTRADICTED` (evidence/fact-checks debunk it)
     - `UNVERIFIED` (insufficient or unrelated evidence)
   - Har evidence ke sath clickable URL, source domain, trusted badge, aur FAISS similarity % dikhaya jata hai.

---

### Module 6: Explainable AI (XAI) & Roman Script (`xai_explainer/explainer.py`)

Teachers viva mein aksar poochte hain: *"Model black-box hai, user ko kaise pata chalega ke score kam ya zyada kyun aaya?"* — Iske liye hum ne **3-layer XAI** banaya hai:

1. **Roman Script Detection (`detect_language`):**
   - Pashto unique characters (`ټ ډ ړ ږ ښ ګ ڼ ۍ ې`) se `ps`, Arabic/Urdu Unicode block (`\u0600-\u06FF`) se `ur`, aur Roman markers (`khabar`, `yeh`, `hai`, `sazish`, `haqeeqat`, `laazmi`, `awam`, `hukumat`) ke >= 2 matches par `roman` detect hota hai.
2. **LIME-Style Local Perturbation (`_lime_token_attributions`):**
   - Text ke top candidate tokens (up to 10 tokens, stopwords skip karke) ko ek-ek karke `[UNK]` se mask kiya jata hai aur XLM-RoBERTa ke probability shift $\Delta P = (P_{\text{masked}}(\text{REAL}) - P_{\text{original}}(\text{REAL})) \times 100$ ko measure kiya jata hai.
   - Agar kisi word ko hatane se `REAL` probability barh jaye ($\Delta P > 0$), to woh word `fake_indicator` hai; warna `credible_indicator`.
   - Iske sath multilingual lexical cues (Clickbait, Absolute Claims, Emotive Words — English, Urdu, Pashto, aur Roman Urdu mein) bhi highlight hote hain.
3. **Multilingual XAI Summary (`explain_prediction`):**
   - OpenAI (ya deterministic template fallback) influential tokens, RAG verdict, aur image/video forensic findings ko mila kar user ki selected language (`en`, `ur`, `ps`, `roman`) mein 2–3 sentences ki plain-language explanation generate karta hai.

---

### Module 7: Auth, Database, PDF Audit, Frontend & Extension

- **Authentication & Security (`main.py`):**
  - Passwords plain text mein save nahi hote; **salted `scrypt`** (`n=2^14, r=8, p=1`) use hota hai.
  - Registration par 6-digit OTP HMAC-SHA256 hash ke sath SQLite mein save hota hai aur SMTP email par jata hai (10 min expiry, max 5 attempts, 60s resend cooldown). Forgot/Reset password flow bhi OTP-verified hai.
  - Login par **12-hour HS256 JWT** milta hai jo har protected endpoint (`/analyze`, `/analyze/image`, `/analyze/video`, `/chat`, `/analytics`, `/report/pdf`) par `Bearer` token se verify hota hai.
- **SQLite Database (`users.sqlite3`):**
  - 3 tables: `users`, `password_reset_codes`, aur `analysis_history` (jis mein `input_mode`, `verdict`, `score`, `risk_level`, `flagged_sentences`, `fact_checks`, aur `multimodal_details` JSON store hota hai).
- **PDF Audit Report (`/api/v1/report/pdf`):**
  - `ReportLab` se downloadable PDF generate hota hai jis mein Headline, Input Modality, Language, Authenticity Score table, Flagged Passages, XAI Summary, aur Live RAG clickable citations shamil hoti hain.
- **React + Vite Frontend (`frontend/src/`):**
  - 4 Input Tabs (`Article URL`, `Paste Text`, `Image / Screenshot`, `Video / Reel`), 4 UI & Content Languages (`English`, `اردو`, `پښتو`, `Roman Urdu` with automatic `LTR`/`RTL` layout switching), ELA Heatmap viewer, Video Keyframe gallery, RAG evidence cards, Dashboard CSV export, aur floating AI News Assistant chat (`ChatAssistant.jsx`).
- **Chrome Extension (`misinformation-buster-extension/`):**
  - Manifest V3 popup jo active browser tab ki URL ko signed-in user ke JWT ke sath `/api/v1/analyze` par bhejta hai aur Verdict + Authenticity % + Risk + RAG Verdict dikhata hai.

---

## 4. Expected Viva Questions & Best Answers (Top 15 Q&A)

**Q1: Aap ne fake news classification ke liye XLM-RoBERTa (`xlmr-v3`) hi kyun choose kiya?**
> **Ans:** Kyunke hamara system multilingual hai (English, Urdu, Pashto, Roman script). Standard BERT sirf English par trained hota hai, jabke XLM-RoBERTa 100+ languages ke cross-lingual representations par pre-trained hai. Is se hum ek hi unified model se Urdu, Pashto, English aur Roman text par inference aur chunking kar sakte hain.

**Q2: Transformer models ki 512 tokens limit hoti hai; agar news article lamba ho to aap kya karte hain?**
> **Ans:** Hum ne `split_model_chunks()` implement kiya hai jo article ko **448 tokens** ke overlapping chunks mein divide karta hai (**64 tokens overlap**, up to 50,000 chars). Har chunk ka score uske newly covered tokens ke weight ke hisaab se aggregate hota hai, taake article ka koi hissa ignore na ho.

**Q3: Image verification mein ELA (Error Level Analysis) kya hoti hai aur yeh fake screenshots kaise pakarti hai?**
> **Ans:** ELA ek image ko fixed JPEG quality (90) par dubara compress karke original aur recompressed image ka pixel difference leti hai. Agar kisi news screenshot par fake text ticker ya edited headline alag se paste ki gayi ho, to us region ka compression error residual aur Laplacian sharpness baqi image se mukhtalif hota hai — jise hum 4×4 grid variance aur heatmap se detect karte hain.

**Q4: Urdu (Nastaliq) aur Pashto text ke liye aap ne OCR kaise handle kiya? Standard Tesseract aksar fail ho jata hai.**
> **Ans:** Bilkul sir, Nastaliq Urdu ligatures aur tilted TV tickers par traditional OCR kamzor hota hai. Isliye hum ne multi-provider OCR chain banayi hai jisme **Vision LLM (`OpenAI Vision` / `Gemini Vision`)** primary hai jo Nastaliq aur Pashto tickers ko accurately read karta hai, aur fallback ke taur par local open-source engines (`PaddleOCR`, `Tesseract urd+pus`, `EasyOCR`) bhi integrated hain.

**Q5: Video verification kaise kaam karti hai? Sirf audio dekhti hai ya visuals bhi?**
> **Ans:** Dono dekhti hai (Audio-Visual fusion). `yt-dlp` ya file upload se video aati hai → `FFmpeg` 16 kHz mono WAV audio nikalta hai → **Whisper ASR** (`openai-whisper-1` / `faster-whisper`) speech transcribe karta hai → aur saath hi **OpenCV** keyframes sample karke un par **Ticker OCR** chalata hai. Phir spoken transcript aur screen text dono ko combine karke verify kiya jata hai.

**Q6: RAG (Retrieval-Augmented Generation) ki zaroorat kyun pari jab classifier pehle se mojood tha?**
> **Ans:** ML classifier sirf text ke pattern aur sensational tone se signal deta hai, woh real-time breaking news facts nahi jaanta (e.g., *"Aaj State Bank ne rate change kiya ya nahi"*). Live Agentic RAG DuckDuckGo, Dawn/BBC Urdu/BBC Pashto RSS, aur Google Fact Check se taaza evidence nikal kar claim ko cross-check karta hai aur source links deta hai.

**Q7: RAG mein aap ne FAISS ke sath TF-IDF character n-grams kyun use kiye, heavy neural embeddings kyun nahi?**
> **Ans:** Do wajahon se: (1) Hamara backend CPU environment par fast run hota hai — TF-IDF (`char_wb` 3–5 n-grams) + `faiss.IndexFlatIP` milliseconds mein bina extra 500MB model download ke run ho jata hai; (2) Character n-grams English, Urdu, Pashto aur Roman Urdu ki spelling variations par robustly match karte hain.

**Q8: Explainable AI (XAI) mein LIME perturbation kaise kaam karti hai?**
> **Ans:** Hum input text ke key candidate words ko ek-ek karke `[UNK]` se mask karte hain aur dekhte hain ke XLM-RoBERTa ke `REAL` probability score mein kitna shift aata hai. Jis word ko hatane se score sab se zyada badle, woh word model ke faisle mein sab se zyada influential (`fake_indicator` ya `credible_indicator`) mana jata hai.

**Q9: Roman Urdu ko kaise support kiya gaya hai?**
> **Ans:** `xai_explainer` mein `detect_language()` common Roman Urdu/Pashto words (`khabar`, `sazish`, `haqeeqat`, `laazmi`, etc.) se Roman script pehchanta hai, Roman clickbait/emotive lexicons check karta hai, aur RAG query rewriter Roman Urdu claim ko English/Urdu search queries mein convert karke live news search kar sakta hai.

**Q10: Aap ke project mein authentication aur security ka kya intezaam hai?**
> **Ans:** Passwords salted `scrypt` hash mein store hote hain, email verification aur password reset ke liye 6-digit HMAC-hashed OTP use hota hai (10 min expiry, 5 max attempts), aur API routes 12-hour `HS256` JWT bearer tokens se protected hain.

**Q11: Datasets aur Evaluation ka kya setup hai?**
> **Ans:** `datasets/` folder mein `multilingual_samples.json` (English, Urdu, Pashto, Roman samples), `evaluate.py` evaluation script, aur `train_xlmr_multimodal.py` Hugging Face Trainer script mojood hai jo free Google Colab / Kaggle T4 GPU par XLM-RoBERTa ko fine-tune karne ke liye ready hai.

**Q12: Kya yeh system 100% guarantee deta hai ke koi khabar sach hai ya jhoot?**
> **Ans:** Nahi — hum ne UI, API, Chat Assistant aur PDF report mein explicitly disclaimer rakha hai ke ML classifier aur heuristics experimental credibility signals hain, final proof nahi. Isliye RAG source links aur fact-check records user ko independent verification ke liye dikhaye jate hain.

**Q13: System ki limitations aur Future Work kya hain?**
> **Ans:**
> - **Limitations:** XLM-RoBERTa checkpoint ka Urdu/Pashto par dedicated labeled benchmark dataset ke bina calibration limited hai; deepfake lip-sync / GAN face detection abhi shamil nahi (sirf ELA + audio-visual check hai); live RAG internet access par depend karta hai.
> - **Future Work:** Annotated Pashto & Roman Urdu dataset par XLM-RoBERTa fine-tune karna (`train_xlmr_multimodal.py`), video deepfake frame detector add karna, aur WhatsApp/Telegram bot integration.

**Q14: Aap ne testing kaise ki?**
> **Ans:** `tests/test_auth_flow.py` mein 25 automated `unittest` cases hain jo Auth OTP/JWT flow, XLM-R chunk aggregation, Image ELA forensics + `/analyze/image`, Video endpoint + `/analyze/video`, FAISS RAG ranking, Roman/XAI perturbation, aur PDF report generation ko verify karte hain.

**Q15: Frontend aur Extension backend se kaise communicate karte hain?**
> **Ans:** Dono REST API prefix `/api/v1` use karte hain. Frontend `apiClient.js` ke zariye JSON (URL/Text/Chat) aur `FormData` (Image/Video multipart uploads) bhejta hai with `Authorization: Bearer <token>`. Chrome extension bhi same `/api/v1/login` aur `/api/v1/analyze` endpoints use karta hai.

---

## 5. Viva Day Live Demo Script (5-Minute Checklist)

Viva ke waqt laptop par pehle se server chalayein:
```powershell
npm --prefix "MISINFORMATION BUSTER FOR ENGLISH NEWS" run dev
```
Aur `http://127.0.0.1:8000` open kar lein. Demo is sequence mein dikhayein:

1. **Login / Dashboard:** Sign in karke dikhayein ke JWT Auth + Analytics Dashboard (Modality breakdown + 7-day chart + History CSV export) kaam kar raha hai.
2. **Tab 1 — URL Mode:** Kisi reputable news article (e.g., Dawn ya BBC) ka link paste karein → Trafilatura extraction, XLM-R score, XAI keyword chips, aur Live RAG source links dikhayein.
3. **Tab 2 — Paste Text (Roman Urdu / Urdu):** `datasets/multilingual_samples.json` se `roman-01` ya `ur-01` copy-paste karein, language `Roman Urdu` ya `Urdu` select karein → Clickbait + XAI highlighted tokens + RAG status dikhayein.
4. **Tab 3 — Image / Screenshot:** Koi fake/edited news screenshot ya TV ticker upload karein → **OCR extracted text**, **ELA Tampering Risk**, aur **ELA Heatmap image** dikhayein (examiners ko visual heatmap bohat impress karta hai!).
5. **Tab 4 — Video / Reel:** Ek chhota MP4 news clip ya YouTube news link dein → **Whisper Spoken Transcript**, **Keyframe Thumbnails + Ticker OCR**, aur **RAG evidence** dikhayein.
6. **PDF Audit & AI Assistant:** Neeche **"Export PDF audit report"** click karke generated PDF kholein, aur corner mein **AI News Assistant** open karke poochein *"Explain why this got this score."*
