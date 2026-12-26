# Misinformation Buster — Project and Viva Guide

This guide explains what the project does, how its parts work together, and how to describe it in a viva. It covers the complete application, not only the React frontend.

For installation, environment configuration, LAN testing, and deployment instructions, see the [main project README](../../README.md).

## 1. Project overview

Misinformation Buster is a web application, with a companion Chrome extension, that gives users an AI-generated credibility signal for a news article. A user can submit either an article URL or pasted text. The backend obtains or accepts the article text, passes it to a pretrained text-classification model, and returns a verdict and supporting indicators.

The project combines:

- **Machine learning inference** using a pretrained multilingual XLM-R text classifier.
- **Rule-based text indicators** that flag selected wording patterns and calculate simple sentiment and clickbait indicators.
- **A web interface** for account management, article analysis, explanations, and personal activity history.
- **A FastAPI backend** that exposes versioned JSON APIs and serves the built web frontend.
- **SQLite persistence** for user accounts and analysis history.
- **A Chrome extension** that submits the active tab's URL to the same backend.

The output is a screening aid, not a fact-check. The classifier recognizes patterns learned from its training data; it does not retrieve independent evidence to verify each claim.

## 2. Main capabilities

### Article analysis

- Analyze pasted article text or a news article URL.
- Choose English, Urdu, or Pashto as the article language.
- View the model verdict (`REAL`, `FAKE`, or `UNVERIFIED`), an uncalibrated model score, an authenticity signal, and a low/medium/high risk band.
- Review flagged sentences and the wording categories that triggered them.
- See the extracted title and source domain when the URL extraction succeeds.

### Accounts and saved activity

- Register with an email address and password, then verify the email using a one-time code.
- Sign in and receive a time-limited bearer token for protected API requests.
- Request a password reset by email.
- View account-scoped scan totals, recent analyses, daily analysis volume, and flagged wording categories.
- Export recent dashboard history as CSV and request a PDF report for a saved analysis.

### AI news assistant

- Ask questions about the latest article analysis or general misinformation and media-literacy topics.
- The protected FastAPI chat endpoint sends the recent conversation and optional analysis context to Gemini; chat transcripts are not saved by this app.
- The Gemini API key is configured on the backend and is never sent to the browser.
- Configure `GEMINI_API_KEY` in `misinformation-buster-backend/.env` (copy `.env.example` as a starting point). The backend loads this file on startup; keep `.env` out of source control.

### Interfaces

- **React web app:** account forms, language selection, text/URL input, results, breakdown, dashboard, and a multilingual chat assistant.
- **Chrome extension:** sign in, analyze the current page URL, and open the web dashboard. It shares the backend and account system with the web app.

## 3. Architecture and data flow

```text
React web app ───────┐
                     ├── JSON requests /api/v1 ──> FastAPI backend
Chrome extension ────┘                               │
                                                    ├── URL article extraction
                                                    ├── XLM-R text classification
                                                    ├── Wording heuristics
                                                    └── SQLite accounts/history

Signed-in web chat ───────> protected /api/v1/chat ───────> Gemini API
```

### Text analysis flow

1. The user signs in; the frontend attaches the returned bearer token to protected API requests.
2. The user selects a language and submits either a URL or text. The API requires exactly one of these inputs.
3. For a URL, the backend downloads and parses the article with `newspaper4k`. It rejects a URL if it cannot extract at least 50 characters of article text. Pasted text must contain at least 30 characters.
4. The backend classifies the article text in overlapping tokenizer-aware chunks, up to 50,000 characters, with the Hugging Face Transformers text-classification pipeline.
5. The backend aggregates chunk signals into an uncalibrated authenticity score and risk band. Separate rule-based functions calculate wording indicators and flagged sentences.
6. If `GOOGLE_FACT_CHECK_API_KEY` is configured, the backend searches Google Fact Check Tools using the headline or opening sentence and returns any matching fact-check records separately from the classifier verdict. A missing key, failed lookup, or no matching record is reported explicitly; none of those outcomes proves a claim true or false.
7. The analysis and any returned fact-check records are saved in SQLite for the signed-in user, and the response is displayed in the frontend.
8. The dashboard requests the signed-in user's aggregate statistics and recent history from the API.

The extension follows the same protected analysis API flow, but sends the active browser tab's URL instead of pasted text.

## 4. Machine learning and scoring

### Classifier

The backend loads **`desirekkorda/multilingual-fake-news-xlmr-v3`** from Hugging Face using the `transformers` text-classification pipeline. XLM-R is a multilingual transformer model derived from the RoBERTa architecture.

The checkpoint config maps class `0` to `Legit` and class `1` to `Fake`. The backend maps recognized semantic labels directly and resolves generic labels such as `LABEL_1` through the loaded model's `id2label` config. Unknown labels cause an explicit analysis error rather than being silently treated as `FAKE`. The backend tokenizes the full article, analyzes overlapping chunks, then computes a token-weighted mean of the chunk-level `REAL` scores. The displayed `confidence` is the larger of that aggregate score and its inverse; neither value is a calibrated probability. The risk bands are application thresholds, not statistical guarantees.

To avoid forcing a binary answer on borderline model scores, the API returns `UNVERIFIED` when the larger class score is 60% or lower. This is a provisional abstention threshold, not a validated accuracy guarantee; it should be recalibrated using representative, independently labeled data before production use.

The model card does not document its training dataset or language-specific evaluation. This repository contains no labeled training dataset and has not fine-tuned the checkpoint. Separate dataset-preparation, evaluation, and explicitly invoked GPU training scaffolds are documented in the [main project README](../../README.md). In particular, Urdu and Pashto predictions should be described as experimental unless independently evaluated.

### Additional indicators (not separate trained models)

- **Clickbait index:** counts a small configured list of clickbait phrases and exclamation marks. It is a heuristic score, not a machine-learning prediction.
- **Flagged sentences:** splits text into sentences and flags matches for configured clickbait, absolute-claim, and emotionally loaded wording. It returns at most eight flagged sentences. Multiple matching categories increase the displayed severity.
- **Sentiment:** for English only, counts a small fixed list of positive and negative words. Urdu and Pashto sentiment is returned as `not_assessed`.
- **Domain trust score:** currently `null`. The application does not connect to a domain-reputation service.
- **External fact-check search:** optionally queries Google Fact Check Tools using only the article headline or opening sentence. Returned records are citations for a possibly similar claim, not automatic confirmation of the whole article. This API key belongs in the backend `.env`, never the frontend.

These features indicate patterns in wording and model output; none proves that an article or individual claim is true or false.

## 5. Technology stack

| Area | Technologies |
| --- | --- |
| Frontend | React 18, JavaScript, Vite, CSS |
| Backend/API | Python, FastAPI, Pydantic, Uvicorn |
| Machine learning | Hugging Face Transformers, XLM-R checkpoint, PyTorch |
| Article extraction | newspaper4k |
| Persistence | SQLite |
| Browser integration | Chrome Extension Manifest V3 |
| Reports and tests | ReportLab PDF generation, Python `unittest`, FastAPI `TestClient` |

## 6. Project structure

```text
MISINFORMATION BUSTER FOR ENGLISH NEWS/
├── README.md                         # Main setup, configuration, and deployment instructions
├── package.json                      # Root commands for install, build, and start
├── misinformation-buster-backend/
│   ├── main.py                        # FastAPI app, auth, analysis, SQLite, analytics, PDF
│   ├── requirements.txt               # Python backend dependencies
│   ├── users.sqlite3                  # Local development database (created/used by backend)
│   ├── tests/
│   │   └── test_auth_flow.py          # API/authentication and analysis flow tests
│   └── frontend/
│       ├── src/App.jsx                # Main web app and analysis/account user flows
│       ├── src/AnalysisBreakdown.jsx  # Displays score, heuristics, and flagged text
│       ├── src/Dashboard.jsx          # History, metrics, charts, and CSV export
│       ├── src/apiClient.js           # Shared web frontend API client
│       └── vite.config.js             # Frontend development server/proxy config
└── misinformation-buster-extension/
    ├── manifest.json                  # Chrome extension metadata and permissions
    ├── popup.html                      # Extension popup UI
    └── popup.js                        # Sign-in, active-page analysis, and settings
```

The root `package.json` provides convenience scripts. In the normal single-server setup, Vite builds the frontend and FastAPI serves the built files as well as the API. The frontend can also run separately through Vite during development.

## 7. API overview

The backend API is versioned under `/api/v1`.

| Endpoint | Purpose |
| --- | --- |
| `GET /api/v1/health` | Check whether the backend is running |
| `POST /api/v1/auth/register` | Create an account and send a verification code |
| `POST /api/v1/auth/verify` | Verify an email address |
| `POST /api/v1/auth/login` | Sign in and receive an access token |
| `POST /api/v1/auth/forgot-password` | Request a password-reset code |
| `POST /api/v1/auth/reset-password` | Reset an account password with the code |
| `GET /api/v1/auth/me` | Return the current authenticated user |
| `POST /api/v1/analyze` | Analyze one URL or one text value |
| `GET /api/v1/analytics` | Get the current user's dashboard data |
| `POST /api/v1/report/pdf` | Generate a PDF for a saved analysis |

Analysis requests use JSON such as `{"text":"Article text here","language":"en"}` or `{"url":"https://example.com/article","language":"en"}`. Supported language codes are `en`, `ur`, and `ps`. Analysis, dashboard, and PDF routes require a valid bearer token.

## 8. Data and account security

- SQLite stores account information, password hashes, one-time-code hashes, and analysis history.
- Passwords are stored as salted scrypt hashes rather than plain text.
- Verification and password-reset codes expire and have attempt limits. SMTP must be configured for email delivery; setup details are in the [main project README](../../README.md).
- The API returns a JWT after successful verification/sign-in. Protected requests include it in the `Authorization: Bearer ...` header.
- Analysis history and dashboard totals are queried by the signed-in user's email.

This describes the current project implementation. Before hosting it for real users, configure production secrets and HTTPS, review deployment hardening, and decide how long user data should be retained.

## 9. Running and testing

Use the [main project README](../../README.md) for the exact Windows installation and run commands, SMTP setup, local-network testing, and hosting instructions. In brief, the root scripts install/build the frontend and start the FastAPI server; the backend dependencies are installed in the project's `.venv`.

The backend tests include an authentication flow that checks registration, verification, sign-in, protection of analysis routes, and analysis/history behavior. They use a stub classifier so that the tests do not need to download or run the actual model. To run the suite from the backend directory, use:

```powershell
..\.venv\Scripts\python.exe -m unittest discover -s tests
```

The first normal backend startup loads the Hugging Face model, which may require an internet connection and can take time. The model weights are cached by the Hugging Face tooling after download.

## 10. Suggested viva demonstration

1. Explain the system diagram and identify the frontend, API, classifier, heuristics, and database.
2. Sign in with a verified account.
3. Select an article language and analyze pasted text; point out the minimum text length.
4. Show the verdict, confidence, authenticity signal, risk band, and any flagged sentence.
5. Analyze a URL if network access and the news site permit article extraction.
6. Open the dashboard and explain the personal history, summary metrics, and CSV export.
7. Explain how the extension submits the current tab's URL to the same API.
8. Clearly state the limitations: the result is not fact verification, heuristic indicators are simple, domain trust is not configured, and language-specific model performance is not established.

For a stable demo, use a verified account and have one short pasted-text example ready. URL extraction can fail if a site blocks automated access or does not expose article text in a format the extractor can parse.

## 11. Viva questions and short answers

### What problem does the project address?

It provides a quick AI-generated screening signal for news content and highlights selected wording patterns that may deserve closer review. It is intended to encourage critical reading, not replace fact-checking.

### Which model does it use?

It uses the Hugging Face checkpoint `desirekkorda/multilingual-fake-news-xlmr-v3` through Transformers' text-classification pipeline. XLM-R is the model architecture family; the checkpoint is the specific pretrained/fine-tuned model used by this project.

### Why use a pretrained model?

A pretrained model provides language representations learned from large text corpora and can be adapted for a classification task without training a transformer from scratch. This project loads the existing checkpoint for inference; it does not train the model as part of each analysis.

### Does the model prove an article is fake?

No. It produces a classification based on learned text patterns. It does not corroborate claims against trusted sources, and its confidence is not a calibrated probability that the article is true.

### What is the difference between confidence and authenticity score?

The displayed model score is the larger of the aggregate `REAL` score and its inverse; it is not a calibrated probability. The authenticity signal is the aggregate `REAL` score. When the displayed model score is 60% or lower, the app abstains and returns `UNVERIFIED` rather than forcing a binary verdict.

### What are the flagged sentences?

They are generated by deterministic phrase matching. The backend looks for configured clickbait, absolute, and emotionally loaded phrases, then returns matching sentences with the reasons. This is separate from the transformer classifier.

### Why is the domain trust score empty?

No reputation provider or domain-trust dataset is configured. The API returns `null` instead of inventing a score.

### What happens when a user submits a URL?

The backend downloads and parses the page using newspaper4k, extracts article text, checks that enough text was obtained, and then runs the same analysis path used for pasted text. Some websites may block extraction.

### How is user data stored?

SQLite stores users, verification/reset-code hashes, and per-user analysis records. Passwords are salted scrypt hashes. Dashboard queries are filtered to the authenticated user's account.

### What would you improve next?

Evaluate the model on a documented, representative dataset for each supported language; calibrate scores and thresholds; add evidence retrieval and source citations; configure a maintained domain-reputation source; improve multilingual heuristic coverage; and test URL extraction across a broader set of publishers.
