# Misinformation Buster

## Run the full app on one server (Windows)

From the project root, install the backend dependencies and the frontend dependencies, then build the React app:

```powershell
.\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r .\misinformation-buster-backend\requirements.txt
npm run install:frontend
npm run build
```

Start FastAPI, which serves both the built frontend and the analysis API at `http://127.0.0.1:8000`:

```powershell
npm run dev
```

The backend's Python environment must exist at `.venv` in the project root and contain the packages in `misinformation-buster-backend/requirements.txt`. You can also build once and use `npm start` for later runs.

The frontend-only Vite development server is available with `npm run frontend:dev`; it is optional and proxies API requests to FastAPI on port 8000.

## Test from another device on your Wi-Fi

The backend and Vite development server listen on all network interfaces for LAN testing. This makes them reachable by devices on the same trusted local network; it does not publish the app to the public internet.

1. Connect the computer running the project and the phone/tablet to the same Wi-Fi network.
2. On the computer, run `ipconfig` and note the active Wi-Fi adapter's **IPv4 Address** (for example, `192.168.1.25`).
3. Start the built app from the project root with `npm run dev`. On the other device, open `http://<COMPUTER-IP>:8000` (for example, `http://192.168.1.25:8000`). The API health check is at `http://<COMPUTER-IP>:8000/api/v1/health`.
4. For live frontend development instead, start the backend with `npm start` in one terminal and run `npm run frontend:dev` from the project root in another. Open `http://<COMPUTER-IP>:5173` on the other device; the Vite server proxies `/api` requests to the backend.
5. If Windows asks whether Python or Node.js may communicate on a network, allow access on **Private networks only**. If the connection still times out, check that the computer's firewall permits the app/port on the private network and that Wi-Fi client isolation is disabled on the router.

Use this only on a trusted network. Do not expose these development ports to public networks or configure router port forwarding. For access from outside your Wi-Fi, deploy the app to a hosting provider and use its HTTPS URL instead.

## Accounts and email verification

The app uses a local SQLite database at `misinformation-buster-backend/users.sqlite3`. Registration stores a salted scrypt password hash, and new accounts must verify a six-digit email code before signing in. Use **Forgot password?** on the sign-in screen to request a reset code at the registered email, then enter the code and a new password. Successfully resetting a pending account also verifies its email, since the user proved access to that mailbox. Reset codes expire after 10 minutes and are limited to five attempts; a new code can be requested after 60 seconds. Verification and password-reset codes are sent to the registered email address; the backend never prints them in the terminal. If email delivery fails, the app reports the SMTP error so you can retry.

For local development only, if you own the computer and cannot receive email, reset an account directly in the local SQLite database with this interactive script. It asks for a new password without displaying it and explicitly asks before verifying a pending account:

```powershell
.\.venv\Scripts\python.exe .\misinformation-buster-backend\reset_local_account.py
```

Use this only for your own local development database, not for a hosted or shared service. It changes the local account password and, if approved at the prompt, marks that account verified.

For Gmail, create a Google App Password for the sender account (do not use your normal Gmail password). In the same PowerShell window where you start the app, set the SMTP variables before starting the backend:

```powershell
$env:SMTP_HOST = "smtp.gmail.com"
$env:SMTP_PORT = "587"
$env:SMTP_USER = "your-sender@gmail.com"
$env:SMTP_PASSWORD = "your-16-character-google-app-password"
$env:SMTP_FROM = "your-sender@gmail.com"
$env:SMTP_USE_SSL = "false"
npm start
```

Keep the SMTP password private and never commit it. `npm run dev` also works after setting these variables in that same terminal. If SMTP is not configured, registration returns an email-delivery error instead of showing the verification code in the terminal. For production, also set `APP_ENV=production` and a stable `JWT_SECRET` containing at least 32 characters. Verification codes are never returned in API responses.

Sign-in returns a 12-hour JWT, which the web app and browser extension send when calling the protected analysis endpoints. The extension uses the same verified account as the web app.

## Language and model notes

The interface is available in English, Urdu, and Pashto. Select the article language separately before analysis; the URL/text analysis APIs accept `en`, `ur`, or `ps`.

The classifier is the XLM-R multilingual checkpoint [`desirekkorda/multilingual-fake-news-xlmr-v3`](https://huggingface.co/desirekkorda/multilingual-fake-news-xlmr-v3). Its model card does not document its training data, supported languages, or language-specific evaluation. Urdu/Pashto results therefore are not verified for those languages and should be treated as experimental model signals, not fact checks. The model weights are downloaded from Hugging Face the first time the backend starts, so the first launch needs internet access.

## Versioned API

All backend API routes are grouped under `/api/v1`, including account routes:

- `GET /api/v1/health`
- `POST /api/v1/auth/register`, `/auth/verify`, `/auth/login`, `/auth/resend-verification`, `/auth/forgot-password`, `/auth/reset-password`
- `GET /api/v1/auth/me`
- `POST /api/v1/analyze` with exactly one of `{"url":"https://..."}` or `{"text":"..."}` (an optional `language` accepts `en`, `ur`, or `ps`)
- `POST /api/v1/chat` with the signed-in user's recent chat messages, interface language, and optional latest analysis context
- `GET /api/v1/analytics`
- `POST /api/v1/report/pdf` with `{"analysis_id": 123}` and a bearer token

Analysis responses include `score` (an authenticity signal derived from classifier output), `risk_level`, `sentiment`, `clickbait_index`, `domain_trust_score`, and `flagged_sentences`. The dashboard's history and aggregate metrics are stored in local SQLite and scoped to the signed-in account.

The classifier score is not a calibrated probability. Sentiment and sentence flags are experimental wording heuristics, and `domain_trust_score` is `null` until a domain reputation source is configured. These signals do not establish whether a claim is true.

## AI news assistant

The signed-in web app includes a chat assistant for questions about the latest article analysis and general misinformation/media-literacy guidance. It calls OpenAI's Chat Completions API from FastAPI; the browser never receives the provider API key. Copy `misinformation-buster-backend/.env.example` to `misinformation-buster-backend/.env` and set `OPENAI_API_KEY` there. The backend loads that file when it starts; `OPENAI_CHAT_MODEL` is optional and defaults to `gpt-4o-mini`. The `.env` file is ignored by Git.

The assistant returns a configuration error if `OPENAI_API_KEY` is missing. Messages and the latest analysis context are sent to OpenAI to generate replies; this app does not save chat transcripts. Review OpenAI's current API privacy and data-retention terms before using the feature with sensitive information. The assistant is not a fact-checker, and its responses do not verify article claims.

For hosted deployments, set `OPENAI_API_KEY` (and optionally `OPENAI_CHAT_MODEL`) in the backend host's environment settings. Do not put the key in a `VITE_` frontend variable.

## Host the web frontend

### Vercel React frontend

1. Create a Vercel project with the frontend root directory `MISINFORMATION BUSTER FOR ENGLISH NEWS/misinformation-buster-backend/frontend`.
2. Use `npm run build` as the build command and `dist` as the output directory.
3. Add `VITE_API_BASE_URL=https://YOUR-BACKEND` to the Vercel environment variables (no trailing slash and no `/api/v1` suffix), then redeploy. The app's [apiClient.js](./misinformation-buster-backend/frontend/src/apiClient.js) appends `/api/v1` to this value.
4. The backend must be hosted separately and reachable at that HTTPS URL; configure its CORS policy to allow your Vercel origin.

### Chrome extension

1. In Chrome, open `chrome://extensions`, enable Developer mode, and choose **Load unpacked** for the root `misinformation-buster-extension` folder. Do not load the older extension files inside `misinformation-buster-backend`.
2. Open the extension popup and set **Backend API base URL** to `https://YOUR-BACKEND` and **Web app URL** to `https://YOUR-APP.vercel.app`, then save. Approve Chrome's requested access for the backend host.
3. Sign in to the same account used by the web app. The extension uses the same `/api/v1` login and analysis routes and saves scans to that account's history.

For local development, the Vite proxy forwards `/api` to `http://127.0.0.1:8000`; the frontend API base can stay unset. For a production build use the provided frontend `.env.example` as a template for `VITE_API_BASE_URL`.
