const DEFAULT_API_BASE_URL = "http://127.0.0.1:8000";
const DEFAULT_DASHBOARD_URL = "http://localhost:5173";
const API_PREFIX = "/api/v1";
const authForm = document.getElementById("auth-form");
const analyzer = document.getElementById("analyzer");
const authMessage = document.getElementById("auth-message");
const apiConfigForm = document.getElementById("api-config-form");
const apiConfigMessage = document.getElementById("api-config-message");

function showSignedIn() {
  authForm.hidden = true;
  analyzer.hidden = false;
  authMessage.textContent = "";
}

function showSignedOut(message = "") {
  authForm.hidden = false;
  analyzer.hidden = true;
  authMessage.textContent = message;
}

function storageGet(keys) {
  return new Promise((resolve) => chrome.storage.local.get(keys, resolve));
}

function storageSet(values) {
  return new Promise((resolve, reject) => {
    chrome.storage.local.set(values, () => {
      if (chrome.runtime.lastError) reject(new Error(chrome.runtime.lastError.message));
      else resolve();
    });
  });
}

function readToken() {
  return storageGet(["accessToken"]);
}

function clearToken() {
  return new Promise((resolve) => chrome.storage.local.remove(["accessToken"], resolve));
}

async function readApiBaseUrl() {
  const { apiBaseUrl } = await storageGet(["apiBaseUrl"]);
  return (apiBaseUrl || DEFAULT_API_BASE_URL).replace(/\/+$/, "");
}

async function apiRequest(path, { method = "GET", body, token } = {}) {
  const base = await readApiBaseUrl();
  const headers = {};
  if (body !== undefined) headers["Content-Type"] = "application/json";
  if (token) headers.Authorization = `Bearer ${token}`;
  const response = await fetch(`${base}${API_PREFIX}/${path.replace(/^\/+/, "")}`, {
    method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) {
    const detail = data.detail;
    throw new Error(typeof detail === "string" ? detail : detail?.message || "Request failed.");
  }
  return data;
}

async function restoreSession() {
  const { accessToken } = await readToken();
  if (!accessToken) return;
  try {
    await apiRequest("auth/me", { token: accessToken });
    showSignedIn();
  } catch {
    await clearToken();
    showSignedOut("Please sign in again.");
  }
}

apiConfigForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = document.getElementById("save-api-btn");
  button.disabled = true;
  apiConfigMessage.textContent = "";
  try {
    const parsed = new URL(document.getElementById("api-base-url").value.trim());
    const isLocalHost = ["localhost", "127.0.0.1"].includes(parsed.hostname);
    if (!["http:", "https:"].includes(parsed.protocol) || (parsed.protocol !== "https:" && !isLocalHost)) {
      throw new Error("Use HTTPS for remote API servers; HTTP is supported only for localhost.");
    }
    const dashboardUrl = new URL(document.getElementById("dashboard-url").value.trim());
    if (!["http:", "https:"].includes(dashboardUrl.protocol)) {
      throw new Error("The web app URL must use HTTP or HTTPS.");
    }
    const permissionPattern = `${parsed.origin}/*`;
    const granted = await chrome.permissions.request({ origins: [permissionPattern] });
    if (!granted) throw new Error("Chrome permission was not granted for this API host.");
    await storageSet({ apiBaseUrl: parsed.origin, dashboardUrl: dashboardUrl.origin });
    document.getElementById("api-base-url").value = parsed.origin;
    document.getElementById("dashboard-url").value = dashboardUrl.origin;
    apiConfigMessage.textContent = "API server saved.";
    await restoreSession();
  } catch (error) {
    apiConfigMessage.textContent = error.message || "Could not save API server.";
  } finally {
    button.disabled = false;
  }
});

storageGet(["apiBaseUrl", "dashboardUrl"]).then(({ apiBaseUrl, dashboardUrl }) => {
  document.getElementById("api-base-url").value = apiBaseUrl || DEFAULT_API_BASE_URL;
  document.getElementById("dashboard-url").value = dashboardUrl || DEFAULT_DASHBOARD_URL;
});

authForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = document.getElementById("login-btn");
  button.disabled = true;
  authMessage.textContent = "";
  try {
    const data = await apiRequest("auth/login", {
      method: "POST",
      body: {
        email: document.getElementById("email").value.trim(),
        password: document.getElementById("password").value,
      },
    });
    await storageSet({ accessToken: data.access_token });
    showSignedIn();
  } catch (error) {
    showSignedOut(error.message || "Unable to sign in.");
  } finally {
    button.disabled = false;
  }
});

document.getElementById("sign-out-btn").addEventListener("click", async () => {
  await clearToken();
  showSignedOut();
});

document.getElementById("open-dashboard-btn").addEventListener("click", async () => {
  const { dashboardUrl } = await storageGet(["dashboardUrl"]);
  await chrome.tabs.create({ url: dashboardUrl || DEFAULT_DASHBOARD_URL });
});

document.getElementById("analyze-btn").addEventListener("click", async () => {
  const btn = document.getElementById("analyze-btn");
  const loading = document.getElementById("loading");
  const resultBox = document.getElementById("result-box");
  const verdictEl = document.getElementById("verdict");
  const confidenceEl = document.getElementById("confidence");
  const { accessToken } = await readToken();

  btn.disabled = true;
  loading.style.display = "block";
  resultBox.style.display = "none";

  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab || !tab.url) throw new Error("Could not detect active page URL.");
    const data = await apiRequest("analyze", {
      method: "POST",
      token: accessToken,
      body: { url: tab.url, language: document.getElementById("language").value },
    });

    loading.style.display = "none";
    resultBox.className = `status-box ${data.verdict}`;
    resultBox.style.display = "block";
    verdictEl.textContent = `Verdict: ${data.verdict} (${(data.input_mode || "url").toUpperCase()})`;
    confidenceEl.textContent = `Authenticity: ${data.score}% · Risk: ${data.risk_level} · RAG: ${data.rag_verdict || "N/A"}`;
  } catch (error) {
    loading.style.display = "none";
    resultBox.className = "status-box ERROR";
    resultBox.style.display = "block";
    verdictEl.textContent = "Unable to analyze";
    confidenceEl.textContent = error.message;
    if (error.message.toLowerCase().includes("session") || error.message.toLowerCase().includes("sign in")) {
      await clearToken();
      showSignedOut(error.message);
    }
  } finally {
    btn.disabled = false;
  }
});

restoreSession();
