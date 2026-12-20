const apiBaseUrl = String(import.meta.env.VITE_API_BASE_URL || "").replace(/\/+$/, "");
const apiPrefix = "/api/v1";

function apiUrl(path) {
  const normalizedPath = path.replace(/^\/+/, "");
  return `${apiBaseUrl}${apiPrefix}/${normalizedPath}`;
}

export async function apiRequest(path, { method = "GET", body, token, responseType = "json" } = {}) {
  const headers = new Headers();
  const isFormData = typeof FormData !== "undefined" && body instanceof FormData;
  if (body !== undefined && !isFormData) {
    headers.set("Content-Type", "application/json");
  }
  if (token) headers.set("Authorization", `Bearer ${token}`);

  const response = await fetch(apiUrl(path), {
    method,
    headers,
    body: body === undefined ? undefined : isFormData ? body : JSON.stringify(body),
  });
  if (responseType === "blob") {
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      const detail = data.detail;
      throw new Error(typeof detail === "string" ? detail : detail?.message || "Request failed.");
    }
    return response.blob();
  }

  const data = await response.json();
  if (!response.ok) {
    const detail = data.detail;
    const error = new Error(typeof detail === "string" ? detail : detail?.message || "Request failed.");
    error.code = typeof detail === "object" ? detail?.code : undefined;
    error.verificationCodeSent = typeof detail === "object" ? Boolean(detail?.verification_code_sent) : false;
    throw error;
  }
  return data;
}

export function downloadBlob(blob, filename) {
  const objectUrl = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = objectUrl;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(objectUrl);
}
