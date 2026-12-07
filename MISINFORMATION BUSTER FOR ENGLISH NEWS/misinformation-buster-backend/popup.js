document.getElementById('analyze-btn').addEventListener('click', async () => {
  const btn = document.getElementById('analyze-btn');
  const loading = document.getElementById('loading');
  const resultBox = document.getElementById('result-box');
  const verdictEl = document.getElementById('verdict');
  const confidenceEl = document.getElementById('confidence');

  btn.disabled = true;
  loading.style.display = 'block';
  resultBox.style.display = 'none';

  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    
    if (!tab || !tab.url) {
      throw new Error("Cannot capture active URL.");
    }

    const response = await fetch('http://127.0.0.1:8000/analyze-url', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ url: tab.url })
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.detail || "Error evaluating article.");
    }

    loading.style.display = 'none';
    resultBox.className = `status-box ${data.verdict}`;
    resultBox.style.display = 'block';

    verdictEl.textContent = `Verdict: ${data.verdict}`;
    confidenceEl.textContent = `Confidence: ${data.confidence}%`;

  } catch (err) {
    loading.style.display = 'none';
    resultBox.className = 'status-box FAKE';
    resultBox.style.display = 'block';
    verdictEl.textContent = "Analysis Failed";
    confidenceEl.textContent = err.message;
  } finally {
    btn.disabled = false;
  }
});