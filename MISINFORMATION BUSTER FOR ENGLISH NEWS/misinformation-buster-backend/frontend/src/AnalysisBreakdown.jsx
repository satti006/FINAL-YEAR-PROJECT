const metrics = [
  { key: "sentiment", label: "Text sentiment" },
  { key: "clickbait_index", label: "Clickbait index", suffix: "%" },
];

const factCheckLabels = {
  en: {
    title: "Independent fact-check lookup",
    configured: "The external fact-check service is not configured.",
    queried: "There was not enough text to search fact-check records.",
    found: "Matching records found; check whether each one refers to the same claim.",
    none: "No matching record found. This does not mean the news is true.",
    failed: "The fact-check lookup failed; the model signal is separate.",
    source: "Review source",
    ragTitle: "Live Agentic RAG Evidence",
    xaiTitle: "Explainable AI (XAI) Insights",
    forensicsTitle: "Image Visual Forensics & OCR",
    videoTitle: "Video Audio & Keyframe Analysis",
  },
  ur: {
    title: "آزادانہ فیکٹ چیک تلاش",
    configured: "بیرونی فیکٹ چیک سروس ترتیب نہیں دی گئی۔",
    queried: "فیکٹ چیک ریکارڈ تلاش کرنے کے لیے متن کافی نہیں تھا۔",
    found: "مماثل ریکارڈ ملے؛ دیکھیں کہ آیا ہر ریکارڈ اسی دعوے سے متعلق ہے۔",
    none: "مماثل ریکارڈ نہیں ملا۔ اس کا مطلب خبر کا درست ہونا نہیں۔",
    failed: "فیکٹ چیک تلاش ناکام ہوئی؛ ماڈل کا اشارہ اس سے الگ ہے۔",
    source: "ماخذ دیکھیں",
    ragTitle: "لائیو ایجنٹک RAG شواہد",
    xaiTitle: "قابلِ وضاحت مصنوعی ذہانت (XAI)",
    forensicsTitle: "تصویری فورنزکس (ELA) اور OCR",
    videoTitle: "ویڈیو آڈیو اور کی فریم تجزیہ",
  },
  ps: {
    title: "د خپلواک حقیقت‌څېړنې لټون",
    configured: "بهرنی د حقیقت‌څېړنې خدمت نه دی تنظیم شوی.",
    queried: "د حقیقت‌څېړنې د ریکارډونو لپاره متن بسنه نه کوله.",
    found: "ورته ریکارډونه وموندل شول؛ وګورئ چې ایا هر یو همدا ادعا څېړي.",
    none: "ورته ریکارډ ونه موندل شو. دا د خبر د رښتیاوالي معنا نه لري.",
    failed: "د حقیقت‌څېړنې لټون ناکام شو؛ د ماډل نښه جلا ده.",
    source: "سرچینه وګورئ",
    ragTitle: "ژوندي ایجنټیک RAG شواهد",
    xaiTitle: "تشریح کېدونکی AI (XAI)",
    forensicsTitle: "د انځور فورنزکس (ELA) او OCR",
    videoTitle: "د ویډیو آډیو او کی‌فریم شننه",
  },
  roman: {
    title: "External fact-check lookup",
    configured: "External fact-check API configure nahi hai; live RAG use kiya gaya.",
    queried: "Fact-check search ke liye kafi text nahi tha.",
    found: "Milte julte fact-check records mile hain.",
    none: "Koi matching fact-check record nahi mila.",
    failed: "Fact-check lookup fail ho gaya.",
    source: "Source dekhein",
    ragTitle: "Live Agentic RAG Saboot",
    xaiTitle: "Explainable AI (XAI) Wazahat",
    forensicsTitle: "Image Forensics (ELA) & OCR",
    videoTitle: "Video Audio & Keyframe Analysis",
  },
};

function safeHttpUrl(value) {
  if (!value) return null;
  try {
    const url = new URL(value);
    return url.protocol === "https:" || url.protocol === "http:" ? url.href : null;
  } catch {
    return null;
  }
}

function AnalysisBreakdown({ result, language = "en" }) {
  const factCheckText = factCheckLabels[language] || factCheckLabels.en;
  const factCheckStatus = {
    not_configured: factCheckText.configured,
    not_queried: factCheckText.queried,
    matches_found: factCheckText.found,
    no_matches: factCheckText.none,
    lookup_failed: factCheckText.failed,
  }[result.fact_check_status] || factCheckText.failed;

  const forensics = result.image_forensics;
  const video = result.video_analysis;
  const ragEvidence = result.rag_evidence || [];
  const highlightedTokens = result.highlighted_tokens || [];

  return (
    <section className="analysis-breakdown" aria-label="Explainability details">
      <div className="score-summary">
        <div>
          <span className="section-kicker">AUTHENTICITY SIGNAL · {(result.input_mode || "text").toUpperCase()}</span>
          <strong className="score-value">{Number(result.score).toFixed(1)}<small>%</small></strong>
        </div>
        <span className={`risk-pill risk-${result.risk_level}`}>{result.risk_level} risk</span>
      </div>
      <div className="confidence-track score-track" aria-label={`Authenticity signal ${result.score} percent`}>
        <span style={{ width: `${Math.min(100, Math.max(0, Number(result.score)))}%` }} />
      </div>

      <div className="analysis-metrics">
        {metrics.map(({ key, label, suffix = "" }) => (
          <div className="analysis-metric" key={key}>
            <span>{label}</span>
            <strong>{result[key] === "not_assessed" ? "Not assessed" : `${result[key]}${suffix}`}</strong>
          </div>
        ))}
        <div className="analysis-metric">
          <span>RAG verdict</span>
          <strong>{result.rag_verdict || "UNVERIFIED"}</strong>
        </div>
      </div>
      {result.source_domain && (
        <p className="domain-note">
          Source: <strong>{result.source_domain}</strong>
          {result.scraper_meta?.extractor_used ? ` (extracted via ${result.scraper_meta.extractor_used})` : ""}.
        </p>
      )}

      {(result.xai_summary || highlightedTokens.length > 0) && (
        <section className="multimodal-panel">
          <h3>{factCheckText.xaiTitle}</h3>
          {result.xai_summary && <p className="xai-summary-text">{result.xai_summary}</p>}
          {highlightedTokens.length > 0 && (
            <div className="xai-token-list" aria-label="Influential keywords">
              {highlightedTokens.map((item, idx) => (
                <span
                  key={`${item.token}-${idx}`}
                  className={`xai-token ${item.impact === "fake_indicator" ? "token-fake" : "token-real"}`}
                  title={`${item.reason} (weight: ${item.weight})`}
                >
                  {item.token}
                  <small>{item.weight}</small>
                </span>
              ))}
            </div>
          )}
        </section>
      )}

      {forensics && (
        <section className="multimodal-panel">
          <div className="panel-title-row">
            <h3>{factCheckText.forensicsTitle}</h3>
            <span className={`risk-pill risk-${forensics.tampering_risk}`}>
              ELA {forensics.tampering_risk} tampering ({forensics.tampering_score}%)
            </span>
          </div>
          <div className="forensics-meta">
            <span>{forensics.width}×{forensics.height} {forensics.image_format}</span>
            {forensics.ocr_engine && <span>OCR: {forensics.ocr_engine}</span>}
            {forensics.channel_branding && <span>Channel: {forensics.channel_branding}</span>}
          </div>
          <ul className="forensics-findings">
            {forensics.forensic_findings.map((finding, idx) => <li key={idx}>{finding}</li>)}
          </ul>
          {forensics.ela_heatmap_data_url && (
            <div className="ela-preview-box">
              <span className="input-label">ERROR LEVEL ANALYSIS (ELA) HEATMAP</span>
              <img src={forensics.ela_heatmap_data_url} alt="Error Level Analysis tampering heatmap" className="ela-heatmap-img" />
            </div>
          )}
          {result.extracted_text && (
            <div className="extracted-box">
              <span className="input-label">EXTRACTED SCREENSHOT / TICKER TEXT</span>
              <p>{result.extracted_text}</p>
            </div>
          )}
        </section>
      )}

      {video && (
        <section className="multimodal-panel">
          <div className="panel-title-row">
            <h3>{factCheckText.videoTitle}</h3>
            <span className="modality-pill">{video.asr_engine}</span>
          </div>
          <div className="forensics-meta">
            {video.duration_sec != null && <span>Duration: {video.duration_sec}s</span>}
            {video.channel_branding && <span>Branding: {video.channel_branding}</span>}
          </div>
          {video.audio_visual_notes?.length > 0 && (
            <ul className="forensics-findings">
              {video.audio_visual_notes.map((note, idx) => <li key={idx}>{note}</li>)}
            </ul>
          )}
          {video.transcript && (
            <div className="extracted-box">
              <span className="input-label">SPOKEN AUDIO TRANSCRIPT (WHISPER ASR)</span>
              <p>{video.transcript}</p>
            </div>
          )}
          {video.on_screen_text && (
            <div className="extracted-box">
              <span className="input-label">ON-SCREEN CHYRON / TICKER OCR</span>
              <p>{video.on_screen_text}</p>
            </div>
          )}
          {video.keyframes?.length > 0 && (
            <div className="keyframe-grid">
              {video.keyframes.map((kf, idx) => (
                <figure className="keyframe-card" key={idx}>
                  <img src={kf.thumbnail_data_url} alt={`Keyframe at ${kf.timestamp_sec}s`} />
                  <figcaption>
                    <strong>{kf.timestamp_sec}s</strong>
                    {kf.ocr_text && <span>{kf.ocr_text.slice(0, 80)}</span>}
                  </figcaption>
                </figure>
              ))}
            </div>
          )}
        </section>
      )}

      <section className="fact-check-section" aria-label={factCheckText.ragTitle}>
        <div className="panel-title-row">
          <h3>{factCheckText.ragTitle}</h3>
          <span className={`rag-pill rag-${(result.rag_verdict || "UNVERIFIED").toLowerCase()}`}>
            {result.rag_verdict || "UNVERIFIED"} · {Number(result.rag_corroboration_score || 0).toFixed(0)}%
          </span>
        </div>
        {result.rag_explanation && <p className="fact-check-message">{result.rag_explanation}</p>}
        {ragEvidence.length > 0 && (
          <ul className="fact-check-list">
            {ragEvidence.map((item, idx) => {
              const sourceUrl = safeHttpUrl(item.url);
              return (
                <li key={`${item.source}-${idx}`}>
                  <div className="evidence-head">
                    <strong>{item.title}</strong>
                    {item.is_trusted_outlet && <span className="trusted-badge">Trusted outlet</span>}
                  </div>
                  <span>{item.source} · FAISS match {(Number(item.similarity_score) * 100).toFixed(0)}%</span>
                  {item.snippet && <p>{item.snippet}</p>}
                  {sourceUrl && <a href={sourceUrl} target="_blank" rel="noreferrer">{factCheckText.source} →</a>}
                </li>
              );
            })}
          </ul>
        )}
      </section>

      <div className="flagged-section">
        <h3>Passages to review <span>{result.flagged_sentences.length}</span></h3>
        {result.flagged_sentences.length ? (
          <ul className="flagged-list">
            {result.flagged_sentences.map((item, index) => (
              <li className={`flagged-passage flagged-${item.severity}`} key={`${index}-${item.sentence}`}>
                <p title={item.reasons.join(", ")}>{item.sentence}</p>
                <span>{item.reasons.join(" · ")}</span>
              </li>
            ))}
          </ul>
        ) : (
          <p className="no-flags">No wording patterns were flagged by the current heuristic check.</p>
        )}
      </div>
      <p className="explainability-note">{result.explainability_notice}</p>
      <section className="fact-check-section" aria-label={factCheckText.title}>
        <h3>{factCheckText.title}</h3>
        <p>{factCheckStatus}</p>
        <p className="fact-check-message">{result.fact_check_message}</p>
        {result.fact_checks.length > 0 && (
          <ul className="fact-check-list">
            {result.fact_checks.map((item, index) => {
              const sourceUrl = safeHttpUrl(item.url);
              return (
                <li key={`${item.publisher}-${index}`}>
                  <strong>{item.rating}</strong>
                  <span>{item.publisher || "Fact-check publisher"}{item.review_date ? ` · ${item.review_date}` : ""}</span>
                  <p>{item.claim_text}</p>
                  {sourceUrl && <a href={sourceUrl} target="_blank" rel="noreferrer">{factCheckText.source}</a>}
                </li>
              );
            })}
          </ul>
        )}
      </section>
    </section>
  );
}

export default AnalysisBreakdown;
