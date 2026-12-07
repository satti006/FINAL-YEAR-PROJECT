const metrics = [
  { key: "sentiment", label: "Text sentiment" },
  { key: "clickbait_index", label: "Clickbait index", suffix: "%" },
];

function AnalysisBreakdown({ result }) {
  return (
    <section className="analysis-breakdown" aria-label="Explainability details">
      <div className="score-summary">
        <div>
          <span className="section-kicker">AUTHENTICITY SIGNAL</span>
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
          <span>Domain trust</span>
          <strong>{result.domain_trust_score == null ? "Not assessed" : `${result.domain_trust_score}%`}</strong>
        </div>
      </div>
      {result.source_domain && <p className="domain-note">Source: <strong>{result.source_domain}</strong>. A reputation check is not configured, so no domain score is available.</p>}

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
    </section>
  );
}

export default AnalysisBreakdown;
