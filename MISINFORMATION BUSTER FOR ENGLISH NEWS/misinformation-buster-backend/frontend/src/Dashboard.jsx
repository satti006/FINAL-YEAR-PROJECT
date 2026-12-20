import { useEffect, useState } from "react";
import { apiRequest } from "./apiClient.js";

function downloadHistory(history) {
  const columns = ["title", "source_domain", "verdict", "score", "risk_level", "created_at"];
  const escapeCsv = (value) => `"${String(value ?? "").replaceAll('"', '""')}"`;
  const csv = [
    columns.join(","),
    ...history.map((item) => columns.map((column) => escapeCsv(item[column])).join(",")),
  ].join("\r\n");
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
  link.download = "misinformation-buster-history.csv";
  link.click();
  URL.revokeObjectURL(link.href);
}

function VolumeChart({ points }) {
  const width = 600;
  const height = 190;
  const max = Math.max(1, ...points.map((point) => point.count));
  const coordinates = points.map((point, index) => ({
    x: points.length < 2 ? width / 2 : (index / (points.length - 1)) * (width - 36) + 18,
    y: height - 28 - (point.count / max) * (height - 54),
  }));
  const path = coordinates.map((point, index) => `${index ? "L" : "M"} ${point.x} ${point.y}`).join(" ");
  return (
    <div className="volume-chart">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Daily analysis volume over the past seven days">
        {[0, 1, 2, 3].map((line) => {
          const y = 20 + line * 46;
          return <line key={line} x1="18" x2={width - 18} y1={y} y2={y} className="chart-gridline" />;
        })}
        <path d={path} className="volume-line" />
        {coordinates.map((point, index) => (
          <circle key={points[index].date} cx={point.x} cy={point.y} r="4" className="volume-point">
            <title>{`${points[index].date}: ${points[index].count} analyses`}</title>
          </circle>
        ))}
      </svg>
      <div className="chart-labels">
        {points.map((point) => <span key={point.date}>{new Date(`${point.date}T00:00:00`).toLocaleDateString(undefined, { weekday: "short" })}</span>)}
      </div>
    </div>
  );
}

function CategoryChart({ categories }) {
  const max = Math.max(1, ...categories.map((item) => item.count));
  if (!categories.length) return <p className="dashboard-empty">No flagged wording patterns have been recorded yet.</p>;
  return (
    <div className="category-chart">
      {categories.map((item) => (
        <div className="category-row" key={item.category}>
          <span>{item.category}</span>
          <div className="category-bar-track"><span style={{ width: `${Math.max(5, (item.count / max) * 100)}%` }} /></div>
          <strong>{item.count}</strong>
        </div>
      ))}
    </div>
  );
}

function Dashboard({ token, onNewAnalysis, onUnauthorized }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    apiRequest("analytics", { token })
      .then((payload) => { if (active) setData(payload); })
      .catch((requestError) => {
        if (requestError.message.toLowerCase().includes("session") || requestError.message.toLowerCase().includes("sign in")) {
          onUnauthorized();
        }
        if (active) setError(requestError.message);
      });
    return () => { active = false; };
  }, [token, onUnauthorized]);

  if (error) return <main className="dashboard-main"><div className="error-message" role="alert">{error}</div></main>;
  if (!data) return <main className="dashboard-main"><p className="session-loading">Loading your dashboard…</p></main>;

  return (
    <main className="dashboard-main">
      <section className="dashboard-heading">
        <div><span className="section-kicker">YOUR ACTIVITY</span><h1>Analysis dashboard</h1><p>A private overview of your article checks.</p></div>
        <button className="dashboard-primary" type="button" onClick={onNewAnalysis}>Analyze an article</button>
      </section>

      <section className="kpi-grid" aria-label="Analysis key metrics">
        <article className="kpi-card"><span>Total news scanned</span><strong>{data.total_scanned}</strong><small>URL: {data.modality_breakdown?.url || 0} · Text: {data.modality_breakdown?.text || 0} · Image: {data.modality_breakdown?.image || 0} · Video: {data.modality_breakdown?.video || 0}</small></article>
        <article className="kpi-card"><span>Potentially unreliable</span><strong>{data.fake_flagged}</strong><small>Model signals; verify independently</small></article>
        <article className="kpi-card"><span>Average authenticity signal</span><strong>{data.average_score == null ? "—" : `${data.average_score}%`}</strong><small>Across your analyses</small></article>
      </section>

      <section className="dashboard-chart-grid">
        <article className="dashboard-panel"><div className="dashboard-panel-heading"><div><h2>Flagged wording patterns</h2><p>Counts from sentence-level heuristic flags</p></div></div><CategoryChart categories={data.categories} /></article>
        <article className="dashboard-panel"><div className="dashboard-panel-heading"><div><h2>Daily analysis volume</h2><p>Last seven days</p></div></div><VolumeChart points={data.daily_volume} /></article>
      </section>

      <section className="dashboard-panel history-panel">
        <div className="dashboard-panel-heading">
          <div><h2>Recent history</h2><p>Your latest ten checks</p></div>
          <button className="export-button" type="button" onClick={() => downloadHistory(data.recent_history)} disabled={!data.recent_history.length}>Export CSV</button>
        </div>
        {data.recent_history.length ? (
          <div className="history-table-wrap">
            <table className="history-table">
              <thead><tr><th>Article / source</th><th>Modality</th><th>Status</th><th>Score</th><th>Date</th></tr></thead>
              <tbody>{data.recent_history.map((item) => (
                <tr key={item.id}>
                  <td><strong>{item.title}</strong><span>{item.source_domain || "Direct / uploaded input"}</span></td>
                  <td><span className="modality-pill">{(item.input_mode || "url").toUpperCase()}</span></td>
                  <td><span className={`history-status status-${item.verdict.toLowerCase()}`}>{item.verdict === "REAL" ? "Likely credible" : item.verdict === "UNVERIFIED" ? "Insufficient signal" : "Review recommended"}</span></td>
                  <td>{Number(item.score).toFixed(1)}%</td>
                  <td>{new Date(item.created_at).toLocaleString()}</td>
                </tr>
              ))}</tbody>
            </table>
          </div>
        ) : <p className="dashboard-empty">Your completed analyses will appear here.</p>}
      </section>
      <p className="dashboard-disclaimer">These indicators summarize model and wording signals. They do not verify the truth of claims.</p>
    </main>
  );
}

export default Dashboard;
