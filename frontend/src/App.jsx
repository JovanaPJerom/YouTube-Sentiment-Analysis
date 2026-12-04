import { useEffect, useMemo, useState } from "react";
import "./App.css";

const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";
const LABELS = ["positive", "neutral", "negative"];
const PAGE_SIZE = 50;

async function api(path, options) {
  const res = await fetch(`${API_URL}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = Array.isArray(data.detail)
      ? data.detail.map((d) => d.msg).join("; ")
      : data.detail;
    throw new Error(detail || `Request failed (${res.status})`);
  }
  return data;
}

function Badge({ label }) {
  return <span className={`badge ${label}`}>{label}</span>;
}

function CommentItem({ c }) {
  return (
    <li className="comment">
      <div className="comment-head">
        <Badge label={c.label} />
        <span className="muted">{Math.round(c.score * 100)}% confident</span>
        {c.like_count > 0 && <span className="muted">· {c.like_count} likes</span>}
      </div>
      <p>{c.text}</p>
    </li>
  );
}

export default function App() {
  const [health, setHealth] = useState(null);

  const [url, setUrl] = useState("");
  const [maxComments, setMaxComments] = useState(200);
  const [order, setOrder] = useState("relevance");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  const [filter, setFilter] = useState("all");
  const [query, setQuery] = useState("");
  const [visible, setVisible] = useState(PAGE_SIZE);

  const [text, setText] = useState("");
  const [single, setSingle] = useState(null);
  const [singleError, setSingleError] = useState("");
  const [singleLoading, setSingleLoading] = useState(false);

  useEffect(() => {
    api("/health")
      .then(setHealth)
      .catch(() => setHealth({ status: "unreachable" }));
  }, []);

  async function analyze(e) {
    e.preventDefault();
    setError("");
    setResult(null);
    setLoading(true);
    try {
      const data = await api("/analyze", {
        method: "POST",
        body: JSON.stringify({ url, max_comments: Number(maxComments), order }),
      });
      setResult(data);
      setFilter("all");
      setQuery("");
      setVisible(PAGE_SIZE);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function predictSingle(e) {
    e.preventDefault();
    setSingle(null);
    setSingleError("");
    setSingleLoading(true);
    try {
      setSingle(await api("/predict", { method: "POST", body: JSON.stringify({ text }) }));
    } catch (err) {
      setSingleError(err.message);
    } finally {
      setSingleLoading(false);
    }
  }

  const filtered = useMemo(() => {
    if (!result) return [];
    const q = query.trim().toLowerCase();
    return result.comments.filter(
      (c) =>
        (filter === "all" || c.label === filter) &&
        (!q || c.text.toLowerCase().includes(q))
    );
  }, [result, filter, query]);

  const backendDown = health && health.status === "unreachable";
  const modelMissing = health && health.status === "ok" && !health.model_loaded;
  const keyMissing = health && health.status === "ok" && !health.youtube_key_configured;

  return (
    <div className="container">
      <header>
        <h1>YouTube Comment Sentiment</h1>
        <p className="muted">
          Paste a video link. A fine-tuned DistilBERT model classifies each comment as
          positive, neutral or negative.
        </p>
      </header>

      {backendDown && (
        <div className="alert error">
          Cannot reach the backend at <code>{API_URL}</code>. Start it with{" "}
          <code>uvicorn main:app --reload</code> inside the backend folder.
        </div>
      )}
      {modelMissing && (
        <div className="alert error">Model problem: {health.model_error}</div>
      )}
      {keyMissing && (
        <div className="alert warn">
          YOUTUBE_API_KEY is not set in <code>backend/.env</code>. Video analysis will not
          work until you add it.
        </div>
      )}

      <section className="card">
        <h2>Analyze a video</h2>
        <form onSubmit={analyze} className="form">
          <input
            type="text"
            placeholder="https://www.youtube.com/watch?v=..."
            value={url}
            onChange={(e) => setUrl(e.target.value)}
            required
          />
          <div className="row">
            <label>
              Comments
              <input
                type="number"
                min="10"
                max="1000"
                step="10"
                value={maxComments}
                onChange={(e) => setMaxComments(e.target.value)}
              />
            </label>
            <label>
              Order
              <select value={order} onChange={(e) => setOrder(e.target.value)}>
                <option value="relevance">Top comments</option>
                <option value="time">Newest</option>
              </select>
            </label>
            <button type="submit" disabled={loading || !url.trim()}>
              {loading ? "Analyzing..." : "Analyze"}
            </button>
          </div>
        </form>
        {error && <div className="alert error">{error}</div>}
      </section>

      {result && (
        <>
          <section className="card">
            <h2>Results</h2>
            <p className="muted">
              {result.total} comments analyzed · net sentiment{" "}
              <strong>
                {result.net_sentiment > 0 ? "+" : ""}
                {result.net_sentiment}
              </strong>{" "}
              (positive % minus negative %)
            </p>

            <div className="stack-bar" aria-label="Sentiment distribution">
              {LABELS.map(
                (l) =>
                  result.percentages[l] > 0 && (
                    <div
                      key={l}
                      className={`seg ${l}`}
                      style={{ width: `${result.percentages[l]}%` }}
                      title={`${l}: ${result.percentages[l]}%`}
                    />
                  )
              )}
            </div>

            <div className="stats">
              {LABELS.map((l) => (
                <div key={l} className="stat">
                  <Badge label={l} />
                  <div className="stat-num">{result.counts[l] ?? 0}</div>
                  <div className="muted">{result.percentages[l] ?? 0}%</div>
                </div>
              ))}
            </div>
          </section>

          <div className="grid">
            <section className="card">
              <h3>Most positive</h3>
              <ul className="comments">
                {result.top_positive.length === 0 && <li className="muted">None</li>}
                {result.top_positive.map((c, i) => (
                  <CommentItem key={i} c={c} />
                ))}
              </ul>
            </section>
            <section className="card">
              <h3>Most negative</h3>
              <ul className="comments">
                {result.top_negative.length === 0 && <li className="muted">None</li>}
                {result.top_negative.map((c, i) => (
                  <CommentItem key={i} c={c} />
                ))}
              </ul>
            </section>
          </div>

          <section className="card">
            <h3>All comments</h3>
            <div className="toolbar">
              <div className="tabs">
                {["all", ...LABELS].map((l) => (
                  <button
                    key={l}
                    className={filter === l ? "tab active" : "tab"}
                    onClick={() => {
                      setFilter(l);
                      setVisible(PAGE_SIZE);
                    }}
                  >
                    {l}
                  </button>
                ))}
              </div>
              <input
                type="search"
                placeholder="Search comments..."
                value={query}
                onChange={(e) => {
                  setQuery(e.target.value);
                  setVisible(PAGE_SIZE);
                }}
              />
            </div>
            <p className="muted">{filtered.length} shown</p>
            <ul className="comments">
              {filtered.slice(0, visible).map((c, i) => (
                <CommentItem key={i} c={c} />
              ))}
            </ul>
            {visible < filtered.length && (
              <button className="secondary" onClick={() => setVisible(visible + PAGE_SIZE)}>
                Show more
              </button>
            )}
          </section>
        </>
      )}

      <section className="card">
        <h2>Try a single comment</h2>
        <form onSubmit={predictSingle} className="form">
          <textarea
            rows="3"
            placeholder="Type or paste a comment..."
            value={text}
            onChange={(e) => setText(e.target.value)}
            required
          />
          <button type="submit" disabled={singleLoading || !text.trim()}>
            {singleLoading ? "Checking..." : "Predict"}
          </button>
        </form>
        {single && (
          <p className="single-result">
            <Badge label={single.label} />{" "}
            <span className="muted">{Math.round(single.score * 100)}% confident</span>
          </p>
        )}
        {singleError && <div className="alert error">{singleError}</div>}
      </section>

      <footer className="muted">
        Model predictions can be wrong, especially on sarcasm and context-dependent comments.
      </footer>
    </div>
  );
}
