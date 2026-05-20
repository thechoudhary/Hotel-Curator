from __future__ import annotations

from tempfile import TemporaryDirectory
from typing import Any, List, Optional, Union

import pandas as pd
from fastapi import Body, FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from hotel_quality.config import OutputConfig, PipelineConfig
from hotel_quality.pipeline import run_pipeline


app = FastAPI(title="Hotel Quality Attribute Pipeline")


def _records(path: str) -> List[dict[str, Any]]:
    frame = pd.read_csv(path)
    frame = frame.astype(object).where(pd.notna(frame), None)
    return frame.to_dict(orient="records")


class ReviewInput(BaseModel):
    review: str = Field(..., min_length=1)
    rating: float = Field(3, ge=0, le=5)
    hotel_id: Optional[str] = None
    hotel_category: Optional[str] = None
    hotel_geography: Optional[str] = None


class AnalyzeRequest(BaseModel):
    reviews: List[ReviewInput]
    synthetic_group_size: int = 10


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Hotel Quality Analyzer</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f5f7fa;
      --panel: #ffffff;
      --line: #d9e1ea;
      --text: #1f2933;
      --muted: #607080;
      --accent: #0f766e;
      --danger: #a33a32;
      --warn: #a46300;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: Arial, sans-serif; background: var(--bg); color: var(--text); }
    header { padding: 18px 24px; background: var(--panel); border-bottom: 1px solid var(--line); }
    h1 { margin: 0; font-size: 22px; }
    main { display: grid; grid-template-columns: minmax(340px, 0.85fr) 1.15fr; gap: 18px; padding: 18px; }
    section { min-width: 0; }
    .panel { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 14px; }
    .toolbar { display: flex; gap: 10px; align-items: center; margin: 10px 0; flex-wrap: wrap; }
    textarea {
      width: 100%; min-height: 470px; resize: vertical; border: 1px solid var(--line); border-radius: 6px;
      padding: 12px; font-family: Consolas, monospace; font-size: 13px; line-height: 1.45; color: var(--text);
    }
    button {
      border: 1px solid #0b5f59; background: var(--accent); color: white; border-radius: 6px;
      padding: 9px 13px; font-weight: 700; cursor: pointer;
    }
    button.secondary { background: #ffffff; color: var(--text); border-color: var(--line); }
    button:disabled { opacity: 0.65; cursor: wait; }
    .status { color: var(--muted); font-size: 13px; }
    .error { color: var(--danger); white-space: pre-wrap; }
    .grid { display: grid; gap: 12px; }
    .hotel-card { border: 1px solid var(--line); border-radius: 8px; background: #ffffff; padding: 14px; }
    .card-top { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
    h2, h3 { margin: 0; }
    h2 { font-size: 17px; }
    h3 { font-size: 15px; margin-bottom: 8px; }
    .tier { padding: 4px 8px; border-radius: 999px; background: #e7f3ef; color: #0f5f52; font-size: 12px; font-weight: 700; }
    .tier.Fail { background: #fdeceb; color: var(--danger); }
    .tier.Premium { background: #fff4df; color: var(--warn); }
    .meta { display: flex; gap: 16px; color: var(--muted); font-size: 13px; margin: 9px 0; flex-wrap: wrap; }
    summary { cursor: pointer; font-weight: 700; }
    li { margin: 9px 0; }
    li p { margin: 4px 0 0; line-height: 1.4; }
    .pill { color: var(--muted); font-size: 12px; margin-left: 6px; }
    table { width: 100%; border-collapse: collapse; background: #ffffff; border: 1px solid var(--line); }
    th, td { padding: 8px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; font-size: 13px; }
    th { background: #edf2f7; }
    .subgrid { display: grid; grid-template-columns: 1fr; gap: 14px; }
    @media (max-width: 900px) { main { grid-template-columns: 1fr; } textarea { min-height: 320px; } }
  </style>
</head>
<body>
  <header><h1>Hotel Quality Analyzer</h1></header>
  <main>
    <section class="panel">
      <h2>Input JSON</h2>
      <div class="toolbar">
        <button id="analyzeBtn">Analyze</button>
        <button class="secondary" id="sampleBtn">Load sample</button>
        <span class="status" id="status">Paste JSON and click Analyze.</span>
      </div>
      <textarea id="jsonInput" spellcheck="false"></textarea>
      <p class="status">Accepted shape: an array of reviews, or an object with a <code>reviews</code> array.</p>
      <pre class="error" id="error"></pre>
    </section>
    <section class="subgrid">
      <div class="panel">
        <h2>Tiers + Evidence</h2>
        <div id="tiers" class="grid"></div>
      </div>
      <div class="panel">
        <h2>Active Learning</h2>
        <div id="activeLearning"></div>
      </div>
      <div class="panel">
        <h2>Bias / Fairness</h2>
        <div id="fairness"></div>
      </div>
    </section>
  </main>
  <script>
    const sample = {
      synthetic_group_size: 3,
      reviews: [
        { hotel_id: "H100", hotel_category: "business", hotel_geography: "Mumbai", review: "The room was spotless and staff were helpful. Wifi was fast.", rating: 5 },
        { hotel_id: "H100", hotel_category: "business", hotel_geography: "Mumbai", review: "Quiet floor and clean bathroom.", rating: 5 },
        { hotel_id: "H200", hotel_category: "budget", hotel_geography: "Delhi", review: "Dirty sheets, noisy hallway, and slow wifi.", rating: 1 },
        { hotel_id: "H200", hotel_category: "budget", hotel_geography: "Delhi", review: "The room was tiny and the front desk ignored us.", rating: 2 }
      ]
    };

    const input = document.getElementById("jsonInput");
    const statusEl = document.getElementById("status");
    const errorEl = document.getElementById("error");
    const analyzeBtn = document.getElementById("analyzeBtn");
    document.getElementById("sampleBtn").addEventListener("click", () => {
      input.value = JSON.stringify(sample, null, 2);
    });
    input.value = JSON.stringify(sample, null, 2);

    function normalizePayload(value) {
      if (Array.isArray(value)) return { reviews: value };
      if (value && Array.isArray(value.reviews)) return value;
      throw new Error("JSON must be an array of reviews or an object with a reviews array.");
    }

    function parseJson(value) {
      try { return normalizePayload(JSON.parse(value)); }
      catch (err) { throw new Error("Invalid JSON: " + err.message); }
    }

    function parseMaybeJson(value, fallback) {
      if (!value) return fallback;
      try { return JSON.parse(value); }
      catch (_) { return fallback; }
    }

    function renderTiers(rows) {
      const target = document.getElementById("tiers");
      if (!rows.length) {
        target.innerHTML = "<p class='status'>No tiers returned.</p>";
        return;
      }
      target.innerHTML = rows.map(row => {
        const evidence = parseMaybeJson(row.top_evidence_json, []);
        const score = row.overall_score === null || row.overall_score === undefined || row.overall_score === "" ? "n/a" : Number(row.overall_score).toFixed(3);
        return `<article class="hotel-card">
          <div class="card-top">
            <h3>${escapeHtml(row.hotel_id)}</h3>
            <span class="tier ${escapeHtml(row.tier)}">${escapeHtml(row.tier)}</span>
          </div>
          <div class="meta">
            <span>Overall: <strong>${score}</strong></span>
            <span>Evidence: <strong>${escapeHtml(row.total_evidence_count)}</strong></span>
          </div>
          <details>
            <summary>Evidence sentences</summary>
            <ol>${evidence.map(item => `<li><strong>${escapeHtml(item.attribute)}</strong><span class="pill">${escapeHtml(item.sentiment)} ${Number(item.confidence_score || 0).toFixed(2)}</span><p>${escapeHtml(item.sentence)}</p></li>`).join("") || "<li>No evidence available.</li>"}</ol>
          </details>
        </article>`;
      }).join("");
    }

    function renderActive(rows) {
      const target = document.getElementById("activeLearning");
      if (!rows.length) {
        target.innerHTML = "<p class='status'>No active learning candidates returned.</p>";
        return;
      }
      target.innerHTML = `<table><thead><tr><th>Rank</th><th>Attribute</th><th>Prediction</th><th>Why label next</th></tr></thead><tbody>${rows.slice(0, 10).map(row => `
        <tr><td>${escapeHtml(row.priority_rank)}</td><td>${escapeHtml(row.attribute)}</td><td>${escapeHtml(row.predicted_sentiment)} (${Number(row.confidence_score || 0).toFixed(2)})</td><td>${escapeHtml(row.why_label_next)}<br><span class="status">${escapeHtml(row.sentence)}</span></td></tr>
      `).join("")}</tbody></table>`;
    }

    function renderFairness(rows) {
      const target = document.getElementById("fairness");
      if (!rows.length) {
        target.innerHTML = "<p class='status'>No fairness rows returned.</p>";
        return;
      }
      target.innerHTML = `<table><thead><tr><th>Dimension</th><th>Group</th><th>Hotels</th><th>Avg score</th><th>Fail rate</th><th>Note</th></tr></thead><tbody>${rows.map(row => `
        <tr><td>${escapeHtml(row.dimension)}</td><td>${escapeHtml(row.group)}</td><td>${escapeHtml(row.hotel_count)}</td><td>${escapeHtml(row.avg_overall_score)}</td><td>${escapeHtml(row.fail_rate)}</td><td>${escapeHtml(row.audit_note)}</td></tr>
      `).join("")}</tbody></table>`;
    }

    function escapeHtml(value) {
      return String(value ?? "").replace(/[&<>"']/g, ch => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
    }

    async function analyze() {
      errorEl.textContent = "";
      analyzeBtn.disabled = true;
      statusEl.textContent = "Analyzing with backend pipeline...";
      try {
        const payload = parseJson(input.value);
        const response = await fetch("/analyze", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        });
        const data = await response.json();
        if (!response.ok) throw new Error(JSON.stringify(data, null, 2));
        renderTiers(data.hotel_tiers || []);
        renderActive(data.active_learning_queue || []);
        renderFairness(data.fairness_report || []);
        statusEl.textContent = `Done. ${data.hotel_tiers?.length || 0} hotels analyzed.`;
      } catch (err) {
        errorEl.textContent = err.message;
        statusEl.textContent = "Fix the JSON or backend error and try again.";
      } finally {
        analyzeBtn.disabled = false;
      }
    }

    analyzeBtn.addEventListener("click", analyze);
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return INDEX_HTML


@app.post("/analyze")
def analyze(payload: Union[AnalyzeRequest, List[ReviewInput]] = Body(...)):
    if isinstance(payload, list):
        payload = AnalyzeRequest(reviews=payload)

    with TemporaryDirectory() as temp_dir:
        input_path = f"{temp_dir}/reviews.csv"
        rows: List[dict[str, Any]] = []
        for item in payload.reviews:
            rows.append(
                {
                    "Review": item.review,
                    "Rating": item.rating,
                    "hotel_id": item.hotel_id,
                    "hotel_category": item.hotel_category,
                    "hotel_geography": item.hotel_geography,
                }
            )
        frame = pd.DataFrame(rows)
        has_hotel_id = frame["hotel_id"].notna().any()
        has_category = frame["hotel_category"].notna().any()
        has_geography = frame["hotel_geography"].notna().any()
        frame.to_csv(input_path, index=False)
        config = PipelineConfig(
            hotel_id_col="hotel_id" if has_hotel_id else None,
            category_col="hotel_category" if has_category else None,
            geography_col="hotel_geography" if has_geography else None,
            synthetic_group_size=payload.synthetic_group_size,
            output=OutputConfig(output_dir=f"{temp_dir}/artifacts"),
        )
        paths = run_pipeline(input_path=input_path, config=config)
        return {
            "sentence_signals": _records(paths["sentence_signals"]),
            "hotel_tiers": _records(paths["hotel_tiers"]),
            "active_learning_queue": _records(paths["active_learning_queue"]),
            "fairness_report": _records(paths["fairness_report"]),
        }
