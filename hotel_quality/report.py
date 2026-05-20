from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd


def _safe(value: object) -> str:
    if pd.isna(value):
        return ""
    return html.escape(str(value))


def _render_evidence(raw_json: str) -> str:
    try:
        evidence = json.loads(raw_json)
    except (TypeError, json.JSONDecodeError):
        evidence = []
    items = []
    for item in evidence:
        items.append(
            "<li>"
            f"<strong>{_safe(item.get('attribute'))}</strong> "
            f"<span class=\"sentiment\">{_safe(item.get('sentiment'))}</span> "
            f"<span class=\"confidence\">{float(item.get('confidence_score', 0)):.2f}</span>"
            f"<p>{_safe(item.get('sentence'))}</p>"
            "</li>"
        )
    return "\n".join(items) or "<li>No evidence available.</li>"


def write_html_report(tiers: pd.DataFrame, fairness: pd.DataFrame, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    cards = []
    for row in tiers.sort_values(["tier", "hotel_id"]).to_dict(orient="records"):
        score = "" if pd.isna(row.get("overall_score")) else f"{float(row['overall_score']):.3f}"
        cards.append(
            f"""
            <article class="hotel-card">
              <div class="card-top">
                <h2>{_safe(row.get("hotel_id"))}</h2>
                <span class="tier">{_safe(row.get("tier"))}</span>
              </div>
              <dl>
                <div><dt>Overall</dt><dd>{score}</dd></div>
                <div><dt>Evidence</dt><dd>{_safe(row.get("total_evidence_count"))}</dd></div>
              </dl>
              <details>
                <summary>Evidence sentences</summary>
                <ol>{_render_evidence(row.get("top_evidence_json", "[]"))}</ol>
              </details>
            </article>
            """
        )

    fairness_rows = []
    for row in fairness.to_dict(orient="records"):
        fairness_rows.append(
            "<tr>"
            f"<td>{_safe(row.get('dimension'))}</td>"
            f"<td>{_safe(row.get('group'))}</td>"
            f"<td>{_safe(row.get('hotel_count'))}</td>"
            f"<td>{_safe(row.get('avg_overall_score'))}</td>"
            f"<td>{_safe(row.get('fail_rate'))}</td>"
            f"<td>{_safe(row.get('insufficient_evidence_rate'))}</td>"
            f"<td>{_safe(row.get('audit_note'))}</td>"
            "</tr>"
        )

    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Hotel Quality Report</title>
  <style>
    body {{ margin: 0; font-family: Arial, sans-serif; color: #1f2933; background: #f6f7f9; }}
    header {{ padding: 24px 32px; background: #ffffff; border-bottom: 1px solid #d9dee7; }}
    h1 {{ margin: 0; font-size: 26px; }}
    main {{ padding: 24px 32px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; }}
    .hotel-card {{ background: #ffffff; border: 1px solid #d9dee7; border-radius: 8px; padding: 16px; }}
    .card-top {{ display: flex; align-items: center; justify-content: space-between; gap: 12px; }}
    h2 {{ margin: 0; font-size: 18px; }}
    .tier {{ padding: 4px 8px; border-radius: 999px; background: #e7f0ea; font-size: 13px; font-weight: 700; }}
    dl {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin: 14px 0; }}
    dt {{ color: #607080; font-size: 12px; }}
    dd {{ margin: 2px 0 0; font-weight: 700; }}
    summary {{ cursor: pointer; font-weight: 700; }}
    li {{ margin: 10px 0; }}
    li p {{ margin: 4px 0 0; line-height: 1.4; }}
    .sentiment, .confidence {{ color: #607080; font-size: 13px; margin-left: 6px; }}
    table {{ width: 100%; border-collapse: collapse; background: #ffffff; border: 1px solid #d9dee7; }}
    th, td {{ padding: 10px; border-bottom: 1px solid #d9dee7; text-align: left; vertical-align: top; }}
    th {{ background: #eef2f6; font-size: 13px; }}
    section {{ margin-bottom: 28px; }}
  </style>
</head>
<body>
  <header><h1>Hotel Quality Tiers</h1></header>
  <main>
    <section class="grid">{"".join(cards)}</section>
    <section>
      <h2>Bias / Fairness Pass</h2>
      <table>
        <thead><tr><th>Dimension</th><th>Group</th><th>Hotels</th><th>Avg score</th><th>Fail rate</th><th>Insufficient evidence</th><th>Note</th></tr></thead>
        <tbody>{"".join(fairness_rows)}</tbody>
      </table>
    </section>
  </main>
</body>
</html>
"""
    path.write_text(document, encoding="utf-8")
    return path
