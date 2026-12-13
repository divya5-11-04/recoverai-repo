"""
RecoverAI — Failure Lab HTML Generator
==========================================

Builds a self-contained failure_lab.html that replays the REAL scenario
traces produced by failure_lab.py (not scripted fiction -- these are the
actual outputs of running payment_provider.py, policy_engine.py, and
llm_diagnosis.py). Data is embedded directly in the page, same reliability
rationale as the main dashboard: no backend, no network dependency during
a live demo.
"""

import json

RESULTS_DIR = "results"


def build_html(runs: list) -> str:
    runs_json = json.dumps(runs)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>RecoverAI — Failure Lab</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600&family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  :root {{
    --bg: #0A0E14; --surface: #121826; --surface-alt: #1A2233;
    --border: #26304A; --text: #EDEFF5; --text-muted: #8C94AC;
    --ok: #43D9A3; --warning: #F2B85C; --info: #7C93FF; --danger: #E8687D;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--bg); color: var(--text);
          font-family: 'Inter', -apple-system, sans-serif; -webkit-font-smoothing: antialiased; }}
  .mono {{ font-family: 'IBM Plex Mono', ui-monospace, monospace; }}
  .wrap {{ max-width: 980px; margin: 0 auto; padding: 32px 24px 80px; }}

  .topbar {{ display: flex; justify-content: space-between; align-items: baseline;
             border-bottom: 1px solid var(--border); padding-bottom: 20px; margin-bottom: 12px; }}
  .brand {{ font-size: 15px; font-weight: 700; }}
  .brand .dot {{ color: var(--danger); }}
  .tag {{ font-family: 'IBM Plex Mono', monospace; font-size: 11px; color: var(--text-muted);
          border: 1px solid var(--border); border-radius: 100px; padding: 4px 10px; }}

  h1 {{ font-family: 'Fraunces', serif; font-weight: 600; font-size: 36px; margin: 20px 0 8px; }}
  .lede {{ color: var(--text-muted); font-size: 14px; max-width: 640px; line-height: 1.6; margin-bottom: 36px; }}

  .buttons {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px,1fr)); gap: 14px; margin-bottom: 40px; }}
  .scenario-btn {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    padding: 18px 20px; text-align: left; cursor: pointer; color: var(--text);
    font-family: 'Inter', sans-serif; transition: border-color 0.15s;
  }}
  .scenario-btn:hover {{ border-color: var(--info); }}
  .scenario-btn.active {{ border-color: var(--ok); background: var(--surface-alt); }}
  .scenario-btn .num {{ font-family: 'IBM Plex Mono', monospace; font-size: 11px; color: var(--text-muted); }}
  .scenario-btn .title {{ font-size: 15px; font-weight: 600; margin: 6px 0 6px; }}
  .scenario-btn .desc {{ font-size: 12px; color: var(--text-muted); line-height: 1.5; }}

  #stage {{ display: none; }}
  #stage.open {{ display: block; }}

  .outcome-banner {{
    border-radius: 8px; padding: 14px 18px; margin-bottom: 24px;
    background: rgba(67,217,163,0.1); border: 1px solid rgba(67,217,163,0.3);
    color: var(--ok); font-family: 'IBM Plex Mono', monospace; font-size: 13px;
  }}

  .trace {{ display: flex; flex-direction: column; gap: 0; }}
  .trace-step {{
    display: grid; grid-template-columns: 26px 160px 1fr; gap: 14px;
    padding: 14px 0; border-bottom: 1px solid var(--border);
    opacity: 0; transform: translateY(6px); animation: reveal 0.35s ease forwards;
  }}
  .trace-step:last-child {{ border-bottom: none; }}
  @keyframes reveal {{ to {{ opacity: 1; transform: translateY(0); }} }}
  .trace-dot {{ width: 10px; height: 10px; border-radius: 50%; margin-top: 4px; }}
  .trace-dot.ok {{ background: var(--ok); }}
  .trace-dot.warning {{ background: var(--warning); }}
  .trace-dot.info {{ background: var(--info); }}
  .trace-label {{ font-family: 'IBM Plex Mono', monospace; font-size: 12px; color: var(--text-muted); padding-top: 1px; }}
  .trace-detail {{ font-size: 13.5px; line-height: 1.55; }}

  .replay-btn {{
    margin-top: 24px; background: transparent; border: 1px solid var(--border); color: var(--text-muted);
    padding: 8px 16px; border-radius: 6px; cursor: pointer; font-family: 'Inter', sans-serif; font-size: 12.5px;
  }}
  .replay-btn:hover {{ border-color: var(--info); color: var(--text); }}
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="brand">RECOVER<span class="dot">•</span>AI — FAILURE LAB</div>
    <div class="tag">REAL TRACES, PRE-COMPUTED FOR DEMO RELIABILITY</div>
  </div>

  <h1>Trigger a failure. Watch it fail safely.</h1>
  <p class="lede">
    Every trace below is the actual output of running RecoverAI's real payment
    provider, policy engine, and LLM diagnosis modules against a deliberately
    broken input — not a scripted fiction. Click a scenario to replay it.
  </p>

  <div class="buttons" id="buttons"></div>

  <div id="stage">
    <div class="outcome-banner" id="outcome-banner"></div>
    <div class="trace" id="trace"></div>
    <button class="replay-btn" onclick="replay()">↻ Replay this scenario</button>
  </div>
</div>

<script>
const RUNS = {runs_json};
let currentRun = null;

function renderButtons() {{
  document.getElementById('buttons').innerHTML = RUNS.map((run, i) => `
    <button class="scenario-btn" id="btn-${{i}}" onclick="showScenario(${{i}})">
      <div class="num">SCENARIO ${{String(i+1).padStart(2,'0')}}</div>
      <div class="title">${{run.title}}</div>
      <div class="desc">${{run.summary}}</div>
    </button>
  `).join('');
}}

function showScenario(i) {{
  currentRun = i;
  document.querySelectorAll('.scenario-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('btn-' + i).classList.add('active');
  document.getElementById('stage').classList.add('open');
  playTrace(RUNS[i]);
}}

function playTrace(run) {{
  document.getElementById('outcome-banner').textContent = '✓ OUTCOME: ' + run.outcome;
  const container = document.getElementById('trace');
  container.innerHTML = '';
  run.trace.forEach((s, idx) => {{
    const el = document.createElement('div');
    el.className = 'trace-step';
    el.style.animationDelay = (idx * 0.12) + 's';
    el.innerHTML = `
      <div class="trace-dot ${{s.status}}"></div>
      <div class="trace-label">${{s.step}}</div>
      <div class="trace-detail">${{s.detail}}</div>
    `;
    container.appendChild(el);
  }});
}}

function replay() {{
  if (currentRun !== null) playTrace(RUNS[currentRun]);
}}

renderButtons();
</script>
</body>
</html>
"""


def main():
    with open(f"{RESULTS_DIR}/failure_lab_runs.json", encoding="utf-8") as f:
        runs = json.load(f)
    html = build_html(runs)
    with open(f"{RESULTS_DIR}/failure_lab.html", "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Wrote {RESULTS_DIR}/failure_lab.html ({len(html):,} bytes)")


if __name__ == "__main__":
    main()
