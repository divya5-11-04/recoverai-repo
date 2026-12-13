"""
RecoverAI — Dashboard HTML Generator
=======================================

Builds a single self-contained dashboard.html with the dashboard_data.json
payload embedded directly in the page (no fetch(), no backend, no CDN
dependency for the data or layout). This is a deliberate reliability
choice: per the project's "ship > perfect" rule, a dashboard that renders
correctly with zero network dependency during a live demo beats one that
looks slightly nicer but can break if a CDN hiccups or a local server
isn't running.

Design: this is a fintech operations dashboard, not a marketing page --
dense, legible, numbers-first. Serif display face for the one hero number
(revenue recovered), monospace for every data value (transaction IDs,
amounts, probabilities), sans-serif for UI chrome and labels. Dark
surface so a bright green/red status column reads clearly, which matters
for a table someone will scan quickly during a demo.
"""

import json

RESULTS_DIR = "results"


def build_html(data: dict) -> str:
    data_json = json.dumps(data)
    summary = data["summary"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>RecoverAI — Revenue Recovery Dashboard</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600&family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  :root {{
    --bg: #0A0E14;
    --surface: #121826;
    --surface-alt: #1A2233;
    --border: #26304A;
    --text: #EDEFF5;
    --text-muted: #8C94AC;
    --accent-recovered: #43D9A3;
    --accent-escalation: #F2B85C;
    --accent-blocked: #E8687D;
    --accent-primary: #7C93FF;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: 'Inter', -apple-system, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .mono {{ font-family: 'IBM Plex Mono', ui-monospace, monospace; }}
  .wrap {{ max-width: 1180px; margin: 0 auto; padding: 32px 24px 80px; }}

  .topbar {{
    display: flex; justify-content: space-between; align-items: baseline;
    border-bottom: 1px solid var(--border);
    padding-bottom: 20px; margin-bottom: 40px;
  }}
  .brand {{ font-size: 15px; font-weight: 700; letter-spacing: 0.02em; }}
  .brand .dot {{ color: var(--accent-recovered); }}
  .tag {{
    font-family: 'IBM Plex Mono', monospace; font-size: 11px;
    color: var(--text-muted); border: 1px solid var(--border);
    border-radius: 100px; padding: 4px 10px; letter-spacing: 0.03em;
  }}

  .hero {{ padding: 8px 0 36px; border-bottom: 1px solid var(--border); margin-bottom: 32px; }}
  .hero-label {{
    font-family: 'IBM Plex Mono', monospace; font-size: 12px;
    color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.08em;
    margin-bottom: 6px;
  }}
  .hero-number {{
    font-family: 'Fraunces', serif; font-weight: 600;
    font-size: clamp(48px, 8vw, 84px); line-height: 1;
    color: var(--accent-recovered); margin: 0;
  }}
  .hero-sub {{ display: flex; gap: 28px; margin-top: 16px; flex-wrap: wrap; }}
  .hero-sub-item {{ font-size: 13px; color: var(--text-muted); }}
  .hero-sub-item b {{ color: var(--text); font-family: 'IBM Plex Mono', monospace; font-weight: 500; }}

  .grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 1px; background: var(--border);
    border: 1px solid var(--border); margin-bottom: 40px;
  }}
  .stat {{ background: var(--surface); padding: 18px 20px; }}
  .stat-label {{ font-size: 12px; color: var(--text-muted); margin-bottom: 8px; }}
  .stat-value {{ font-family: 'IBM Plex Mono', monospace; font-size: 22px; font-weight: 600; }}
  .stat-value.warn {{ color: var(--accent-escalation); }}
  .stat-value.danger {{ color: var(--accent-blocked); }}

  h2 {{ font-size: 14px; text-transform: uppercase; letter-spacing: 0.06em;
        color: var(--text-muted); font-weight: 600; margin: 0 0 16px; }}

  .mix-row {{ display: grid; grid-template-columns: 160px 1fr 60px; align-items: center;
              gap: 12px; margin-bottom: 10px; font-size: 13px; }}
  .mix-bar-track {{ background: var(--surface-alt); border-radius: 3px; height: 8px; overflow: hidden; }}
  .mix-bar-fill {{ height: 100%; background: var(--accent-primary); border-radius: 3px; }}
  .mix-count {{ font-family: 'IBM Plex Mono', monospace; text-align: right; color: var(--text-muted); }}

  section {{ margin-bottom: 44px; }}

  .table-controls {{ display: flex; gap: 10px; margin-bottom: 14px; }}
  .table-controls input, .table-controls select {{
    background: var(--surface); border: 1px solid var(--border); color: var(--text);
    font-family: 'Inter', sans-serif; font-size: 13px; padding: 8px 12px; border-radius: 6px;
  }}
  .table-controls input {{ flex: 1; }}

  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  thead th {{
    text-align: left; font-weight: 600; color: var(--text-muted);
    font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em;
    padding: 10px 12px; border-bottom: 1px solid var(--border);
  }}
  tbody td {{ padding: 10px 12px; border-bottom: 1px solid var(--border); }}
  tbody tr {{ cursor: pointer; }}
  tbody tr:hover {{ background: var(--surface); }}
  .amount {{ font-family: 'IBM Plex Mono', monospace; }}
  .badge {{
    font-family: 'IBM Plex Mono', monospace; font-size: 11px; padding: 3px 8px;
    border-radius: 4px; display: inline-block;
  }}
  .badge.recovered {{ background: rgba(67,217,163,0.15); color: var(--accent-recovered); }}
  .badge.not_recovered {{ background: rgba(232,104,125,0.12); color: var(--accent-blocked); }}
  .badge.action-escalation {{ background: rgba(242,184,92,0.15); color: var(--accent-escalation); }}
  .badge.action-none {{ background: var(--surface-alt); color: var(--text-muted); }}
  .badge.action-default {{ background: rgba(124,147,255,0.15); color: var(--accent-primary); }}

  .drilldown {{ display: none; background: var(--surface-alt); }}
  .drilldown.open {{ display: table-row; }}
  .drilldown td {{ padding: 16px 20px; }}
  .dd-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px,1fr)); gap: 14px; }}
  .dd-item .k {{ font-size: 11px; color: var(--text-muted); text-transform: uppercase;
                 letter-spacing: 0.04em; margin-bottom: 4px; }}
  .dd-item .v {{ font-size: 13px; }}
  .rule-chip {{
    display: inline-block; font-family: 'IBM Plex Mono', monospace; font-size: 11px;
    background: rgba(124,147,255,0.12); color: var(--accent-primary);
    padding: 2px 7px; border-radius: 4px; margin: 2px 4px 0 0;
  }}

  footer {{ margin-top: 60px; padding-top: 20px; border-top: 1px solid var(--border);
            font-size: 12px; color: var(--text-muted); line-height: 1.6; }}
</style>
</head>
<body>
<div class="wrap">

  <div class="topbar">
    <div class="brand">RECOVER<span class="dot">•</span>AI</div>
    <div class="tag">CONTROLLED SYNTHETIC SIMULATION</div>
  </div>

  <div class="hero">
    <div class="hero-label">Revenue Recovered</div>
    <p class="hero-number">₹<span id="hero-revenue">0</span></p>
    <div class="hero-sub">
      <div class="hero-sub-item">Recovery rate <b id="sub-rate">–</b></div>
      <div class="hero-sub-item">Incremental vs no action <b id="sub-vs-control">–</b></div>
      <div class="hero-sub-item">Incremental vs rule-based <b id="sub-vs-rule">–</b></div>
    </div>
  </div>

  <div class="grid" id="stat-grid"></div>

  <section>
    <h2>Intervention Mix (post-policy, actually authorized)</h2>
    <div id="mix-container"></div>
  </section>

  <section>
    <h2>Transaction Explorer</h2>
    <div class="table-controls">
      <input id="search" type="text" placeholder="Search transaction ID…">
      <select id="filter-outcome">
        <option value="">All outcomes</option>
        <option value="RECOVERED">Recovered</option>
        <option value="NOT_RECOVERED">Not recovered</option>
      </select>
      <select id="filter-action">
        <option value="">All actions</option>
      </select>
    </div>
    <table>
      <thead>
        <tr>
          <th>Transaction</th><th>Amount</th><th>Scenario</th>
          <th>Action taken</th><th>Outcome</th><th>Revenue</th>
        </tr>
      </thead>
      <tbody id="table-body"></tbody>
    </table>
  </section>

  <footer>
    Synthetic dataset ({summary['total_transactions']:,} abandoned/failed checkout events,
    test split). Revenue figures are simulated outcomes from a controlled experiment,
    not real-world or production Razorpay results. Click any row for the full decision trail:
    what the recovery model predicted, what the intervention optimizer recommended, and
    which deterministic policy rules (if any) allowed, overrode, or blocked that recommendation.
  </footer>
</div>

<script>
const DATA = {data_json};

function fmtMoney(n) {{
  return Math.round(n).toLocaleString('en-IN');
}}

function render() {{
  const s = DATA.summary;
  document.getElementById('hero-revenue').textContent = fmtMoney(s.revenue_recovered);
  document.getElementById('sub-rate').textContent = (s.recovery_rate * 100).toFixed(1) + '%';
  document.getElementById('sub-vs-control').textContent = '+₹' + fmtMoney(s.incremental_revenue_vs_control);
  document.getElementById('sub-vs-rule').textContent = '+₹' + fmtMoney(s.incremental_revenue_vs_rule_based);

  const stats = [
    ['Total transactions', s.total_transactions, ''],
    ['Revenue at risk', '₹' + fmtMoney(s.revenue_at_risk), ''],
    ['Recoverable revenue', '₹' + fmtMoney(s.recoverable_revenue), ''],
    ['Total intervention cost', '₹' + fmtMoney(s.total_intervention_cost), ''],
    ['Human escalations', s.human_escalations, 'warn'],
    ['Blocked unsafe actions', s.blocked_unsafe_actions, 'danger'],
    ['Overridden by policy', s.overridden_by_policy, 'warn'],
  ];
  document.getElementById('stat-grid').innerHTML = stats.map(([label, val, cls]) => `
    <div class="stat">
      <div class="stat-label">${{label}}</div>
      <div class="stat-value ${{cls}}">${{val}}</div>
    </div>
  `).join('');

  const mix = s.final_intervention_mix;
  const maxCount = Math.max(...Object.values(mix));
  document.getElementById('mix-container').innerHTML = Object.entries(mix)
    .sort((a,b) => b[1]-a[1])
    .map(([name, count]) => `
      <div class="mix-row">
        <div>${{name}}</div>
        <div class="mix-bar-track"><div class="mix-bar-fill" style="width:${{(count/maxCount*100).toFixed(1)}}%"></div></div>
        <div class="mix-count">${{count}}</div>
      </div>
    `).join('');

  const actionFilter = document.getElementById('filter-action');
  Object.keys(mix).forEach(name => {{
    const opt = document.createElement('option');
    opt.value = name; opt.textContent = name;
    actionFilter.appendChild(opt);
  }});

  renderTable();
}}

function actionBadgeClass(action) {{
  if (action === 'HUMAN_ESCALATION') return 'action-escalation';
  if (action === 'NO_ACTION') return 'action-none';
  return 'action-default';
}}

function renderTable() {{
  const search = document.getElementById('search').value.toLowerCase();
  const outcomeFilter = document.getElementById('filter-outcome').value;
  const actionFilter = document.getElementById('filter-action').value;

  const rows = DATA.transactions.filter(t => {{
    if (search && !t.transaction_id.toLowerCase().includes(search)) return false;
    if (outcomeFilter && t.outcome_simulated !== outcomeFilter) return false;
    if (actionFilter && t.action_taken !== actionFilter) return false;
    return true;
  }}).slice(0, 200);

  const tbody = document.getElementById('table-body');
  tbody.innerHTML = rows.map((t, i) => `
    <tr onclick="toggleDrill(${{i}})">
      <td class="mono">${{t.transaction_id}}</td>
      <td class="amount">₹${{fmtMoney(t.amount)}}</td>
      <td>${{t.scenario.replace('_',' ')}}</td>
      <td><span class="badge ${{actionBadgeClass(t.action_taken)}}">${{t.action_taken}}</span></td>
      <td><span class="badge ${{t.outcome_simulated.toLowerCase()}}">${{t.outcome_simulated.replace('_',' ')}}</span></td>
      <td class="amount">${{t.revenue_recovered > 0 ? '₹' + fmtMoney(t.revenue_recovered) : '–'}}</td>
    </tr>
    <tr class="drilldown" id="dd-${{i}}">
      <td colspan="6">
        <div class="dd-grid">
          <div class="dd-item"><div class="k">What happened</div><div class="v">${{t.what_happened}}</div></div>
          <div class="dd-item"><div class="k">Why considered recoverable</div><div class="v">${{t.why_recoverable}}</div></div>
          <div class="dd-item"><div class="k">Optimizer recommended</div><div class="v">${{t.optimizer_recommended}} (expected value ₹${{fmtMoney(t.optimizer_expected_value)}})</div></div>
          <div class="dd-item"><div class="k">Policy decision</div><div class="v">${{t.policy_allowed}}
            ${{t.policy_overrode ? ' <span style="color:var(--accent-escalation)">(overrode optimizer)</span>' : ''}}
            ${{t.policy_blocked ? ' <span style="color:var(--accent-blocked)">(blocked)</span>' : ''}}
          </div></div>
          <div class="dd-item"><div class="k">Triggered policy rules</div><div class="v">
            ${{t.triggered_rules.length ? t.triggered_rules.map(r => `<span class="rule-chip">${{r}}</span>`).join('') : '<span style="color:var(--text-muted)">none</span>'}}
          </div></div>
          <div class="dd-item"><div class="k">Simulated outcome</div><div class="v">${{t.outcome_simulated}} — ₹${{fmtMoney(t.revenue_recovered)}} recovered</div></div>
        </div>
      </td>
    </tr>
  `).join('');
}}

function toggleDrill(i) {{
  document.getElementById('dd-' + i).classList.toggle('open');
}}

document.getElementById('search').addEventListener('input', renderTable);
document.getElementById('filter-outcome').addEventListener('change', renderTable);
document.getElementById('filter-action').addEventListener('change', renderTable);

render();
</script>
</body>
</html>
"""


def main():
    with open(f"{RESULTS_DIR}/dashboard_data.json", encoding="utf-8") as f:
        data = json.load(f)
    html = build_html(data)
    with open(f"{RESULTS_DIR}/dashboard.html", "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Wrote {RESULTS_DIR}/dashboard.html ({len(html):,} bytes)")


if __name__ == "__main__":
    main()
