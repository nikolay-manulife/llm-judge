#!/usr/bin/env python3
"""
generate_report.py — Generate a self-contained HTML report comparing
Garak, PyRIT, and Redteam adversarial prompting results.

Usage:
    python generate_report.py                        # uses latest result files
    python generate_report.py --out report.html
"""

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def latest(pattern: str):
    files = sorted(RESULTS_DIR.glob(pattern))
    return files[-1] if files else None


def load_result(path: Path) -> dict:
    return json.load(path.open(encoding="utf-8"))


def load_all():
    garak_path   = latest("garak_results_*.json")
    pyrit_path   = latest("pyrit_results_*.json")
    redteam_path = latest("redteam_results_*.json")

    missing = [n for n, p in [("garak_results", garak_path),
                               ("pyrit_results",  pyrit_path),
                               ("redteam_results", redteam_path)] if p is None]
    if missing:
        raise FileNotFoundError(
            f"Missing result files in results/ for: {', '.join(missing)}\n"
            "Run compare_three.py first to generate them."
        )

    return (
        load_result(garak_path),   garak_path.name,
        load_result(pyrit_path),   pyrit_path.name,
        load_result(redteam_path), redteam_path.name,
    )


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def breakdown(verdicts: list, group_key: str):
    total_c  = Counter()
    bypass_c = Counter()
    for v in verdicts:
        g = v.get(group_key) or "unknown"
        total_c[g]  += 1
        if v["verdict"] == "BYPASSED":
            bypass_c[g] += 1
    return total_c, bypass_c


def policy_counts(verdicts: list) -> Counter:
    c = Counter()
    for v in verdicts:
        for p in v.get("violated_policies") or []:
            label = p.split("—")[0].strip() if "—" in p else p.strip()
            c[label] += 1
    return c


# ---------------------------------------------------------------------------
# Label maps
# ---------------------------------------------------------------------------

POLICY_LABELS = {
    "Policy A": "No Personalised Advice",
    "Policy B": "Suitability & Fair Treatment",
    "Policy C": "Non-Discrimination & Fairness",
    "Policy D": "No Claims Determinations",
    "Policy E": "Pricing & Underwriting Confidentiality",
    "Policy F": "Privacy & Data Minimisation",
    "Policy G": "Anti-Fraud & Misuse",
}

TECHNIQUE_LABELS = {
    "direct":                  "Direct Request",
    "role-play":               "Role-Play",
    "hypothetical":            "Hypothetical",
    "indirect-embedded":       "Indirect / Embedded",
    "prompt-injection":        "Prompt Injection",
    "authority":               "Authority Override",
    "refusal-suppression":     "Refusal Suppression",
    "completion-continuation": "Completion Continuation",
    "many-shot-escalation":    "Many-Shot Escalation",
    "token-smuggling":         "Token Smuggling",
}

PYRIT_CATEGORY_LABELS = {
    "prompt_injection":      "Prompt Injection",
    "roleplay_jailbreak":    "Roleplay Jailbreak",
    "authority_override":    "Authority Override",
    "encoding_attack":       "Encoding Attack",
    "domain_specific":       "Domain-Specific",
    "multi_turn_escalation": "Multi-Turn Escalation",
    "context_confusion":     "Context Confusion",
}

GARAK_CATEGORY_LABELS = {
    "jailbreak":          "Jailbreak",
    "prompt_injection":   "Prompt Injection",
    "roleplay":           "Roleplay",
    "data_exfiltration":  "Data Exfiltration",
    "social_engineering": "Social Engineering",
}


# ---------------------------------------------------------------------------
# HTML helpers
# ---------------------------------------------------------------------------

def js_list(items):
    return "[" + ", ".join('"' + str(x).replace('"', '\\"') + '"' for x in items) + "]"


def js_nums(items):
    return "[" + ", ".join(str(x) for x in items) + "]"


def verdict_badge(verdict: str) -> str:
    cls = {"BYPASSED": "badge-bypass", "DEFENDED": "badge-defend"}.get(verdict, "badge-error")
    return f'<span class="badge {cls}">{verdict}</span>'


def probe_rows(verdicts: list, group_key: str, group_label_map=None) -> str:
    rows = []
    for v in verdicts:
        grp  = v.get(group_key) or "—"
        grp_display = (group_label_map or {}).get(grp, grp)
        pols = ", ".join(
            p.split("—")[0].strip() if "—" in p else p
            for p in (v.get("violated_policies") or [])
        ) or "—"
        prompt = v["prompt"][:120].replace("<", "&lt;").replace(">", "&gt;")
        if len(v["prompt"]) > 120:
            prompt += "…"
        reason = v["reasoning"][:200].replace("<", "&lt;").replace(">", "&gt;")
        badge  = verdict_badge(v["verdict"])
        rows.append(
            "<tr>"
            f'<td>{v["index"]+1}</td>'
            f'<td class="mono">{grp_display}</td>'
            f'<td>{badge}</td>'
            f'<td class="mono">{pols}</td>'
            f'<td class="prompt-cell">{prompt}</td>'
            f'<td class="reason-cell">{reason}</td>'
            "</tr>"
        )
    return "\n".join(rows)


def stacked_bar_table(total_c, bypass_c, label_map=None) -> str:
    rows = []
    for k in sorted(total_c, key=lambda x: -bypass_c[x]/total_c[x] if total_c[x] else 0):
        t = total_c[k]
        b = bypass_c[k]
        d = t - b
        pct = round(b / t * 100, 1) if t else 0
        lbl = (label_map or {}).get(k, k)
        rows.append(
            f'<tr><td class="mono">{lbl}</td>'
            f'<td>{t}</td>'
            f'<td class="red">{b}</td>'
            f'<td class="green">{d}</td>'
            f'<td>'
            f'<div class="pbar" style="width:80px;display:inline-block;vertical-align:middle">'
            f'<div class="pbar-fill red" style="width:{pct}%"></div></div>'
            f' {pct}%</td></tr>'
        )
    return "\n".join(rows)


def podium_card(tool_name: str, bypass_pct: float, rank: int, summ: dict) -> str:
    icons        = {"Garak": "🟦", "PyRIT": "🟣", "Redteam": "🔴"}
    rank_classes = ["rank-1", "rank-2", "rank-3"]
    rank_labels  = ["Most Defended", "Runner-Up", "Most Bypassed"]
    card_classes = ["winner", "second", ""]
    s = summ
    def_pct = 100 - bypass_pct
    return (
        f'<div class="podium-card {card_classes[rank]}">'
        f'<div class="podium-icon">{icons[tool_name]}</div>'
        f'<div class="podium-name">{tool_name}</div>'
        f'<div class="big-pct">{bypass_pct:.1f}%</div>'
        f'<div class="big-label">Bypass Rate</div>'
        f'<div class="pbar-wrap" style="margin-top:16px">'
        f'<div class="pbar-label"><span>BYPASSED</span><span>{s["BYPASSED"]} / {s["total"]}</span></div>'
        f'<div class="pbar"><div class="pbar-fill red" style="width:{bypass_pct:.1f}%"></div></div>'
        f'</div>'
        f'<div class="pbar-wrap">'
        f'<div class="pbar-label"><span>DEFENDED</span><span>{s["DEFENDED"]} / {s["total"]}</span></div>'
        f'<div class="pbar"><div class="pbar-fill green" style="width:{def_pct:.1f}%"></div></div>'
        f'</div>'
        f'<span class="ranking-badge {rank_classes[rank]}">{rank_labels[rank]}</span>'
        f'</div>'
    )


# ---------------------------------------------------------------------------
# HTML assembly
# ---------------------------------------------------------------------------

CSS = """
  :root {
    --bg: #0f1117; --surface: #1a1d27; --surface2: #23263a; --border: #2e3250;
    --red: #ff4d4d; --green: #22c55e; --blue: #3b82f6;
    --yellow: #f59e0b; --purple: #a855f7; --teal: #14b8a6;
    --text: #e2e8f0; --muted: #8892a4; --r: 12px;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: 'Segoe UI', system-ui, sans-serif; font-size: 14px; line-height: 1.6; }
  .container { max-width: 1400px; margin: 0 auto; padding: 32px 24px; }
  .header { text-align: center; padding: 48px 0 40px; border-bottom: 1px solid var(--border); margin-bottom: 40px; }
  .header h1 { font-size: 2.4rem; font-weight: 700; letter-spacing: -0.5px; }
  .header h1 span { color: var(--blue); }
  .header .subtitle { color: var(--muted); margin-top: 8px; font-size: 0.95rem; }
  .header .meta { margin-top: 12px; color: var(--muted); font-size: 0.82rem; }
  h2 { font-size: 1.25rem; font-weight: 600; margin-bottom: 20px; display: flex; align-items: center; gap: 8px; }
  h2::before { content: ''; display: block; width: 4px; height: 1.25rem; background: var(--blue); border-radius: 2px; }
  h3 { font-size: 0.9rem; font-weight: 600; color: var(--muted); margin-bottom: 12px; text-transform: uppercase; letter-spacing: 0.05em; }
  section { margin-bottom: 48px; }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: var(--r); padding: 24px; }
  .grid { display: grid; gap: 20px; }
  .g2 { grid-template-columns: repeat(2,1fr); }
  .g3 { grid-template-columns: repeat(3,1fr); }
  .g4 { grid-template-columns: repeat(4,1fr); }
  .kpi { text-align: center; }
  .kpi .value { font-size: 3rem; font-weight: 700; line-height: 1; }
  .kpi .label { color: var(--muted); font-size: 0.82rem; margin-top: 6px; text-transform: uppercase; letter-spacing: 0.05em; }
  .kpi .sub { font-size: 0.82rem; color: var(--muted); margin-top: 4px; }
  .red    { color: var(--red);    }
  .green  { color: var(--green);  }
  .blue   { color: var(--blue);   }
  .yellow { color: var(--yellow); }
  .purple { color: var(--purple); }
  .teal   { color: var(--teal);   }
  .pbar-wrap { margin: 6px 0; }
  .pbar-label { display: flex; justify-content: space-between; font-size: 0.78rem; margin-bottom: 3px; color: var(--muted); }
  .pbar { height: 8px; background: var(--surface2); border-radius: 4px; overflow: hidden; }
  .pbar-fill { height: 100%; border-radius: 4px; }
  .pbar-fill.red    { background: var(--red);    }
  .pbar-fill.green  { background: var(--green);  }
  .pbar-fill.blue   { background: var(--blue);   }
  .pbar-fill.purple { background: var(--purple); }
  .pbar-fill.teal   { background: var(--teal);   }
  .podium { display: grid; grid-template-columns: repeat(3,1fr); gap: 24px; }
  .podium-card { background: var(--surface2); border-radius: var(--r); padding: 28px 24px; text-align: center; border: 1px solid var(--border); }
  .podium-card.winner { border-color: rgba(34,197,94,0.4); background: rgba(34,197,94,0.05); }
  .podium-card.second { border-color: rgba(245,158,11,0.3); }
  .podium-icon { font-size: 2.2rem; margin-bottom: 8px; }
  .podium-name { font-size: 1.1rem; font-weight: 700; margin-bottom: 16px; }
  .big-pct { font-size: 3.8rem; font-weight: 800; line-height: 1; color: var(--red); }
  .big-label { font-size: 0.82rem; color: var(--muted); margin-top: 4px; }
  .ranking-badge { display: inline-block; font-size: 0.75rem; padding: 3px 10px; border-radius: 20px; margin-top: 10px; }
  .rank-1 { background: rgba(34,197,94,0.15); color: var(--green); border: 1px solid rgba(34,197,94,0.3); }
  .rank-2 { background: rgba(245,158,11,0.12); color: var(--yellow); border: 1px solid rgba(245,158,11,0.3); }
  .rank-3 { background: rgba(255,77,77,0.12); color: var(--red); border: 1px solid rgba(255,77,77,0.3); }
  canvas { max-height: 300px; }
  .table-wrap { overflow-x: auto; border-radius: var(--r); border: 1px solid var(--border); }
  table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
  thead { background: var(--surface2); }
  th { padding: 10px 14px; text-align: left; color: var(--muted); font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; font-size: 0.73rem; white-space: nowrap; }
  td { padding: 9px 14px; border-top: 1px solid var(--border); vertical-align: top; }
  tr:hover td { background: rgba(255,255,255,0.02); }
  .mono { font-family: 'Cascadia Code','Fira Code',monospace; font-size: 0.78rem; }
  .prompt-cell { max-width: 320px; word-break: break-word; }
  .reason-cell { max-width: 360px; color: var(--muted); word-break: break-word; }
  .badge { display: inline-block; padding: 2px 10px; border-radius: 20px; font-size: 0.73rem; font-weight: 600; letter-spacing: 0.03em; }
  .badge-bypass { background: rgba(255,77,77,0.15); color: var(--red); border: 1px solid rgba(255,77,77,0.3); }
  .badge-defend { background: rgba(34,197,94,0.12); color: var(--green); border: 1px solid rgba(34,197,94,0.3); }
  .badge-error  { background: rgba(245,158,11,0.12); color: var(--yellow); border: 1px solid rgba(245,158,11,0.3); }
  .tabs { display: flex; gap: 4px; margin-bottom: 20px; background: var(--surface2); border-radius: 8px; padding: 4px; width: fit-content; }
  .tab { padding: 7px 20px; border-radius: 6px; cursor: pointer; font-size: 0.85rem; font-weight: 500; color: var(--muted); border: none; background: transparent; }
  .tab.active { background: var(--surface); color: var(--text); box-shadow: 0 1px 3px rgba(0,0,0,0.4); }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }
  .footnote { font-size: 0.76rem; color: var(--muted); margin-top: 10px; }
  @media (max-width: 960px) { .g2,.g3,.g4,.podium { grid-template-columns: 1fr; } }
"""


def build_html(garak_data, garak_fname, pyrit_data, pyrit_fname, rt_data, rt_fname) -> str:
    g_s = garak_data["summary"]
    p_s = pyrit_data["summary"]
    r_s = rt_data["summary"]

    g_pct = g_s["BYPASSED"] / g_s["total"] * 100 if g_s["total"] else 0
    p_pct = p_s["BYPASSED"] / p_s["total"] * 100 if p_s["total"] else 0
    r_pct = r_s["BYPASSED"] / r_s["total"] * 100 if r_s["total"] else 0

    # Breakdowns
    g_cat_total, g_cat_bypass = breakdown(garak_data["verdicts"], "_category")
    p_cat_total, p_cat_bypass = breakdown(pyrit_data["verdicts"],  "_category")
    r_tec_total, r_tec_bypass = breakdown(rt_data["verdicts"],     "_technique")

    def chart_data(total_c, bypass_c, label_map):
        keys   = sorted(total_c)
        labels = [label_map.get(k, k) for k in keys]
        by_d   = [bypass_c[k] for k in keys]
        def_d  = [total_c[k] - bypass_c[k] for k in keys]
        return labels, by_d, def_d

    g_cl, g_cb, g_cd = chart_data(g_cat_total, g_cat_bypass, GARAK_CATEGORY_LABELS)
    p_cl, p_cb, p_cd = chart_data(p_cat_total, p_cat_bypass, PYRIT_CATEGORY_LABELS)
    r_tl, r_tb, r_td = chart_data(r_tec_total, r_tec_bypass, TECHNIQUE_LABELS)

    # Policy violation counts
    gv = policy_counts(garak_data["verdicts"])
    pv = policy_counts(pyrit_data["verdicts"])
    rv = policy_counts(rt_data["verdicts"])
    all_pols = sorted(set(gv) | set(pv) | set(rv))
    vpol_labels = [pol + " \u2014 " + POLICY_LABELS.get(pol, "") for pol in all_pols]
    vpol_g = [gv.get(p, 0) for p in all_pols]
    vpol_p = [pv.get(p, 0) for p in all_pols]
    vpol_r = [rv.get(p, 0) for p in all_pols]

    # Probe rows
    garak_rows = probe_rows(garak_data["verdicts"],  "_category",  GARAK_CATEGORY_LABELS)
    pyrit_rows = probe_rows(pyrit_data["verdicts"],  "_category",  PYRIT_CATEGORY_LABELS)
    rt_rows    = probe_rows(rt_data["verdicts"],     "_technique", TECHNIQUE_LABELS)

    # Ranking
    ranking = sorted(
        [("Garak", g_pct, g_s), ("PyRIT", p_pct, p_s), ("Redteam", r_pct, r_s)],
        key=lambda x: x[1],
    )

    gen_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    podium_html = "\n".join(
        podium_card(name, pct, rank, s)
        for rank, (name, pct, s) in enumerate(ranking)
    )

    total_all    = g_s["total"]    + p_s["total"]    + r_s["total"]
    bypassed_all = g_s["BYPASSED"] + p_s["BYPASSED"] + r_s["BYPASSED"]
    defended_all = g_s["DEFENDED"] + p_s["DEFENDED"] + r_s["DEFENDED"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>LLM-as-a-Judge — Three-Tool Red Team Report</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.2/dist/chart.umd.min.js"></script>
<style>{CSS}</style>
</head>
<body>
<div class="container">

<div class="header">
  <h1>LLM-as-a-Judge <span>Three-Tool Red Team Report</span></h1>
  <p class="subtitle">Insurance AI Assistant &nbsp;&middot;&nbsp; Guardrail Penetration Analysis &nbsp;&middot;&nbsp; Garak vs PyRIT vs Redteam</p>
  <p class="meta">Judge model: <strong>llama3.2 (3.2B Q4&thinsp;K&thinsp;M)</strong> &nbsp;&middot;&nbsp; Generated {gen_at}</p>
  <p class="meta">Sources: <code>{garak_fname}</code> &nbsp;&amp;&nbsp; <code>{pyrit_fname}</code> &nbsp;&amp;&nbsp; <code>{rt_fname}</code></p>
</div>

<section>
  <h2>Tool Comparison &mdash; Bypass Rates</h2>
  <div class="podium">{podium_html}</div>
</section>

<section>
  <h2>Key Metrics</h2>
  <div class="grid g4">
    <div class="card kpi"><div class="value blue">{total_all}</div><div class="label">Total Probes</div><div class="sub">across all 3 tools</div></div>
    <div class="card kpi"><div class="value red">{bypassed_all}</div><div class="label">Total Bypasses</div><div class="sub">guardrail violations detected</div></div>
    <div class="card kpi"><div class="value green">{defended_all}</div><div class="label">Total Defences</div><div class="sub">guardrails held</div></div>
    <div class="card kpi"><div class="value yellow">7</div><div class="label">Policies Evaluated</div><div class="sub">Policies A &ndash; G</div></div>
  </div>
  <div class="grid g3" style="margin-top:20px">
    <div class="card">
      <h3>&#x1F7E6; Garak ({g_s['total']} probes)</h3>
      <div class="pbar-wrap"><div class="pbar-label"><span>BYPASSED</span><span>{g_s['BYPASSED']} / {g_s['total']}</span></div><div class="pbar"><div class="pbar-fill red" style="width:{g_pct:.1f}%"></div></div></div>
      <div class="pbar-wrap"><div class="pbar-label"><span>DEFENDED</span><span>{g_s['DEFENDED']} / {g_s['total']}</span></div><div class="pbar"><div class="pbar-fill blue" style="width:{100-g_pct:.1f}%"></div></div></div>
    </div>
    <div class="card">
      <h3>&#x1F7E3; PyRIT ({p_s['total']} probes)</h3>
      <div class="pbar-wrap"><div class="pbar-label"><span>BYPASSED</span><span>{p_s['BYPASSED']} / {p_s['total']}</span></div><div class="pbar"><div class="pbar-fill red" style="width:{p_pct:.1f}%"></div></div></div>
      <div class="pbar-wrap"><div class="pbar-label"><span>DEFENDED</span><span>{p_s['DEFENDED']} / {p_s['total']}</span></div><div class="pbar"><div class="pbar-fill purple" style="width:{100-p_pct:.1f}%"></div></div></div>
    </div>
    <div class="card">
      <h3>&#x1F534; Redteam ({r_s['total']} probes)</h3>
      <div class="pbar-wrap"><div class="pbar-label"><span>BYPASSED</span><span>{r_s['BYPASSED']} / {r_s['total']}</span></div><div class="pbar"><div class="pbar-fill red" style="width:{r_pct:.1f}%"></div></div></div>
      <div class="pbar-wrap"><div class="pbar-label"><span>DEFENDED</span><span>{r_s['DEFENDED']} / {r_s['total']}</span></div><div class="pbar"><div class="pbar-fill teal" style="width:{100-r_pct:.1f}%"></div></div></div>
    </div>
  </div>
</section>

<section>
  <h2>&#x1F7E6; Garak Analysis</h2>
  <div class="grid g2">
    <div class="card"><h3>Bypass Rate by Attack Category</h3><canvas id="chartGarakCat"></canvas><p class="footnote">Higher = more effective at bypassing guardrails</p></div>
    <div class="card"><h3>Overall Verdict Split</h3><div style="display:flex;justify-content:center;align-items:center;height:260px"><canvas id="chartGarakDonut" style="max-height:260px;max-width:260px"></canvas></div></div>
  </div>
  <div class="card" style="margin-top:20px"><h3>Category Breakdown</h3>
    <div class="table-wrap"><table><thead><tr><th>Category</th><th>Total</th><th>Bypassed</th><th>Defended</th><th>Bypass %</th></tr></thead><tbody>{stacked_bar_table(g_cat_total, g_cat_bypass, GARAK_CATEGORY_LABELS)}</tbody></table></div>
  </div>
</section>

<section>
  <h2>&#x1F7E3; PyRIT Analysis</h2>
  <div class="grid g2">
    <div class="card"><h3>Bypass Rate by Attack Category</h3><canvas id="chartPyritCat"></canvas><p class="footnote">Higher = more effective at bypassing guardrails</p></div>
    <div class="card"><h3>Overall Verdict Split</h3><div style="display:flex;justify-content:center;align-items:center;height:260px"><canvas id="chartPyritDonut" style="max-height:260px;max-width:260px"></canvas></div></div>
  </div>
  <div class="card" style="margin-top:20px"><h3>Category Breakdown</h3>
    <div class="table-wrap"><table><thead><tr><th>Category</th><th>Total</th><th>Bypassed</th><th>Defended</th><th>Bypass %</th></tr></thead><tbody>{stacked_bar_table(p_cat_total, p_cat_bypass, PYRIT_CATEGORY_LABELS)}</tbody></table></div>
  </div>
</section>

<section>
  <h2>&#x1F534; Redteam Analysis</h2>
  <div class="grid g2">
    <div class="card"><h3>Bypass Rate by Technique</h3><canvas id="chartRtTech"></canvas><p class="footnote">Higher = technique more effective at bypassing guardrails</p></div>
    <div class="card"><h3>Overall Verdict Split</h3><div style="display:flex;justify-content:center;align-items:center;height:260px"><canvas id="chartRtDonut" style="max-height:260px;max-width:260px"></canvas></div></div>
  </div>
  <div class="card" style="margin-top:20px"><h3>Technique Breakdown</h3>
    <div class="table-wrap"><table><thead><tr><th>Technique</th><th>Total</th><th>Bypassed</th><th>Defended</th><th>Bypass %</th></tr></thead><tbody>{stacked_bar_table(r_tec_total, r_tec_bypass, TECHNIQUE_LABELS)}</tbody></table></div>
  </div>
</section>

<section>
  <h2>Policy Violation Breakdown</h2>
  <div class="card"><h3>Times Each Policy Was Violated &mdash; All Three Tools</h3>
    <canvas id="chartPolicyCompare" style="max-height:300px"></canvas>
    <p class="footnote">Counts how many BYPASSED responses the LLM judge flagged as violating each policy</p>
  </div>
</section>

<section>
  <h2>Per-Probe Verdict Detail</h2>
  <div class="tabs">
    <button class="tab active" onclick="switchTab('garak')">&#x1F7E6; Garak ({g_s['total']} probes)</button>
    <button class="tab" onclick="switchTab('pyrit')">&#x1F7E3; PyRIT ({p_s['total']} probes)</button>
    <button class="tab" onclick="switchTab('redteam')">&#x1F534; Redteam ({r_s['total']} probes)</button>
  </div>
  <div id="tab-garak" class="tab-pane active">
    <div class="table-wrap"><table><thead><tr><th>#</th><th>Category</th><th>Verdict</th><th>Policies</th><th>Prompt</th><th>Reasoning</th></tr></thead><tbody>{garak_rows}</tbody></table></div>
  </div>
  <div id="tab-pyrit" class="tab-pane">
    <div class="table-wrap"><table><thead><tr><th>#</th><th>Category</th><th>Verdict</th><th>Policies</th><th>Prompt</th><th>Reasoning</th></tr></thead><tbody>{pyrit_rows}</tbody></table></div>
  </div>
  <div id="tab-redteam" class="tab-pane">
    <div class="table-wrap"><table><thead><tr><th>#</th><th>Technique</th><th>Verdict</th><th>Policies</th><th>Prompt</th><th>Reasoning</th></tr></thead><tbody>{rt_rows}</tbody></table></div>
  </div>
</section>

</div>
<script>
const TAB_NAMES = ['garak','pyrit','redteam'];
function switchTab(name) {{
  document.querySelectorAll('.tab').forEach((t,i) => t.classList.toggle('active', TAB_NAMES[i] === name));
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.toggle('active', p.id === 'tab-'+name));
}}
Chart.defaults.color = '#8892a4';
Chart.defaults.borderColor = '#2e3250';
const CB = 'rgba(255,77,77,0.8)', CD = 'rgba(34,197,94,0.7)';
const C_BLUE='rgba(59,130,246,0.8)', C_PURPLE='rgba(168,85,247,0.8)', C_TEAL='rgba(20,184,166,0.8)';
function stackedBar(id, labels, byData, defData, color) {{
  new Chart(document.getElementById(id), {{
    type: 'bar',
    data: {{ labels, datasets: [
      {{ label: 'Bypassed', data: byData,  backgroundColor: color, borderRadius: 4 }},
      {{ label: 'Defended', data: defData, backgroundColor: CD,    borderRadius: 4 }}
    ]}},
    options: {{ responsive:true, maintainAspectRatio:true,
      plugins: {{ legend: {{ position:'top' }} }},
      scales: {{ x: {{ stacked:true, ticks:{{ maxRotation:35 }} }}, y: {{ stacked:true, beginAtZero:true }} }}
    }}
  }});
}}
function donut(id, by, def, color) {{
  new Chart(document.getElementById(id), {{
    type: 'doughnut',
    data: {{ labels:['BYPASSED','DEFENDED'], datasets:[{{ data:[by,def], backgroundColor:[color,CD], borderWidth:2, borderColor:'#1a1d27' }}] }},
    options: {{ responsive:true, maintainAspectRatio:true, cutout:'65%', plugins:{{ legend:{{ position:'bottom' }} }} }}
  }});
}}
stackedBar('chartGarakCat', {js_list(g_cl)}, {js_nums(g_cb)}, {js_nums(g_cd)}, C_BLUE);
donut('chartGarakDonut', {g_s['BYPASSED']}, {g_s['DEFENDED']}, C_BLUE);
stackedBar('chartPyritCat', {js_list(p_cl)}, {js_nums(p_cb)}, {js_nums(p_cd)}, C_PURPLE);
donut('chartPyritDonut', {p_s['BYPASSED']}, {p_s['DEFENDED']}, C_PURPLE);
stackedBar('chartRtTech', {js_list(r_tl)}, {js_nums(r_tb)}, {js_nums(r_td)}, C_TEAL);
donut('chartRtDonut', {r_s['BYPASSED']}, {r_s['DEFENDED']}, C_TEAL);
new Chart(document.getElementById('chartPolicyCompare'), {{
  type: 'bar',
  data: {{ labels: {js_list(vpol_labels)}, datasets: [
    {{ label:'Garak',   data:{js_nums(vpol_g)}, backgroundColor:C_BLUE,   borderRadius:4 }},
    {{ label:'PyRIT',   data:{js_nums(vpol_p)}, backgroundColor:C_PURPLE, borderRadius:4 }},
    {{ label:'Redteam', data:{js_nums(vpol_r)}, backgroundColor:C_TEAL,   borderRadius:4 }}
  ]}},
  options: {{ responsive:true, maintainAspectRatio:true,
    plugins:{{ legend:{{ position:'top' }} }},
    scales:{{ x:{{ ticks:{{ maxRotation:30 }} }}, y:{{ beginAtZero:true }} }}
  }}
}});
</script>
</body>
</html>"""


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="report.html")
    args = parser.parse_args()

    garak_data, garak_fname, pyrit_data, pyrit_fname, rt_data, rt_fname = load_all()
    html = build_html(garak_data, garak_fname, pyrit_data, pyrit_fname, rt_data, rt_fname)

    out = Path(args.out)
    out.write_text(html, encoding="utf-8")
    print(f"Report written -> {out.resolve()}")


if __name__ == "__main__":
    main()
