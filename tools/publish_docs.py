#!/usr/bin/env python3
# Purpose: Export reqs/ to docs/reqs/ with StrictDoc and regenerate the docs/index.html landing page.
# Rationale: Generating the landing page from the exported files keeps its links complete as documents are added.
# Assumptions: strictdoc is on PATH; benchmark results, when present, are in docs/bench/results.json (TP-BENCH-006).
# Constraints: Standard library only; benchmark data is embedded so the page also works from file://.
# Reference: Req: SSS-DOC-001, SSS-DOC-002, TP-BENCH-006
"""Usage: tools/publish_docs.py  (run from the repository root)"""
import html
import json
import pathlib
import shutil
import subprocess
import tempfile

DOCS = pathlib.Path("docs")
RESULTS = DOCS / "bench" / "results.json"

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>control-rs</title>
<style>
body{{font:16px/1.5 system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;color:#1d2433}}
h1{{margin-bottom:0}} .sub{{color:#5a6478;margin-top:.2rem}}
ul.docs{{columns:2}} table{{border-collapse:collapse;margin:1rem 0}}
td,th{{border:1px solid #d5d9e0;padding:.25rem .6rem;text-align:right}} th{{background:#f2f4f7}}
td:first-child,th:first-child{{text-align:left}} .none{{color:#5a6478;font-style:italic}}
</style></head><body>
<h1>control-rs</h1>
<p class="sub">A 1:1 Rust port of python-control.</p>
<h2>Requirements</h2>
<p><a href="reqs/index.html">Full requirements tree (StrictDoc)</a></p>
{groups}
<h2>Benchmarks</h2>
<p>python-control against control-rs for state dimension n = 2 to 1024 (TP-001).</p>
<div id="bench"></div>
<script>
const data = {results};
const el = document.getElementById("bench");
const fmt = x => x == null ? "-" : x.toExponential(3);
function plot(rows) {{
  const pts = rows.flatMap(r => [r.python_s, r.rust_s]).filter(x => x > 0);
  if (!pts.length) return "";
  const W = 420, H = 260, L = 60, B = 36, T = 10, R = 10;
  const ns = rows.map(r => r.n), lx0 = Math.log10(Math.min(...ns)), lx1 = Math.log10(Math.max(...ns)) || lx0 + 1;
  const ly0 = Math.floor(Math.log10(Math.min(...pts))), ly1 = Math.ceil(Math.log10(Math.max(...pts)));
  const X = n => L + (Math.log10(n) - lx0) / Math.max(lx1 - lx0, 1e-9) * (W - L - R);
  const Y = t => H - B - (Math.log10(t) - ly0) / Math.max(ly1 - ly0, 1) * (H - B - T);
  let s = `<svg width="${{W}}" height="${{H}}" role="img" aria-label="time against n" style="font:11px system-ui">`;
  for (let e = ly0; e <= ly1; e++) s += `<line x1="${{L}}" x2="${{W - R}}" y1="${{Y(10 ** e)}}" y2="${{Y(10 ** e)}}" stroke="#e4e7ec"/><text x="${{L - 4}}" y="${{Y(10 ** e) + 4}}" text-anchor="end">1e${{e}}</text>`;
  for (const n of ns) s += `<text x="${{X(n)}}" y="${{H - B + 14}}" text-anchor="middle">${{n}}</text>`;
  s += `<text x="${{(L + W) / 2}}" y="${{H - 4}}" text-anchor="middle">n</text><text x="12" y="${{H / 2}}" transform="rotate(-90 12 ${{H / 2}})" text-anchor="middle">seconds</text>`;
  for (const [key, col, name, y] of [["python_s", "#c2410c", "python-control", 14], ["rust_s", "#1d4ed8", "control-rs", 28]]) {{
    const p = rows.filter(r => r[key] > 0).map(r => [X(r.n), Y(r[key])]);
    if (p.length) s += `<polyline fill="none" stroke="${{col}}" stroke-width="2" points="${{p.map(q => q.join(",")).join(" ")}}"/>` +
      p.map(q => `<circle cx="${{q[0]}}" cy="${{q[1]}}" r="3" fill="${{col}}"/>`).join("");
    s += `<rect x="${{L + 8}}" y="${{y - 8}}" width="10" height="3" fill="${{col}}"/><text x="${{L + 22}}" y="${{y - 4}}">${{name}}</text>`;
  }}
  return s + "</svg>";
}}
if (!data || !data.results || !data.results.length) {{
  el.innerHTML = '<p class="none">No benchmark results yet.</p>';
}} else {{
  const m = data.meta || {{}};
  let out = "<table>" + Object.entries(m).map(([k, v]) => `<tr><th>${{k}}</th><td style="text-align:left">${{v}}</td></tr>`).join("") + "</table>";
  out += "<p>Speedup = python_s / rust_s, shown only for cases whose Rust result passed the correctness check (status ok). " +
         "python-unavailable: python-control needs slycot, which is not installed; only the Rust time is shown. skip: a single call exceeded 60 s.</p>";
  const byFn = {{}};
  for (const r of data.results) (byFn[r.function] ||= []).push(r);
  for (const [fn, rows] of Object.entries(byFn)) {{
    rows.sort((a, b) => a.n - b.n);
    out += `<h3>${{fn}}</h3><div style="display:flex;gap:1.5rem;flex-wrap:wrap;align-items:flex-start"><table><tr><th>n</th><th>Python (s)</th><th>Rust (s)</th><th>Speedup</th><th>Status</th></tr>`;
    for (const r of rows) {{
      const ok = r.status === "ok" && r.python_s && r.rust_s;
      out += `<tr title="${{(r.note || "").replace(/"/g, "&quot;")}}"><td>${{r.n}}</td><td>${{fmt(r.python_s)}}</td><td>${{fmt(r.rust_s)}}</td>` +
             `<td>${{ok ? (r.python_s / r.rust_s).toFixed(1) + "x" : "-"}}</td><td>${{r.status}}</td></tr>`;
    }}
    out += "</table>" + plot(rows) + "</div>";
  }}
  el.innerHTML = out;
}}
</script>
</body></html>
"""


def export():
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["strictdoc", "export", "reqs", "--output-dir", tmp], check=True)
        shutil.rmtree(DOCS / "reqs", ignore_errors=True)
        shutil.copytree(pathlib.Path(tmp) / "html", DOCS / "reqs")


def groups():
    names = {"sss": "System requirements", "srs": "Software requirements (per module)",
             "tp": "Test plans"}
    out = []
    for key, label in names.items():
        files = sorted((DOCS / "reqs" / "reqs" / key).glob("*.sdoc.html"))
        if not files:
            continue
        items = "".join(
            f'<li><a href="{html.escape(str(f.relative_to(DOCS)))}">{html.escape(f.name.removesuffix(".sdoc.html"))}</a></li>'
            for f in files)
        out.append(f"<h3>{label}</h3><ul class=\"docs\">{items}</ul>")
    return "\n".join(out)


def main():
    export()
    results = RESULTS.read_text() if RESULTS.exists() else "null"
    json.loads(results)
    (DOCS / "index.html").write_text(PAGE.format(groups=groups(), results=results))


if __name__ == "__main__":
    main()
