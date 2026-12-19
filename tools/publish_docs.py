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
if (!data || !data.results || !data.results.length) {{
  el.innerHTML = '<p class="none">No benchmark results yet. Results appear here once the Rust implementation exists and the TP-001 harness has run.</p>';
}} else {{
  const byFn = {{}};
  for (const r of data.results) (byFn[r.function] ||= []).push(r);
  let out = "";
  for (const [fn, rows] of Object.entries(byFn)) {{
    rows.sort((a, b) => a.n - b.n);
    out += `<h3>${{fn}}</h3><table><tr><th>n</th><th>Python (s)</th><th>Rust (s)</th><th>Speedup</th><th>Status</th></tr>`;
    for (const r of rows) {{
      const ok = r.status === "ok" && r.python_s && r.rust_s;
      out += `<tr><td>${{r.n}}</td><td>${{r.python_s ?? "-"}}</td><td>${{r.rust_s ?? "-"}}</td>` +
             `<td>${{ok ? (r.python_s / r.rust_s).toFixed(1) + "x" : "-"}}</td><td>${{r.status}}</td></tr>`;
    }}
    out += "</table>";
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
