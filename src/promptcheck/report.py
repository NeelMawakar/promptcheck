"""Self-contained HTML report for a comparison of two stored runs.

One file, inline CSS, no JavaScript and no network requests (a Content-Security-Policy
meta tag forbids both, so the file is safe to open or attach to a CI run). Every
string that came from a case file, a model or a grader goes through `html.escape`.
Collapsible sections use the native <details> element.

Output differences are word-level: both outputs are split into words and runs of
whitespace, the shared head and tail are trimmed, and the middle is aligned with a
longest-common-subsequence table (Wagner & Fischer style dynamic programming; the
result is a minimal edit script). It costs O(n*m) whatever the content: an earlier
version using `difflib.SequenceMatcher` took minutes on repetitive text. The middle
is capped at MAX_DIFF_TOKENS words per side, and the report says when it was cut.
"""
from __future__ import annotations

import re
import time
from html import escape

from .compare import Comparison
from .graders import JobGrade, job_passed
from .runner import RunResult
from .store import RunSummary

MAX_DIFF_TOKENS = 1_500  # per side, after trimming the common head and tail

_CSS = """
body{font:15px/1.5 system-ui,sans-serif;margin:0 auto;max-width:60rem;padding:1rem;color:#1b1f23;background:#fff}
h1{font-size:1.4rem}h2{font-size:1.15rem;margin-top:2rem}
.summary{display:flex;gap:1rem;flex-wrap:wrap}
.card{border:1px solid #d0d7de;border-radius:6px;padding:.5rem 1rem}
.card b{display:block;font-size:1.4rem}
details{border:1px solid #d0d7de;border-radius:6px;margin:.5rem 0;padding:.3rem .8rem}
summary{cursor:pointer;font-weight:600}
.improved{border-left:4px solid #1a7f37}.regressed{border-left:4px solid #cf222e}.unchanged{border-left:4px solid #8c959f}
pre{white-space:pre-wrap;word-break:break-word;background:#f6f8fa;padding:.5rem;border-radius:4px;margin:.3rem 0}
ins{background:#aceebb;text-decoration:none}del{background:#ffcecb}
.fail{color:#cf222e}.pass{color:#1a7f37}.muted{color:#57606a}
@media (prefers-color-scheme:dark){
body{color:#e6edf3;background:#0d1117}.card,details{border-color:#30363d}pre{background:#161b22}
ins{background:#1a4d2a}del{background:#5c1d22}.muted{color:#8b949e}.fail{color:#ff7b72}.pass{color:#56d364}}
"""

_TOKEN = re.compile(r"\s+|\S+")


def _lcs_ops(a: list[str], b: list[str]) -> list[tuple[str, str]]:
    """Minimal edit script via the classic longest-common-subsequence table.

    O(len(a) * len(b)) time and memory regardless of content, which is why the
    inputs are capped. Returns ("=" | "-" | "+", token) pairs.
    """
    n, m = len(a), len(b)
    table = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        row, below = table[i], table[i + 1]
        for j in range(m - 1, -1, -1):
            row[j] = below[j + 1] + 1 if a[i] == b[j] else max(below[j], row[j + 1])
    ops, i, j = [], 0, 0
    while i < n and j < m:
        if a[i] == b[j]:
            ops.append(("=", a[i])); i += 1; j += 1
        elif table[i + 1][j] >= table[i][j + 1]:
            ops.append(("-", a[i])); i += 1
        else:
            ops.append(("+", b[j])); j += 1
    ops += [("-", t) for t in a[i:]] + [("+", t) for t in b[j:]]
    return ops


def diff_html(a: str, b: str) -> str:
    """Word-level diff of two strings as escaped HTML with <del> and <ins>."""
    note = ""
    ta, tb = _TOKEN.findall(a), _TOKEN.findall(b)
    # Strip the shared head and tail first: typical outputs differ in the middle.
    head = 0
    while head < min(len(ta), len(tb)) and ta[head] == tb[head]:
        head += 1
    tail = 0
    while tail < min(len(ta), len(tb)) - head and ta[-1 - tail] == tb[-1 - tail]:
        tail += 1
    mid_a, mid_b = ta[head:len(ta) - tail], tb[head:len(tb) - tail]
    if len(mid_a) > MAX_DIFF_TOKENS or len(mid_b) > MAX_DIFF_TOKENS:
        mid_a, mid_b = mid_a[:MAX_DIFF_TOKENS], mid_b[:MAX_DIFF_TOKENS]
        note = (f'<span class="muted"> [the changed region is longer than {MAX_DIFF_TOKENS} tokens (words and spaces); '
                "only its start is compared, then the unchanged tail]</span>")
    out: list[str] = [escape("".join(ta[:head]))]
    run_kind, run = "=", []

    def flush():
        text = escape("".join(run))
        out.append(text if run_kind == "=" else f"<{'del' if run_kind == '-' else 'ins'}>{text}</{'del' if run_kind == '-' else 'ins'}>")
    for kind, tok in _lcs_ops(mid_a, mid_b):
        if kind != run_kind and run:
            flush(); run = []
        run_kind = kind
        run.append(tok)
    if run:
        flush()
    out.append(escape("".join(ta[len(ta) - tail:] if tail else [])))
    return "".join(out) + note


def _grade_lines(grades: list[JobGrade], r: RunResult | None) -> str:
    if r is None:
        return '<div class="muted">not run</div>'
    mine = [g for g in grades if g.case_id == r.case_id and g.repeat == r.repeat]
    bits = []
    if not r.ok:
        bits.append(f'<div class="fail">error: {escape(str(r.error))}</div>')
    for g in mine:
        cls = "pass" if g.passed else "fail"
        bits.append(f'<div class="{cls}">{"pass" if g.passed else "FAIL"} [{escape(g.type)}] {escape(g.detail)}</div>')
    return "".join(bits)


def _repeat_block(case_id: str, repeat: int, ra: RunResult | None, rb: RunResult | None,
                  ga: list[JobGrade], gb: list[JobGrade]) -> str:
    def verdict(r, g):
        if r is None:
            return "missing"
        return "pass" if r.ok and job_passed(g, r.case_id, r.repeat) else "FAIL"
    head = f"repeat {repeat}: {verdict(ra, ga)} &rarr; {verdict(rb, gb)}"
    oa = (ra.output or "") if ra else ""
    ob = (rb.output or "") if rb else ""
    body = ""
    if oa == ob:
        body = f'<div class="muted">output identical</div><pre>{escape(ob)}</pre>'
    else:
        body = f'<div class="muted">output, run A to run B</div><pre>{diff_html(oa, ob)}</pre>'
    return (f'<div><b>{head}</b>{body}'
            f'<div class="muted">run A checks</div>{_grade_lines(ga, ra)}'
            f'<div class="muted">run B checks</div>{_grade_lines(gb, rb)}</div>')


def render_report(a: RunSummary, b: RunSummary, cmp: Comparison,
                  results_a: list[RunResult], results_b: list[RunResult],
                  grades_a: list[JobGrade], grades_b: list[JobGrade]) -> str:
    by_a = {(r.case_id, r.repeat): r for r in results_a}
    by_b = {(r.case_id, r.repeat): r for r in results_b}

    def when(s: RunSummary) -> str:
        return time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(s.started_at))

    sig = "excludes" if cmp.significant else "includes"
    parts = [
        "<!doctype html><html lang=en><head><meta charset=utf-8>",
        "<meta http-equiv=Content-Security-Policy content=\"default-src 'none'; style-src 'unsafe-inline'\">",
        "<meta name=viewport content=\"width=device-width,initial-scale=1\">",
        f"<title>promptcheck: run {a.id} vs run {b.id}</title><style>{_CSS}</style></head><body>",
        f"<h1>{escape(a.suite)}: run {a.id} vs run {b.id}</h1>",
        f'<p class="muted">A: run {a.id}, {escape(a.model)}, {when(a)}. B: run {b.id}, {escape(b.model)}, {when(b)}.</p>',
        '<div class="summary">',
        f'<div class="card"><b>{cmp.count("improved")}</b>improved</div>',
        f'<div class="card"><b>{cmp.count("regressed")}</b>regressed</div>',
        f'<div class="card"><b>{cmp.count("unchanged")}</b>unchanged</div>',
        f'<div class="card"><b>{cmp.mean_delta:+.3f}</b>mean change in pass rate</div></div>',
        f"<p>{cmp.confidence:.0%} bootstrap interval [{cmp.ci_low:+.3f}, {cmp.ci_high:+.3f}] "
        f"({sig} zero), over {len(cmp.cases)} paired cases. Per-case labels are raw differences without a "
        "significance test; the interval is where noise is accounted for.</p>",
    ]
    for status, open_ in (("regressed", True), ("improved", True), ("unchanged", False)):
        rows = [c for c in cmp.cases if c.status == status]
        if not rows:
            continue
        parts.append(f"<h2>{status.capitalize()} ({len(rows)})</h2>")
        for c in rows:
            repeats = sorted({k[1] for k in by_a if k[0] == c.case_id} | {k[1] for k in by_b if k[0] == c.case_id})
            inner = "".join(_repeat_block(c.case_id, n, by_a.get((c.case_id, n)), by_b.get((c.case_id, n)),
                                          grades_a, grades_b) for n in repeats)
            parts.append(f'<details class="{status}"{" open" if open_ else ""}><summary>{escape(c.case_id)} '
                         f"({c.before:.2f} &rarr; {c.after:.2f})</summary>{inner}</details>")
    for name, ids in (("Only in run A", cmp.only_in_a), ("Only in run B", cmp.only_in_b)):
        if ids:
            parts.append(f"<h2>{name} (not compared)</h2><p>{', '.join(escape(i) for i in ids)}</p>")
    parts.append("</body></html>")
    return "".join(parts)


def _md_escape(text: str) -> str:
    """The suite name comes from the case file, so neutralise HTML and Markdown syntax."""
    return re.sub(r"([\\`*_{}\[\]()#+!|~>-])", r"\\\1", escape(text))


def render_markdown(a: RunSummary, b: RunSummary, cmp: Comparison, fail_below: float | None = None,
                    limit: int = 20) -> str:
    """Short GitHub-flavoured summary for a job summary or PR comment. Case ids are
    restricted to a safe alphabet by the case-file validator; the suite name is escaped."""
    lines = [f"### promptcheck: {_md_escape(a.suite)}", "",
             f"Baseline run {a.id} vs this change, run {b.id} ({len(cmp.cases)} paired cases).", "",
             "| improved | regressed | unchanged | mean change in pass rate | "
             f"{cmp.confidence:.0%} interval |", "|---|---|---|---|---|",
             f"| {cmp.count('improved')} | {cmp.count('regressed')} | {cmp.count('unchanged')} | "
             f"{cmp.mean_delta:+.3f} | [{cmp.ci_low:+.3f}, {cmp.ci_high:+.3f}] |", ""]
    if fail_below is not None:
        bad = cmp.ci_high < -fail_below
        lines += [f"**{'Regression' if bad else 'No regression'}**: "
                  f"the check fails when the whole interval is below -{fail_below}.", ""]
    for status in ("regressed", "improved"):
        rows = [c for c in cmp.cases if c.status == status]
        if rows:
            lines.append(f"{status.capitalize()}: " + ", ".join(
                f"`{c.case_id}` ({c.before:.2f} -> {c.after:.2f})" for c in rows[:limit])
                + (f" and {len(rows) - limit} more" if len(rows) > limit else ""))
            lines.append("")
    return "\n".join(lines)
