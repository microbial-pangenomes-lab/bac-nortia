"""Aggregate $BENCH_WORK/results/**.jsonl into $BENCH_WORK/REPORT.md.

A check is a BUG only when its BUG outcome repeats in >= 2 tier/seed contexts or triage.json confirms it;
a single BUG outcome is listed as an unconfirmed candidate.
triage.json: {"PROBE:check": {"status": "BUG|WEAK|NOTE|OK", "note": "..."}}
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import TIERS, WORK  # noqa: E402

ORDER = ["BUG", "BUG?", "WEAK", "NOTE", "ERROR", "SKIP", "OK"]
HEAD = {"BUG": "Bugs (confirmed)", "BUG?": "Bug candidates seen once (need triage)", "WEAK": "Weak points",
        "NOTE": "Notes", "ERROR": "Harness errors", "SKIP": "Skipped", "OK": "Passed checks"}


def load():
    findings, measures = defaultdict(list), []
    for p in sorted((WORK / "results").glob("*/*.jsonl")):
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if d.pop("kind") == "finding":
                findings[(d["probe"], d["check"])].append(d)
            else:
                measures.append(d)
    return findings, measures


def verdict(items, override):
    if override:
        return override["status"]
    st = {i["status"] for i in items}
    if "BUG" in st:
        ctxs = {(i["tier"], i["seed"]) for i in items if i["status"] == "BUG"}
        return "BUG" if len(ctxs) >= 2 else "BUG?"
    for s in ("ERROR", "WEAK", "NOTE", "OK", "SKIP"):
        if s in st:
            return s
    return "OK"


def fmt_ev(ev, limit=900):
    s = json.dumps(ev, default=str)
    return s if len(s) <= limit else s[:limit] + " …"


def tier_features():
    out = {}
    for t in TIERS:
        p = WORK / "data" / t / "tier.json"
        if p.exists():
            out[t] = json.loads(p.read_text())["n_rows"]
    return out


def scaling(measures):
    """Per timing measure: values by tier, exponent vs pattern count between the two largest tiers, projection."""
    feats = tier_features()
    table = defaultdict(dict)
    for m in measures:
        if m["unit"] == "s" and m["tier"] in feats and m["tier"] != "smoke":
            key = f"{m['probe']} {m['name']}"
            if m["value"] is not None:
                table[key][m["tier"]] = m["value"]
            elif m["extra"].get("timed_out"):
                table[key][m["tier"]] = f">{m['extra'].get('limit_s', 0) / 3600:.0f}h"
    rows = []
    full_f = feats.get("full")
    for key, vals in sorted(table.items()):
        num = [(feats[t], v) for t, v in vals.items() if isinstance(v, (int, float)) and v > 1]
        num.sort()
        exp = proj = None
        if len(num) >= 2:
            (f1, t1), (f2, t2) = num[-2], num[-1]
            exp = math.log(t2 / t1) / math.log(f2 / f1) if f2 != f1 else None
            if exp is not None and full_f and "full" not in vals:
                proj = t2 * (full_f / f2) ** max(exp, 0)
        rows.append((key, vals, exp, proj))
    return rows


def human(s):
    if not isinstance(s, (int, float)):
        return str(s)
    return f"{s:.1f}s" if s < 120 else (f"{s / 60:.1f}m" if s < 7200 else f"{s / 3600:.1f}h")


def main():
    findings, measures = load()
    triage_p = WORK / "triage.json"
    triage = json.loads(triage_p.read_text()) if triage_p.exists() else {}
    groups = defaultdict(list)
    for key, items in findings.items():
        v = verdict(items, triage.get(f"{key[0]}:{key[1]}"))
        groups[v].append((key, items))
    lines = ["# bac-nortia benchmark report", "",
             f"Work dir: `{WORK}`. Tiers (patterns): " +
             ", ".join(f"{t}={n:,}" for t, n in tier_features().items()), "",
             "| verdict | checks |", "|---|---|"]
    lines += [f"| {HEAD[s]} | {len(groups[s])} |" for s in ORDER if groups[s]]
    for s in ORDER:
        if not groups[s] or s == "OK":
            continue
        lines += ["", f"## {HEAD[s]}", ""]
        for (probe, check), items in sorted(groups[s]):
            worst = sorted(items, key=lambda i: ORDER.index(i["status"]) if i["status"] in ORDER else 9)[0]
            ctxs = sorted({f"{i['tier']}" + (f"/seed{i['seed']}" if i["seed"] is not None else "") for i in items
                           if i["status"] == worst["status"]})
            lines.append(f"### {probe} · {check}: {worst['title']}")
            lines.append(f"- seen in: {', '.join(ctxs)}")
            t = triage.get(f"{probe}:{check}")
            if t and t.get("note"):
                lines.append(f"- triage: {t['note']}")
            if worst.get("evidence"):
                lines.append(f"- evidence: `{fmt_ev(worst['evidence'])}`")
            if worst.get("repro"):
                lines.append(f"- repro: `{worst['repro']}`")
            lines.append("")
    rows = scaling(measures)
    if rows:
        tiers = [t for t in TIERS if t != "smoke"]
        lines += ["", "## Timings by tier", "", "Exponent = time growth vs pattern count between the two largest "
                  "measured tiers; projection = full-size estimate when the full tier was not measured.", "",
                  "| measure | " + " | ".join(tiers) + " | exponent | projected full |",
                  "|---" * (len(tiers) + 3) + "|"]
        for key, vals, exp, proj in rows:
            cells = [human(vals[t]) if t in vals else "" for t in tiers]
            flag = " ⚠" if (exp and exp > 1.3) or (proj and proj > 48 * 3600) else ""
            e = "" if exp is None else f"{exp:.2f}"
            lines.append(f"| {key} | " + " | ".join(cells) + f" | {e}{flag} | {human(proj) if proj else ''} |")
    other = [m for m in measures if m["unit"] != "s"]
    if other:
        lines += ["", "## Other measurements", "", "| probe | measure | tier | value | extra |", "|---|---|---|---|---|"]
        for m in sorted(other, key=lambda m: (m["probe"], m["name"], TIERS.index(m["tier"]) if m["tier"] in TIERS else 9)):
            v = m["value"]
            lines.append(f"| {m['probe']} | {m['name']} | {m['tier']} | "
                         f"{'' if v is None else (round(v, 3) if isinstance(v, float) else v)} {m['unit']} | "
                         f"{fmt_ev(m['extra'], 160) if m['extra'] else ''} |")
    ok = groups["OK"]
    if ok:
        lines += ["", f"## {HEAD['OK']} ({len(ok)})", ""]
        lines += [f"- {p} · {c}: {items[-1]['title']}" for (p, c), items in sorted(ok)]
    out = WORK / "REPORT.md"
    out.write_text("\n".join(lines) + "\n")
    print(out)


if __name__ == "__main__":
    main()
