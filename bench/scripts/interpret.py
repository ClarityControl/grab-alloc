#!/usr/bin/env python3
"""Summarize GRAB/LLFree benchmark CSVs and build a standalone HTML report."""

from __future__ import annotations

import argparse
import csv
import html
import json
import statistics
from collections import defaultdict
from pathlib import Path

WORKLOADS = (
    "bulk",
    "repeat",
    "rand",
    "claim_pressure",
    "steal_pressure",
    "fragmentation",
    "needle",
    "churn",
)
REQUIRED = {"alloc", "x", "order", "iteration", "memory", "get_avg", "put_avg"}
CHURN_REQUIRED = {
    "alloc", "profile", "threads", "live_pct", "iteration", "memory_gib",
    "live_pages", "fails", "churn_ns", "free_pages", "free_regions",
    "ideal_regions", "free_o6", "ideal_o6", "touched_regions", "probe9_ok",
    "probe6_ok", "probe9_late", "probe6_late", "rel_free_regions", "rel_ideal_regions",
}
PAGES_PER_REGION = 512


def churn_ratio(a: float, b: float) -> float:
    return a / b if b else float("nan")


def derive_churn(raw: dict, source: str) -> dict:
    live = int(raw["live_pages"])
    total = int(float(raw["memory_gib"]) * 1024 * 1024 * 1024 / 4096)
    free_pages = int(raw["free_pages"])
    free_regions = int(raw["free_regions"])
    return {
        "profile": raw["profile"], "threads": int(raw["threads"]),
        "live_target_pct": int(raw["live_pct"]), "allocator": raw["alloc"],
        "iteration": int(raw["iteration"]), "live_pct": 100 * live / total,
        "preserve9": churn_ratio(free_regions, int(raw["ideal_regions"])),
        "extract9": churn_ratio(int(raw["probe9_ok"]), free_regions),
        "preserve6": churn_ratio(int(raw["free_o6"]), int(raw["ideal_o6"])),
        "extract6": churn_ratio(int(raw["probe6_ok"]), int(raw["free_o6"])),
        "spread": churn_ratio(int(raw["touched_regions"]), -(-live // PAGES_PER_REGION)),
        "unusable9": 1 - churn_ratio(free_regions * PAGES_PER_REGION, free_pages),
        "recover9": churn_ratio(int(raw["rel_free_regions"]), int(raw["rel_ideal_regions"])),
        "late9": int(raw["probe9_late"]),
        "late6": int(raw["probe6_late"]),
        "fails": int(raw["fails"]), "churn_ns": int(raw["churn_ns"]),
        "memory_gib": float(raw["memory_gib"]), "source": source,
    }


def workload_from_name(path: Path) -> str | None:
    for workload in WORKLOADS:
        if path.stem.endswith("_" + workload) or path.stem == workload:
            return workload
    return None


def read_results(input_dir: Path) -> tuple[list[dict], list[dict], list[str]]:
    rows: list[dict] = []
    churn_rows: list[dict] = []
    warnings: list[str] = []
    files = sorted(input_dir.rglob("*.csv"))
    if not files:
        raise SystemExit(f"No CSV files found under {input_dir}")

    for path in files:
        workload = workload_from_name(path)
        if workload is None:
            warnings.append(f"Skipped {path}: filename does not end in a known workload name")
            continue
        try:
            with path.open(newline="", encoding="utf-8-sig") as stream:
                reader = csv.DictReader(stream)
                is_churn = workload == "churn"
                required = CHURN_REQUIRED if is_churn else REQUIRED
                if not reader.fieldnames or not required.issubset(reader.fieldnames):
                    warnings.append(f"Skipped {path}: required {'churn' if is_churn else 'benchmark'} columns are missing")
                    continue
                for line, raw in enumerate(reader, start=2):
                    try:
                        workload = (raw.get("workload") or workload_from_name(path))
                        if workload is None:
                            warnings.append(f"Skipped {path}:{line}: workload is missing")
                            continue
                        if workload == "churn":
                            churn_rows.append(derive_churn(raw, path.name))
                            continue
                        rows.append(
                            {
                                "workload": workload,
                                "allocator": raw["alloc"],
                                "threads": int(raw["x"]),
                                "order": int(raw["order"]),
                                "iteration": int(raw["iteration"]),
                                "memory_gib": float(raw.get("memory") or "nan"),
                                "get_avg": float(raw["get_avg"]),
                                "put_avg": float(raw["put_avg"]),
                                "get_min": float(raw.get("get_min") or "nan"),
                                "get_max": float(raw.get("get_max") or "nan"),
                                "put_min": float(raw.get("put_min") or "nan"),
                                "put_max": float(raw.get("put_max") or "nan"),
                                "total_ms": float(raw.get("total") or "nan"),
                                "allocs_per_worker": int(raw.get("allocs") or 0),
                                "failed_allocs": int(raw.get("failed") or 0),
                                "live_bytes": int(raw.get("live_bytes") or 0),
                                "source": path.name,
                            }
                        )
                    except (TypeError, ValueError, KeyError) as error:
                        warnings.append(f"Skipped {path}:{line}: invalid row ({error})")
        except OSError as error:
            warnings.append(f"Could not read {path}: {error}")

    if not rows and not churn_rows:
        raise SystemExit(f"No valid benchmark rows found under {input_dir}")
    return rows, churn_rows, warnings


def summarize_churn(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    metrics = ("live_pct", "preserve9", "extract9", "preserve6", "extract6", "spread", "unusable9", "recover9", "late9", "late6", "fails", "churn_ns")
    for row in rows:
        grouped[(row["profile"], row["threads"], row["live_target_pct"], row["allocator"])].append(row)
    result = []
    for (profile, threads, live_target_pct, allocator), samples in sorted(grouped.items()):
        item = {"profile": profile, "threads": threads, "live_target_pct": live_target_pct,
                "allocator": allocator, "iterations": len(samples)}
        for metric in metrics:
            # Ratios like extract9 are undefined (nan) when nothing was free. Median over
            # the defined samples, and report "undefined" unless at least half are defined.
            vals = [r[metric] for r in samples if r[metric] == r[metric]]
            item[metric] = statistics.median(vals) if len(vals) * 2 >= len(samples) else float("nan")
        item["memory_gib"] = statistics.median(r["memory_gib"] for r in samples)
        item["source_files"] = ";".join(sorted({r["source"] for r in samples}))
        result.append(item)
    return result


def summarize(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        key = (row["workload"], row["allocator"], row["threads"], row["order"])
        grouped[key].append(row)

    summary = []
    for (workload, allocator, threads, order), samples in sorted(grouped.items()):
        sizes = {r["memory_gib"] for r in samples}
        if len(sizes) > 1:
            print(f"Note: {workload}/{allocator}/{threads}/{order} mixes memory sizes {sorted(sizes)} GiB; use one folder per size")
        summary.append(
            {
                "workload": workload,
                "allocator": allocator,
                "threads": threads,
                "order": order,
                "iterations": len(samples),
                "memory_gib": statistics.median(r["memory_gib"] for r in samples),
                "get_avg_median_ns": statistics.median(r["get_avg"] for r in samples),
                "put_avg_median_ns": statistics.median(r["put_avg"] for r in samples),
                "get_avg_min_ns": min(r["get_avg"] for r in samples),
                "get_avg_max_ns": max(r["get_avg"] for r in samples),
                "put_avg_min_ns": min(r["put_avg"] for r in samples),
                "put_avg_max_ns": max(r["put_avg"] for r in samples),
                "allocs_per_worker": samples[0]["allocs_per_worker"],
                "failed_allocs": int(statistics.median(r["failed_allocs"] for r in samples)),
                "live_bytes": int(statistics.median(r["live_bytes"] for r in samples)),
                "source_files": ";".join(sorted({r["source"] for r in samples})),
            }
        )
    return summary


def write_summary_csv(path: Path, summary: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


def write_html(path: Path, summary: list[dict], churn_summary: list[dict], warnings: list[str], input_dir: Path) -> None:
    workloads = sorted({row["workload"] for row in summary})
    orders = sorted({row["order"] for row in summary})
    data = json.dumps(summary, separators=(",", ":")).replace("</", "<\\/")
    churn_data = json.dumps(churn_summary, separators=(",", ":")).replace("</", "<\\/")
    workload_options = "".join(
        f'<option value="{html.escape(value)}">{html.escape(value)}</option>' for value in workloads
    )
    order_options = "".join(
        f'<option value="{value}">Order {value} ({4 * (1 << value)} KiB)</option>'
        for value in orders
    )
    warning_html = ""
    if warnings:
        warning_html = "<details><summary>Import notes</summary><ul>" + "".join(
            f"<li>{html.escape(message)}</li>" for message in warnings
        ) + "</ul></details>"

    document = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Allocator benchmark report</title>
<style>
:root{color-scheme:light dark;font:15px/1.45 system-ui,sans-serif;--bg:#f5f7fa;--card:#fff;--ink:#17202a;--muted:#5d6d7e;--line:#d5dce3;--accent:#1769aa}
@media(prefers-color-scheme:dark){:root{--bg:#111820;--card:#1b2631;--ink:#edf2f7;--muted:#aab7c4;--line:#3b4b59;--accent:#70b7f0}}
body{margin:0;background:var(--bg);color:var(--ink)}main{max-width:1200px;margin:auto;padding:28px 20px 60px}h1{margin:0 0 4px}h2{font-size:1.15rem;margin:0 0 10px}.sub,.note{color:var(--muted)}.controls{display:flex;gap:14px;flex-wrap:wrap;margin:24px 0}.controls label{display:grid;gap:5px;color:var(--muted)}select{font:inherit;color:var(--ink);background:var(--card);border:1px solid var(--line);padding:8px 12px;border-radius:7px}.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px;margin:14px 0;box-shadow:0 2px 8px #0000000a}svg{width:100%;height:auto;min-height:300px}.legend{display:flex;gap:16px;flex-wrap:wrap;color:var(--muted);margin:8px 0 0}.legend span{white-space:nowrap}.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:8px 9px;border-bottom:1px solid var(--line);white-space:nowrap}th{color:var(--muted);font-weight:600;position:sticky;top:0;background:var(--card)}th:first-child,td:first-child{text-align:left} .table-wrap{overflow:auto;max-height:520px}details{margin:14px 0;color:var(--muted)}
</style></head><body><main>
<h1>Allocator benchmark report</h1><div class="sub">Input: INPUT_PATH · generated from benchmark CSV files</div>
<p class="note">Points show the median of <code>get_avg</code>/<code>put_avg</code> across measured iterations (nanoseconds per operation). Table ranges show the low-to-high iteration averages. Source CSV min/max columns are worker timing bounds within a run; neither range is a confidence interval.</p>
<div class="controls"><label>Workload<select id="workload">WORKLOAD_OPTIONS</select></label><label>Allocation order<select id="order">ORDER_OPTIONS</select></label><label>Metric<select id="metric"><option value="get_avg_median_ns">Get latency</option><option value="put_avg_median_ns">Put latency</option></select></label></div>
<section class="card" id="latency-chart-card"><h2 id="chart-title"></h2><svg id="chart" viewBox="0 0 900 430" role="img" aria-label="Latency by thread count"></svg><div id="legend" class="legend"></div></section>
<section class="card" id="latency-table-card"><h2>Selected case summary</h2><p id="parity-warning" class="note"></p><div class="table-wrap"><table><thead><tr><th>Allocator</th><th>Threads</th><th>Order</th><th>Memory (GiB)</th><th>Iterations</th><th>Get median (ns/op)</th><th>Get run range</th><th>Put median (ns/op)</th><th>Put run range</th><th>Successful allocs</th><th>Failed allocs</th><th>Live bytes</th></tr></thead><tbody id="table"></tbody></table></div></section>
<section class="card" id="churn-card"><h2>Churn fragmentation and recovery</h2><p class="note">Medians by profile, thread count, target live fraction, and allocator. Preserve measures how much large-block capacity remains; extract measures whether free space can be allocated at that order. Late counts are blocks found only after an initial allocation failed, so they indicate cases needing a retry. Higher preserve/extract/recover and lower spread/unusable/late/fails are better. Churn latency is nanoseconds per churn call, including harness overhead.</p><div class="table-wrap"><table><thead><tr><th>Profile</th><th>Threads</th><th>Target live</th><th>Allocator</th><th>n</th><th>Achieved live</th><th>Preserve order 9</th><th>Extract order 9</th><th>Preserve order 6</th><th>Extract order 6</th><th>Spread</th><th>Unusable for order 9</th><th>Recovery order 9</th><th>Late order 9</th><th>Late order 6</th><th>Fails</th><th>Churn ns/call</th></tr></thead><tbody id="churn-table"></tbody></table></div></section>
WARNINGS
<p class="sub">Summary values are medians over the rows found for each workload, allocator, thread count, and order. Run more iterations for a more stable comparison.</p>
</main><script>
const DATA=DATA_JSON;
const CHURN=CHURN_JSON;
const COLORS=["#1769aa","#d35400","#16834a","#8e44ad","#c0392b","#117a8b","#7d6608"];
const $=id=>document.getElementById(id);
const fmt=n=>Number.isFinite(n)?new Intl.NumberFormat(undefined,{maximumFractionDigits:1}).format(n):"—";
function render(){
 const workload=$("workload").value, order=Number($("order").value), metric=$("metric").value;
 const rows=DATA.filter(r=>r.workload===workload&&r.order===order);
 const threads=[...new Set(rows.map(r=>r.threads))].sort((a,b)=>a-b);
 const allocators=[...new Set(rows.map(r=>r.allocator))].sort();
 $("chart-title").textContent=`${workload} · order ${order} · ${$("metric").selectedOptions[0].text}`;
 const svg=$("chart"), W=900,H=430,L=76,R=24,T=24,B=60, plotW=W-L-R,plotH=H-T-B;
 if(!rows.length){svg.innerHTML="<text x='450' y='200' text-anchor='middle'>No rows for this selection</text>";$("legend").innerHTML="";$("table").innerHTML="";return}
 const maxValue=Math.max(...rows.map(r=>r[metric]),1), top=maxValue*1.12;
 const x=i=>threads.length===1?L+plotW/2:L+i*plotW/(threads.length-1), y=v=>T+plotH-(v/top)*plotH;
 let parts=[];
 for(let i=0;i<=5;i++){const v=top*i/5, yy=y(v);parts.push(`<line x1="${L}" y1="${yy}" x2="${W-R}" y2="${yy}" stroke="var(--line)"/><text x="${L-10}" y="${yy+4}" text-anchor="end" fill="var(--muted)" font-size="12">${fmt(v)}</text>`)}
 threads.forEach((t,i)=>{const xx=x(i);parts.push(`<line x1="${xx}" y1="${T}" x2="${xx}" y2="${T+plotH}" stroke="var(--line)" opacity=".45"/><text x="${xx}" y="${H-28}" text-anchor="middle" fill="var(--muted)" font-size="13">${t}</text>`)});
 parts.push(`<text x="${L+plotW/2}" y="${H-5}" text-anchor="middle" fill="var(--muted)" font-size="13">Worker threads</text>`);
 parts.push(`<text transform="translate(18 ${T+plotH/2}) rotate(-90)" text-anchor="middle" fill="var(--muted)" font-size="13">Nanoseconds per operation</text>`);
 allocators.forEach((name,ai)=>{const color=COLORS[ai%COLORS.length], points=[];threads.forEach((t,i)=>{const row=rows.find(r=>r.allocator===name&&r.threads===t);if(row)points.push({x:x(i),y:y(row[metric]),v:row[metric],t})});if(points.length>1)parts.push(`<polyline fill="none" stroke="${color}" stroke-width="3" points="${points.map(p=>`${p.x},${p.y}`).join(" ")}"/>`);points.forEach(p=>parts.push(`<circle cx="${p.x}" cy="${p.y}" r="5" fill="${color}"><title>${name} · ${p.t} threads: ${fmt(p.v)} ns/op</title></circle>`))});
 svg.innerHTML=parts.join("");
 $("legend").innerHTML=allocators.map((a,i)=>`<span><i class="dot" style="background:${COLORS[i%COLORS.length]}"></i>${a}</span>`).join("");
 const memories=[...new Set(rows.map(r=>r.memory_gib))];
 const parity=memories.length>1?`Memory mismatch: ${memories.map(m=>fmt(m)+" GiB").join(" and ")}.`:"Managed memory sizes match across the selected allocator results.";
 const meaning={claim_pressure:"Workers allocate 90% of capacity; active workers are capped (WORKERS, default 8) so each exceeds its reserved slab (capacity ÷ CPUS) and claims additional regions. This case uses the selected allocation order.",steal_pressure:"The setup fills every region, leaves one free allocation of the selected order per region, then times a second worker allocating those blocks through the steal fallback.",fragmentation:"The setup frees alternating runs shorter than the selected allocation order, then probes that order. Order 0 is a control: free pages remain allocatable; orders 1–6 and 9 should fail probes despite free space. Get latency is averaged across all probes (one per region), so these rows measure repeated unsuccessful-search cost. For order 9, setup and probes use LLFree's huge-frame class.",needle:"The setup fills memory using the target LLFree class, leaves every sixteenth aligned block fully free, and frees only half of every other block. Successful allocations must come from those needles. Failed allocs counts needles missed; get is average successful probe latency, and put is average latency for 256 probes after exhaustion. This workload supports orders 6 and 9 and uses one worker."};
 $("parity-warning").textContent=`${parity} ${meaning[workload]||""}`;
 const ordered=rows.slice().sort((a,b)=>a.threads-b.threads||a.allocator.localeCompare(b.allocator));
 $("table").innerHTML=ordered.map(r=>`<tr><td>${escapeHtml(r.allocator)}</td><td>${r.threads}</td><td>${r.order}</td><td>${fmt(r.memory_gib)}</td><td>${r.iterations}</td><td>${fmt(r.get_avg_median_ns)}</td><td>${fmt(r.get_avg_min_ns)}–${fmt(r.get_avg_max_ns)}</td><td>${fmt(r.put_avg_median_ns)}</td><td>${fmt(r.put_avg_min_ns)}–${fmt(r.put_avg_max_ns)}</td><td>${r.allocs_per_worker}</td><td>${r.failed_allocs}</td><td>${fmt(r.live_bytes)}</td></tr>`).join("");
}
function renderChurn(){
 $("churn-card").hidden=!CHURN.length;
 $("churn-table").innerHTML=CHURN.map(r=>`<tr><td>${escapeHtml(r.profile)}</td><td>${r.threads}</td><td>${r.live_target_pct}%</td><td>${escapeHtml(r.allocator)}</td><td>${r.iterations}</td><td>${fmt(r.live_pct)}%</td><td>${fmt(r.preserve9*100)}%</td><td>${fmt(r.extract9*100)}%</td><td>${fmt(r.preserve6*100)}%</td><td>${fmt(r.extract6*100)}%</td><td>${fmt(r.spread)}</td><td>${fmt(r.unusable9*100)}%</td><td>${fmt(r.recover9*100)}%</td><td>${fmt(r.late9)}</td><td>${fmt(r.late6)}</td><td>${fmt(r.fails)}</td><td>${fmt(r.churn_ns)}</td></tr>`).join("");
 if(!DATA.length){document.querySelector(".controls").hidden=true;$("latency-chart-card").hidden=true;$("latency-table-card").hidden=true}
}
function escapeHtml(s){return String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c]))}
$("workload").addEventListener("change",render);$("order").addEventListener("change",render);$("metric").addEventListener("change",render);if(DATA.length)render();renderChurn();
</script></body></html>'''
    document = (
        document.replace("INPUT_PATH", html.escape(str(input_dir.resolve())))
        .replace("WORKLOAD_OPTIONS", workload_options)
        .replace("ORDER_OPTIONS", order_options)
        .replace("WARNINGS", warning_html)
        .replace("DATA_JSON", data)
        .replace("CHURN_JSON", churn_data)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create an interactive HTML report and iteration-median CSV from allocator benchmark results."
    )
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
        help="directory containing benchmark CSV files (default: this folder's results)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("allocator-benchmark-report.html"),
        help="HTML report path (default: ./allocator-benchmark-report.html)",
    )
    args = parser.parse_args()
    if not args.input.is_dir():
        raise SystemExit(f"Input directory does not exist: {args.input}")
    rows, churn_rows, warnings = read_results(args.input)
    summary = summarize(rows)
    churn_summary = summarize_churn(churn_rows)
    csv_path = args.out.with_suffix(".summary.csv")
    if summary:
        write_summary_csv(csv_path, summary)
        print(f"Summary CSV: {csv_path}")
    churn_csv_path = args.out.with_suffix(".churn.summary.csv")
    if churn_summary:
        write_summary_csv(churn_csv_path, churn_summary)
        print(f"Churn summary CSV: {churn_csv_path}")
    write_html(args.out, summary, churn_summary, warnings, args.input)
    print(f"Read {len(rows)} standard and {len(churn_rows)} churn rows from {args.input}")
    print(f"HTML report: {args.out}")
    for warning in warnings:
        print(f"Note: {warning}")


if __name__ == "__main__":
    main()