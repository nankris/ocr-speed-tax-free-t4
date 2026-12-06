"""Rebuild summary aggregates from committed per-page scores."""
import csv
import json
import sys
from pathlib import Path
from aggregate import agg

source, destination = map(Path, sys.argv[1:3])
with (source / "per_page.csv").open(newline="") as file:
    rows = list(csv.DictReader(file))
for row in rows:
    for key in ("sec_total", "sec_generate", "new_tokens", "tok_per_s", "peak_vram_gib", "one_minus_ned", "word_f1"):
        row[key] = float(row[key]) if row[key] else None
    for key in ("timeout", "hit_max_new"):
        row[key] = row[key] == "True"
summary = {}
for model in sorted({row["model"] for row in rows}):
    subset = [row for row in rows if row["model"] == model]
    summary[model] = {"all": agg(subset)}
    for source_name in sorted({row["data_source"] for row in subset}):
        summary[model][source_name] = agg([row for row in subset if row["data_source"] == source_name])
info = json.loads((source / "run_info.json").read_text())
result = {"metric_note": "text-only 1-NED and word-bag F1 vs OmniDocBench GT text blocks; NOT the official OmniDocBench score", "run_info": info, "results": summary}
destination.mkdir(parents=True, exist_ok=True)
(destination / "summary.json").write_text(json.dumps(result, indent=1) + "\n")
