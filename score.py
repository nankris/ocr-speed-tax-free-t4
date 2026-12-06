# Simplified text-only score (NOT the official OmniDocBench metric).
# Usage: .venv/bin/python score.py <kout_dir> <results_dir>
# Both GT and prediction: drop tables, display + inline math, markup; lowercase; keep [a-z0-9] words.
# Page score = 1 - normalized Levenshtein distance on the joined word string (reading order matters),
# plus order-free word-bag precision / recall / F1.
import json, re, sys, os, glob, csv, collections, statistics as st
from rapidfuzz.distance import Levenshtein

K, R = sys.argv[1], sys.argv[2]
os.makedirs(R, exist_ok=True)
here = os.path.dirname(os.path.abspath(__file__))
pages = {p["image_path"]: p for p in json.load(open(f"{here}/pages.json"))}


def clean(t):
    t = t or ""
    t = re.sub(r"<table.*?</table>", " ", t, flags=re.S | re.I)
    t = re.sub(r"<otsl>.*?</otsl>", " ", t, flags=re.S | re.I)
    t = "\n".join(l for l in t.split("\n") if not re.search(r"<(fcel|ecel|lcel|ucel|xcel|nl|ched|rhed|srow)>", l)
                  and not l.strip().startswith("|"))
    t = re.sub(r"\$\$.*?\$\$|\\\[.*?\\\]|\\begin\{(equation|align)\*?\}.*?\\end\{\1\*?\}", " ", t, flags=re.S)
    t = re.sub(r"\\\(.*?\\\)|\$[^$\n]*\$", " ", t)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", t)
    t = re.sub(r"<[^>]{1,80}>", " ", t)  # leftover tags (html, doclang)
    t = t.lower()
    return re.findall(r"[a-z0-9]+", t)


def score(pred, gt):
    pw, gw = clean(pred), clean(gt)
    a, b = " ".join(pw), " ".join(gw)
    ned = Levenshtein.normalized_distance(a, b) if (a or b) else 0.0
    pc, gc = collections.Counter(pw), collections.Counter(gw)
    inter = sum((pc & gc).values())
    p = inter / max(1, sum(pc.values())); r = inter / max(1, sum(gc.values()))
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"one_minus_ned": 1 - ned, "word_precision": p, "word_recall": r, "word_f1": f,
            "gt_words": len(gw), "pred_words": len(pw)}


rows = []
for fpath in sorted(glob.glob(f"{K}/raw_*.jsonl")):
    for l in open(fpath):
        x = json.loads(l)
        pg = pages[x["id"]]
        text = x.get("markdown") or x.get("text") or ""
        row = {"model": x["model"], "page": x["id"], "data_source": pg["data_source"], "sec_total": x.get("sec_total"),
               "sec_generate": x.get("sec_generate"), "new_tokens": x.get("new_tokens"), "tok_per_s": x.get("tok_per_s"),
               "peak_vram_gib": x.get("peak_vram_gib"), "timeout": bool(x.get("timeout")),
               "hit_max_new": bool(x.get("hit_max_new")), "error": x.get("error"),
               "fine_route": x.get("fine_route"), "md_error": x.get("md_error")}
        row.update(score(text, pg["gt_text"]))
        rows.append(row)
if not rows:
    raise SystemExit(f"No raw_*.jsonl records found in {K}")
with open(f"{R}/per_page.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


from aggregate import agg

summary = {}
for m in sorted({r["model"] for r in rows}):
    rs = [r for r in rows if r["model"] == m]
    summary[m] = {"all": agg(rs)}
    for ds in sorted({r["data_source"] for r in rs}):
        summary[m][ds] = agg([r for r in rs if r["data_source"] == ds])
info = json.load(open(f"{K}/run_info.json")) if os.path.exists(f"{K}/run_info.json") else {}
json.dump({"metric_note": "text-only 1-NED and word-bag F1 vs OmniDocBench GT text blocks; NOT the official OmniDocBench score",
           "run_info": info, "results": summary}, open(f"{R}/summary.json", "w"), indent=1)
print(json.dumps({m: v["all"] for m, v in summary.items()}, indent=1))
