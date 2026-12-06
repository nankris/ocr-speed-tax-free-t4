import statistics as st

def agg(rs):
    ok = [r for r in rs if not r["error"]]
    secs = [r["sec_total"] for r in ok]
    out = {"n": len(rs), "errors": len(rs) - len(ok), "timeouts": sum(r["timeout"] for r in rs),
           "hit_max_new": sum(r["hit_max_new"] for r in rs),
           # failed pages count as 0 quality
           "one_minus_ned_mean": round(st.mean([r["one_minus_ned"] if not r["error"] else 0 for r in rs]), 4),
           "word_f1_mean": round(st.mean([r["word_f1"] if not r["error"] else 0 for r in rs]), 4)}
    if secs:
        out.update(sec_per_page_mean=round(st.mean(secs), 3), sec_per_page_median=round(st.median(secs), 3),
                   pages_per_s=round(len(secs) / sum(secs), 4))
    tps = [r["tok_per_s"] for r in ok if r["tok_per_s"]]
    if tps:
        out["tok_per_s_mean"] = round(st.mean(tps), 2)
        out["tok_per_s_pooled"] = round(sum(r["new_tokens"] for r in ok) / sum(r["sec_generate"] for r in ok), 2)
    vr = [r["peak_vram_gib"] for r in ok if r["peak_vram_gib"]]
    if vr:
        out["peak_vram_gib_max"] = round(max(vr), 3)
    return out

