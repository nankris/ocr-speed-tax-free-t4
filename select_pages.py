# Picks a fixed seed-0 subset of English OmniDocBench pages, round-robin across data_source, and builds
# the text-only GT string per page (text-like blocks in reading order; formulas/tables/figures/headers excluded).
import json, random, collections, sys
N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
d = json.load(open("OmniDocBench.json"))
en = [x for x in d if x["page_info"]["page_attribute"].get("language") == "english"]
TEXT_CATS = {"text_block", "title", "figure_caption", "table_caption", "reference", "list_group",
             "page_footnote", "table_footnote", "figure_footnote", "code_txt", "code_txt_caption", "equation_caption"}
by = collections.defaultdict(list)
for x in sorted(en, key=lambda x: x["page_info"]["image_path"]):
    by[x["page_info"]["page_attribute"]["data_source"]].append(x)
rng = random.Random(0)
for k in sorted(by):
    rng.shuffle(by[k])
if N < 1 or N > len(en):
    raise SystemExit(f"Requested {N} pages; available English pages: {len(en)}")
pick, i = [], 0
srcs = sorted(by)
while len(pick) < N:
    for k in srcs:
        if i < len(by[k]) and len(pick) < N:
            pick.append(by[k][i])
    i += 1
out = []
for x in pick:
    blocks = [b for b in x["layout_dets"] if b["category_type"] in TEXT_CATS and not b.get("ignore") and b.get("text")]
    blocks.sort(key=lambda b: (b.get("order") is None, b.get("order") or 0))
    out.append({"image_path": x["page_info"]["image_path"], "data_source": x["page_info"]["page_attribute"]["data_source"],
                "layout": x["page_info"]["page_attribute"].get("layout"), "gt_text": "\n".join(b["text"] for b in blocks),
                "n_text_blocks": len(blocks)})
json.dump(out, open("pages.json", "w"), indent=1, ensure_ascii=False)
print(len(out), collections.Counter(o["data_source"] for o in out), sum(len(o["gt_text"]) for o in out) / len(out))
