# Charts from results/summary.json. Usage: .venv/bin/python charts.py <results_dir>
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = sys.argv[1]
S = json.load(open(f"{R}/summary.json"))["results"]

ORDER = [
    ("tesseract", "Tesseract 5", "#8c8c8c"),
    ("xiaomi", "Xiaomi-OCR-0", "#e8710a"),
    ("minicpm", "MiniCPM-OCR 1.0", "#1a73e8"),
    ("granite", "Granite Docling 0.5B", "#0b3d91"),
]
ORDER = [o for o in ORDER if o[0] in S]

fig, ax = plt.subplots(figsize=(8.2, 5.2))
for key, label, color in ORDER:
    d = S[key]["all"]
    ax.scatter(d["pages_per_s"], d["one_minus_ned_mean"] * 100, s=80, color=color, zorder=3, label=label)
    ax.scatter(d["pages_per_s"], d["word_f1_mean"] * 100, s=50, color=color, marker="D", zorder=3)
    ax.annotate(label, (d["pages_per_s"], d["one_minus_ned_mean"] * 100),
                textcoords="offset points", xytext=(8, 6), fontsize=8, color=color)
ax.scatter([], [], s=80, color="#333", label="1-NED (official mean)")
ax.scatter([], [], s=50, color="#333", marker="D", label="Word-bag F1 (official mean)")
ax.set_xscale("log")
ax.set_xlabel("Pages per second (successful pages only; log scale)")
ax.set_ylabel("Official mean score × 100")
ax.set_ylim(0, 105)
ax.set_title("Quality vs speed on 60 English OmniDocBench pages (Kaggle T4)")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8, loc="lower right")
fig.text(0.01, 0.01,
         "Simplified text-only metric, not the official OmniDocBench score. Xiaomi official quality includes 4 OOM pages as 0; "
         "its pages/s uses the other 56 pages. Tesseract 1-NED is lifted by one empty-GT note page (empty vs empty).",
         fontsize=7, color="#555")
plt.tight_layout(rect=(0, 0.06, 1, 1))
plt.savefig(f"{R}/pareto.png", dpi=150)
print("saved pareto")

SOURCES = ["PPT2PDF", "academic_literature", "book", "colorful_textbook", "exam_paper",
           "magazine", "newspaper", "note", "research_report"]
fig, ax = plt.subplots(figsize=(11.5, 4.8))
w = 0.8 / max(len(ORDER), 1)
for i, (key, label, color) in enumerate(ORDER):
    ys, ns = [], []
    for src in SOURCES:
        d = S[key].get(src, {})
        ys.append((d.get("one_minus_ned_mean") or 0) * 100)
        ns.append(d.get("n", 0))
    xs = [j + (i - (len(ORDER) - 1) / 2) * w for j in range(len(SOURCES))]
    ax.bar(xs, ys, w, label=label, color=color)
ax.set_xticks(range(len(SOURCES)))
ax.set_xticklabels([f"{s}\n(n={S[ORDER[0][0]][s]['n']})" for s in SOURCES], fontsize=8)
ax.set_ylim(0, 105)
ax.set_ylabel("Official mean 1-NED × 100")
ax.set_title("Text-only 1-NED by page type")
ax.legend(fontsize=8, loc="lower left")
ax.grid(axis="y", alpha=0.3)
fig.text(0.01, 0.01,
         "The note page has no text-only ground-truth blocks in this harness, so models that emitted any words score 0 and "
         "Tesseract (empty output) scores 1.0. Magazine and exam 1-NED for Xiaomi include OOM pages as 0.",
         fontsize=7, color="#555")
plt.tight_layout(rect=(0, 0.08, 1, 1))
plt.savefig(f"{R}/quality_by_source.png", dpi=150)
print("saved by-source")
