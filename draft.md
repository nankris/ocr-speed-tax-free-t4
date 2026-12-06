<!--
Title options:
1. The speed you give up when you run open OCR models on a free T4
2. Open OCR models read well on a free T4, at tens of seconds a page
3. Accurate enough on a T4, and far slower than a 4090 bake-off
-->
# The OCR speed tax on a free T4

*Xiaomi-OCR-0, MiniCPM-OCR 1.0, Granite Docling 0.5B, and Tesseract 5 on 60 English OmniDocBench pages, timed with Hugging Face Transformers on a Kaggle Tesla T4.*

On a free Kaggle T4, the three neural OCR models I tested took roughly 40 to 46 seconds a page. Tesseract 5.3.4 took a mean of 2.933 seconds. How much speed do you give up when you move these open models from a high-end GPU to a free one, and does the quality hold up?

## Why I ran this

[A bake-off on an RTX 4090](https://x.com/atasrb/status/2118048277174358058) reported official OmniDocBench v1.6 numbers on 755 English pages: Xiaomi-OCR-0 at 95.2 and 1.17 pages/s, MiniCPM-OCR 1.0 at 94.9 and 1.97 pages/s. Those figures are the author's, not mine. I wanted the speed tax of the same open models on a free T4, which has no bfloat16 and no FlashAttention 2. I ran them through the Hugging Face Transformers pipeline instead of vLLM.

## Setup

The sample is a fixed 60-page English subset of [OmniDocBench](https://huggingface.co/datasets/opendatalab/OmniDocBench) (opendatalab/OmniDocBench; paper [arXiv:2412.07626](https://arxiv.org/abs/2412.07626)). Pages were drawn with seed 0, round-robin across `data_source`, from the public annotation file: 9 PPT-to-PDF, 9 academic literature, 8 book, 8 colourful textbook, 8 exam paper, 8 magazine, 8 newspaper, 1 handwritten note, and 1 research report. Layouts in the sample are 26 single-column, 11 double-column, 5 three-column, 5 mixed, and 13 other.

This is not the official OmniDocBench score. Official scoring is heavier than I wanted for a speed test, so I used a simplified text-only metric defined in `score.py`. Ground-truth and predictions are stripped of tables, display and inline math, and markup; the remaining text is lowercased to `[a-z0-9]+` words in reading order. The page score is 1 minus the normalized Levenshtein distance on the joined word string, plus an order-free word-bag precision, recall, and F1. Failed pages with a recorded `error` count as 0 quality. Timeouts that still returned text are scored on that text. One note page has no text-only ground-truth blocks in this harness (`n_text_blocks` is 0), a scoring quirk I come back to in the results.

I ran four systems, batch size 1, on GPU 0 of a Kaggle session that had two Tesla T4s (15,360 MiB each, driver 580.178.04). Only one GPU was used, so page times are not shared with a second job. PyTorch was 2.11.0+cu130, Python 3.13.16. Neural models used float16, greedy decoding, at most 4,096 new tokens, and a 120-second generation cap that includes image loading and preprocessing and excludes model load and a short unrecorded warm-up.

- [Xiaomi-OCR-0](https://huggingface.co/xiaomi-research/Xiaomi-OCR-0) (Apache 2.0), Transformers 5.17.0, with the model's document markdown prompt. Load time 27.23 seconds.
- [MiniCPM-OCR-1.0](https://huggingface.co/openbmb/MiniCPM-OCR-1.0) (Apache 2.0), Transformers 5.25.1, prompt `Text Recognition:`. Load time 28.53 seconds.
- [Granite Docling v2 500M](https://huggingface.co/ibm-granite/granite-docling-v2-500m) (Apache 2.0), Transformers 5.25.1, prompt `<doclang>`. After generation, DocLang was converted to markdown with `docling-core` outside the timed region; 58 of 60 pages converted, and the scorer uses that markdown when it is present. The model's fine-route flag was true on 22 pages and false on 38. Load time 19.54 seconds.
- Tesseract 5.3.4 (Apache 2.0), English data, page-segmentation mode 3, run on CPU before the GPU models.

The OmniDocBench dataset README says the collection is for research purposes only and not for commercial use. The source PDFs were gathered from public channels, and this 60-page sample includes newspaper and magazine pages. I do not redistribute images, ground-truth text, or raw model transcripts in the public repository.

The whole session took 133.24 minutes of wall-clock time (`wall_min` 133.2438693523407 in `results/run_info.json`). Xiaomi, MiniCPM, and Granite took 44.78, 41.22, and 40.82 minutes of wall time respectively, including their loads.

## Results

Official harness scores on all 60 pages. Pages per second and mean page time for Xiaomi use the 56 pages that did not raise an error. Quality for those four failed pages is counted as 0.

| System | 1-NED | Word F1 | Mean s/page | Median s/page | Pages/s | Timeouts | Errors | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tesseract 5.3.4 | 0.7289 | 0.7476 | 2.933 | 1.776 | 0.3409 | 0 | 0 | n/a |
| Xiaomi-OCR-0 | 0.8453 | 0.8588 | 45.663 | 35.801 | 0.0219 | 3 | 4 | 9.334 |
| MiniCPM-OCR 1.0 | 0.7590 | 0.8302 | 40.589 | 36.368 | 0.0246 | 1 | 0 | 3.810 |
| Granite Docling 0.5B | 0.8587 | 0.9033 | 40.360 | 37.743 | 0.0248 | 2 | 0 | 11.752 |

![Quality versus pages per second](results/pareto.png)

On this simplified metric, Granite has the highest official 1-NED (0.8587) and word F1 (0.9033). Xiaomi is close (0.8453 / 0.8588) despite four out-of-memory failures counted as zeros. MiniCPM beats Tesseract on quality and runs in the same speed band as the other neural models. The three neural OCR models sit in a tight speed band of about 0.022 to 0.025 pages/s, or roughly 40 to 46 seconds a page. Tesseract is in a different band at 0.3409 pages/s. It is about 14 times faster than Granite on this hardware (0.3409 vs 0.0248 pages/s) and trails on quality. Granite has the highest peak VRAM (11.752 GiB). Xiaomi's peak allocated VRAM on the pages that fitted was 9.334 GiB.

### How slow is the T4?

The 4090 bake-off's official OmniDocBench scores are not comparable to these 1-NED numbers, but the speeds can still be compared. The author reported 1.17 pages/s for Xiaomi and 1.97 pages/s for MiniCPM on an RTX 4090, versus 0.0219 and 0.0246 pages/s here with Transformers on a T4. That is roughly a 50-fold to 80-fold drop. This run used no vLLM, no FlashAttention 2, and float16 on a T4.

### Failures and timeouts

Xiaomi hit CUDA out-of-memory on 4 of 60 pages (two magazines, one exam paper, one newspaper) and timed out on 3 other pages, including a newspaper, an academic-literature page, and the research-report page. The official 1-NED of 0.8453 includes the four OOM pages as 0; the mean on the other 56 pages is 0.9057 1-NED and 0.9201 word F1 (inspection only, not an official metric). Official Xiaomi page time (mean 45.663 s, median 35.801 s, min 1.614 s, max 120.048 s, total 2,557.133 s) is computed on those 56 pages and includes the three timeouts. Peak allocated VRAM on successful Xiaomi pages was 9.334 GiB.

MiniCPM had 0 errors and 1 timeout (a newspaper page). Granite had 0 errors and 2 timeouts, both newspapers; both also failed DocLang-to-markdown conversion, so the official score used the raw DocLang string. Timeout pages were scored on the partial text and not zeroed. Their official 1-NED values were 0.9138, 0.1796, and 0.0058 for the three Xiaomi timeouts, 0.2385 for the MiniCPM timeout, and 0.5135 and 0.0917 for the two Granite timeouts.

Tesseract's 60 page times sum to 176.009 seconds (min 0.248 s, max 15.435 s). For the neural models, the official mean token rates were 20.06 tokens/s for Xiaomi (mean 988.9 new tokens on the 56 scored-for-time pages), 19.29 for MiniCPM (mean 840.8 new tokens), and 26.41 for Granite (mean 1,041.0 new tokens).

### Quality by page type

![Text-only 1-NED by page type](results/quality_by_source.png)

Exam papers and academic literature go well for Granite (0.9950 and 0.9741 official 1-NED, n=8 and n=9). Xiaomi leads on PPT-to-PDF (0.9640, n=9). Newspapers are harder, and MiniCPM's newspaper 1-NED is 0.4218 (n=8, including one timeout). The single research-report page is almost empty for Tesseract and MiniCPM (0.0195 and 0.0198) but not for Xiaomi (0.9138, a timeout with usable partial text) or Granite (0.8030). These per-type figures are small-n slices, not a second official headline.

### The handwritten note page

This page reflects a harness quirk and should not be read as a ranking of handwriting OCR. Its text-only ground truth is empty, because this scorer keeps only selected text-like block types. Tesseract also emitted no kept words, so empty versus empty yields official 1-NED 1.0 and word F1 0.0. The three neural models emitted a few kept words against empty ground truth, so their official 1-NED on that page is 0.0. If that one page is dropped, official-style means on the remaining 59 pages are Tesseract 0.7243 / 0.7603, Xiaomi 0.8597 / 0.8733, MiniCPM 0.7718 / 0.8443, and Granite 0.8732 / 0.9186 (1-NED / word F1). That is an inspection only, not a replacement official table. The official numbers above keep all 60 pages.

## What it means

- On a Kaggle T4 with Hugging Face Transformers, the three neural OCR models sit in a tight speed band, while Tesseract is in a different band.
- Against the author-reported 4090 bake-off, Xiaomi and MiniCPM are about fifty to eighty times slower here. That comparison covers hardware and serving stack only, and says nothing about official OmniDocBench quality.
- Granite has the best official 1-NED and word F1 on this 60-page simplified metric. It had no hard failures and two newspaper timeouts, and it has the highest peak VRAM.
- Xiaomi's official quality stays close to Granite's even with four OOM pages counted as 0. Those failures, and the peak VRAM on the pages that fitted, are part of the T4 picture.
- If you have to pick one on a T4: Tesseract for speed, the neural models for quality, and MiniCPM for the lowest peak VRAM.
- This 1-NED is not the official OmniDocBench metric, and one note page has empty text-only ground truth. I would not treat these quality numbers as a replacement leaderboard.

## Caveats and what I'd do next

- The sample is 60 English pages. It is not the 755-page 4090 set, and not the full 1,651-page OmniDocBench release.
- The OmniDocBench dataset README says the collection is for research purposes only and not for commercial use.
- Official OmniDocBench scoring (layout, tables, formulas, reading order) was not run.
- The text-only cleaner drops tables and math on purpose, and it only keeps `[a-z0-9]+` words, so punctuation, case, and non-English tokens are invisible.
- Timeout text is partial.
- Unlimited-OCR-2 was not run.

Next, I would like a VRAM-safer image size or tiling for the pages that OOMed, and a hard wall-clock cap that does not leave a half-finished newspaper in the score. Separately, I would like an official OmniDocBench run if compute allows.

## Reproduce

See the [repository README](README.md) for the CPU-only aggregate rebuild, chart commands, and the external inputs and environments required to rerun inference or rescore raw outputs. The repository does not include source images, annotations, or model transcripts.
