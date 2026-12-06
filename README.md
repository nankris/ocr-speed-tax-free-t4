# The OCR speed tax on a free T4

A comparison of OCR quality and page speed on a small English OmniDocBench sample using a Kaggle T4 and Tesseract.

**Write-up:** *The OCR speed tax on a free T4* (draft, not yet published) on [Tech in General](https://nandigamharikrishna.substack.com); the [draft](draft.md) is included here.

## Question

How do open OCR models perform on a free GPU, and how much page speed is traded for text quality compared with Tesseract?

## Setup

The sample comprises 60 English OmniDocBench pages, selected with seed 0 by round-robin across page sources. The run used one Kaggle Tesla T4 GPU, batch size 1, float16 and greedy decoding, with a 4,096-token limit and a 120-second generation cap. Xiaomi-OCR-0, MiniCPM-OCR 1.0 and Granite Docling v2 500M ran through Transformers; Tesseract 5.3.4 provided a CPU baseline. The timing includes image loading and preprocessing but excludes model loading and warm-up. Details and source counts are in [draft.md](draft.md).

## Results

The values below are the `all` aggregates in [results/summary.json](results/summary.json). Quality is the mean of the repository's simplified text-only 1-NED and word-bag F1, not the official OmniDocBench score. Page speed excludes errors; quality counts errors as zero.

| System | 1-NED | Word F1 | Pages/s | Errors | Timeouts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tesseract | 0.7289 | 0.7476 | 0.3409 | 0 | 0 |
| Xiaomi | 0.8453 | 0.8588 | 0.0219 | 4 | 3 |
| MiniCPM | 0.759 | 0.8302 | 0.0246 | 0 | 1 |
| Granite | 0.8587 | 0.9033 | 0.0248 | 0 | 2 |

## Reproduce

From the repository root, the CPU-only aggregate rebuild uses committed per-page scores and Python's standard library. It does not recover scores from model text:

```bash
python3 rebuild_summary.py results rebuilt
python3 -c 'import json; assert json.load(open("results/summary.json")) == json.load(open("rebuilt/summary.json")); print("Summary matches")'
```

To redraw charts, install the dependencies and run `python charts.py rebuilt`. Installation needs network access unless packages are cached. The following commands create an analysis environment:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python charts.py rebuilt
```

To rescore raw outputs, obtain the dataset annotations under the dataset's terms, place `OmniDocBench.json` in the repository root, and put the raw `raw_*.jsonl` and `run_info.json` files in `kout-full`. Then run:

```bash
python select_pages.py 60
python score.py kout-full rebuilt
python charts.py rebuilt
```

The original raw transcripts and ground truth are not included, so this rescore cannot be performed from the clone alone. `pages.json` contains ground-truth text and should remain private. To rerun inference, obtain the dataset images and model weights separately, install Tesseract with English language data, and prepare two Python environments with a CUDA-compatible PyTorch, Pillow, and the dependencies in `requirements.txt`: use `transformers==5.17.0` for Xiaomi and `transformers==5.25.1` plus `docling-core` for MiniCPM and Granite. Run from the root, replacing the placeholders with local paths:

```bash
python run.py <images-directory> kout-full --xiaomi-python <xiaomi-python> --other-python <other-python>
```

Inference requires external model weights, dataset images and a GPU to reproduce the reported timings; it does not call a paid API. The runner uses locally installed software and may download model weights through Transformers if they are not cached. Each worker appends to its output and skips completed pages; use a fresh output directory for a fresh run. The runner stops on a failed worker, and Granite conversion runs after inference.

## Repository layout

- `run.py`, `worker.py`, `convert_doclang.py`: inference and Granite output conversion.
- `select_pages.py`, `score.py`, `aggregate.py`, `rebuild_summary.py`, `charts.py`: selection, scoring, aggregation and plots.
- `results/`: committed per-page scores, summary, run information and charts; `draft.md`: write-up.

## Licences

The experiment code is [MIT](LICENSE). The existing write-up identifies [Xiaomi-OCR-0](https://huggingface.co/xiaomi-research/Xiaomi-OCR-0), [MiniCPM-OCR 1.0](https://huggingface.co/openbmb/MiniCPM-OCR-1.0), [Granite Docling v2 500M](https://huggingface.co/ibm-granite/granite-docling-v2-500m), and [Tesseract](https://github.com/tesseract-ocr/tesseract) as Apache-2.0. The [OmniDocBench dataset card](https://huggingface.co/datasets/opendatalab/OmniDocBench) describes the dataset as research-only and non-commercial; its source pages may have separate rights. Verify current upstream cards and terms before use or redistribution. This repository does not redistribute model weights, dataset images, full annotations, ground-truth text or raw model transcripts.

## Caveats

The sample is small, English-only, and uses a single selection seed. The text-only cleaner discards tables and math, and the official OmniDocBench evaluation was not run. The handwritten note has empty text-only ground truth, inflating Tesseract's score for that page. Xiaomi had out-of-memory failures, and timeout outputs were scored as partial text. Speed comparisons with other hardware also confound hardware and serving stack. The committed per-page data supports aggregate verification, but the absent raw predictions and annotations prevent an independent check of the original scoring. Model and dataset licence statements have not been independently checked against current cards during this offline review.
