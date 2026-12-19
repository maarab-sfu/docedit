# Document edit detector

A small model that finds AI-edited fields on receipts and forms, served as a public web demo. It is a four-week portfolio project (January 4 to 31, 2027) for ML engineering and research scientist roles.

**Research question:** does a detector still work when the edit comes from a generator it never saw, and the page is then compressed, resized or photographed?

## How to work with me

- Work on one week at a time. Before a new week, show a short plan and wait for my OK.
- Make small changes. Run the tests before saying something is done.
- Explain design choices briefly. I need to defend every one in an interview.
- Never invent a result. Every number in the README or report must come from a file in `results/`.
- If a dataset, script or licence differs from what this file says, stop and tell me.
- Ask before downloading more than 5 GB, using paid services, deploying, or pushing to GitHub.
- Write in plain, short sentences.

## Environment

- Windows 11, Python 3.12, one NVIDIA RTX 5060 Ti with 16 GB
- PyTorch for training, ONNX Runtime and TensorRT for inference, FastAPI and Docker for serving
- pytest for tests, ruff for linting, GitHub Actions for both
- DocTwin's setup scripts are bash: use WSL or Git Bash
- CI has no GPU and no datasets. Tests must run on tiny synthetic images.

## Layout

```
src/docedit/
  data/        dataset loaders, manifests, shared-page check, splits
  damage/      JPEG, WebP, resizing, screenshot and photo simulation
  models/      detector and baseline wrappers
  train.py
  evaluate.py  one command that scores any model
  export.py    ONNX, TensorRT, INT8
  serve/       FastAPI app and demo page
tests/
configs/       one file per experiment
results/       JSON scores, committed
docs/          rules.md, decisions.md, report.md, model_card.md
data/          never committed
```

## Data

| Name | Edits made by | Use |
|---|---|---|
| DocTwin-Train | FLUX.2-klein | Train |
| AIForge-Doc v1 | Gemini 2.5 Flash Image, Ideogram v2 | Train and validation |
| DocTwin-Bench, held-out generator | Qwen-Image-Edit | Final test only |
| AIForge-Doc v2 | GPT-Image-2 | Final test only |
| Own photos: 50 genuine, 50 edited | Printed from the test sets | Final test only |

Sources:

- DocTwin: code at https://github.com/UCSB-AI/DocTwin, data and weights at https://huggingface.co/datasets/rippleripple/DocTwin, paper at https://arxiv.org/abs/2612.17277
- AIForge-Doc v1: https://huggingface.co/datasets/Scam-AI/AIForge-Doc-v1 (about 9.6 GB, login needed)
- AIForge-Doc v2: https://huggingface.co/datasets/Scam-AI/AIForge-Doc-v2 (about 3.4 GB, login needed)
- TruFor baseline: https://github.com/grip-unina/TruFor (non-profit use only)

Known traps:

- **Shared pages.** DocTwin and AIForge-Doc both draw on CORD, SROIE, WildReceipt and XFUND. Compare every training page with every test page, across both collections, by SHA-256 and perceptual hash. Drop matches from training.
- **v1 and v2 overlap.** 479 of the 613 pages in v2's own test split also appear in v1's training split. Start from `cross_generation_split.csv` in the v2 repo.
- **v1 versions.** Use v1.0.1 or later. Never mix it with v1.0.0.
- **Colour shortcut.** No AIForge-Doc forgery is pure greyscale. Report every score on greyscale copies too.
- **Masks are rectangles**, not exact outlines. Do not claim pixel-exact localization.
- **DocILE** needs its own access request. Everything must work without it. Published DocTwin scores include it, so compare like with like.
- **Public DocTwin-Det weights** may have been trained on pages that appear in AIForge-Doc v2. Flag those pages when scoring that model.

## Rules for a fair test

Copy these into `docs/rules.md` in week 1, with a date. Do not loosen them later.

1. Tune only on training and validation data. Choose models, thresholds and settings there.
2. Keep one generator from AIForge-Doc v1 out of training. Use it for validation, to imitate an unseen generator.
3. Run the final test once, in week 3, after the model and threshold are frozen.
4. One exception: the published DocTwin-Det weights may be run on DocTwin-Bench in week 1, only to check that `evaluate.py` reproduces the published scores. Never use that run to make choices about our model.
5. Split by page, never by image. A genuine page and its edited copies stay in the same split.
6. Use 3 seeds per experiment. Report means and 95% intervals, resampled by page.
7. Report scores per dataset, per generator and per type of damage, not only an average.
8. Apply the same damage to genuine and edited pages, or the damage itself becomes a clue.

## Targets

Confirmed on 2026-12-18 (D63). Measured once on the locked test, at the frozen threshold, on DocTwin-Bench without DocILE. Other test sets are reported too.

| Measure | Starting point (DocTwin-Det) | Target |
|---|---|---|
| AUC on spliced fields, unseen generator (held-out macro) | 0.695 without DocILE (0.665 published, with DocILE) | 0.75 or higher |
| AUC on greyscale copies, unseen generator | 0.534 (v1 validation) | 0.65 or higher |
| Genuine pages flagged, clean (untouched genuine pages) | 7.7% without DocILE (6.8% published) | 5% or lower |
| Genuine pages flagged after damage (highest of the 19 damage conditions) | 9.9% (v1 validation) | 5% or lower |
| Time per page on a CPU, 2 threads, median | 474 ms | Under 300 ms |

## Plan

### Week 1: a fair test
- [ ] Repo, tests, CI and `docs/decisions.md`
- [ ] Download scripts and one manifest format for all datasets
- [ ] Shared-page check, with a report of what was dropped
- [ ] Splits by page, with the final test locked
- [ ] Damage set: JPEG, WebP, resizing, screenshots
- [ ] `evaluate.py`, plus wrappers for DocTwin-Det and TruFor

Done when one command scores any model, and DocTwin-Det's published scores are matched within about 2 points on the part that needs no DocILE.

### Week 2: a stronger detector
- [ ] Retrain the baseline (EfficientNet-B0, 512 px, joint detection and segmentation) on the cleaned data
- [ ] Add another generator
- [ ] Add random damage during training
- [ ] Redraw about 200 fields with their original value, then test whether the model flags them
- [ ] Try such redrawn fields as a separate training signal, using different pages from the 200
- [ ] Run each change alone, with 3 seeds

Done when an ablation table shows what helps on the validation generator.

### Week 3: fast and small
- [ ] Freeze the model and threshold
- [ ] Export to ONNX and test that outputs match PyTorch
- [ ] Compare PyTorch, ONNX Runtime, TensorRT and INT8 on speed, memory and accuracy
- [ ] Add the 100 phone photos
- [ ] Run the final test once

Done when the final scores, with intervals, are in `results/`.

### Week 4: live and written up
- [ ] FastAPI service in Docker, on AWS, on a CPU, with a spending alert
- [ ] Demo page: the page, the suspected field, the confidence and ready-made examples
- [ ] Logs of response time, errors and score drift
- [ ] Load test and cost per 1,000 pages
- [ ] Four-page report and a model card that lists failures

Done when a stranger can open the link, try an example and find the report.

If a week slips, drop TensorRT first, then photo simulation. Keep the locked test and the live service.

## Privacy, safety and licences

- Never store or log uploaded images. Process them in memory and discard them.
- Limit upload size and file types. Validate every file before decoding it.
- Say "possibly edited", never "fraud". Return "not sure" between two thresholds.
- AIForge-Doc is CC BY-NC-SA 4.0: keep the demo and weights non-commercial, and credit the sources.
- Show a dataset page in public only if its original terms allow it.
- Do not publish a tool that makes forged documents.
- Keep keys and tokens in `.env`, which is never committed.

## First session

1. Read this file and list anything unclear or inconsistent.
2. Propose a detailed plan for week 1 and wait for my OK.
3. Then create the layout, `pyproject.toml`, CI and `docs/rules.md`.
4. Build the manifest format and the shared-page check first, with tests on synthetic pages. Do not download any dataset yet.
