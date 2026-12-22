# Progress

A short, living summary. Details and reasons are in `decisions.md` (D numbers). Every number comes from a file in `results/`.

## Where we are

- **Week 1 is done.** One command scores any model on a fair, locked test.
- **Targets confirmed** (D63).
- **Week 2.** R0 done (D65). **R1 done (D69): main score 0.608, up from 0.588.** False alarms halved. Greyscale did not improve.
- **Redrawn fields done (D70):** detectors flag a field mainly because it was *generated*, not because its text changed. **R3 and R3c done (D71): redraws as training signal do not help.** **R2 done (D73):** main score 0.642 (R1 0.608), greyscale 0.648 (R1 0.586), but screenshots and false alarms get worse. **R2g, greyscale only, done (D75):** 0.634. R2 is the best so far at an equal false-alarm rate. **R4 (R2 + screenshots in training) done (D77): R4 is week 2's model.** Same AUC as R2 (0.645), but false alarms stay near 5% across damage when the threshold is set on clean pages. **Week 3 started.** R4 and its thresholds are frozen (D78). **Export done (D79):** float ONNX meets the speed target (293 ms on 2 CPU threads) with the same accuracy. INT8 is fast but loses all accuracy. Next: phone photos, then the final test.
- Last updated: 2026-12-20, morning.

## Steps so far

| # | Step | Status |
|---|---|---|
| A | Repo, tests, CI, rules (`rules.md`, dated 2026-12-17) | Done |
| B | One manifest format for all datasets | Done |
| C | Download DocTwin, AIForge-Doc v1 and v2 | Done |
| D | Shared-page check, page-level splits, test set locked | Done |
| E | Damage set: JPEG, WebP, resize, screenshot, greyscale | Done |
| F | `evaluate.py` and the DocTwin-Det wrapper | Done |
| G | TruFor wrapper | Done |
| H | Rule 4 check, then baselines on validation (damage, CPU time) | Done |
| — | Confirm targets | Done |
| Week 2 | Train a stronger detector | Done (D77) |
| R0 | Baseline: DocTwin-Det's recipe on our cleaned FLUX data | Done (D65) |
| R1 | + Gemini forgeries | Done (D69) |
| R2 | + random damage in training | Done (D73): trade-off |
| R2g | + greyscale copies only | Done (D75): explains the greyscale gain |
| R3 | + redrawn fields (with control R3c) | Done (D70, D71): no gain |
| R4 | R2 + screenshots in training | Done (D77): **chosen** |
| Week 3 | Fast and small | **In progress** |
| 1 | Freeze R4 (3 seeds, serve seed 0) | Done (D78) |
| 2 | Freeze thresholds on validation | Done (D78) |
| 3 | ONNX export, then speed and accuracy: PyTorch, ONNX Runtime, INT8, TensorRT | Done (D79): float ONNX served, INT8 fails |
| 4 | Phone photos (you print and photograph; I write the loader) | **Next** |
| 5 | Final test, run once | Waiting |

## Motivation

Tools can now edit one field on a receipt or form and leave no visible trace. Detectors trained on one image generator often fail on another. Real pages are also compressed, resized or photographed.

**Question:** does a detector still work when the edit comes from a generator it never saw, and the page is then damaged?

The goal is a small, fast model with honest scores, served as a public demo.

## What we tried (week 1)

**A fair test first.** The datasets share source pages (CORD, SROIE, WildReceipt, XFUND). A page in both training and test data would inflate scores.
- We compared every page across collections by exact hash and perceptual hash (D44).
- Near-duplicate pages are kept together; groups that touch validation move to validation (D47).
- The test set is locked by a digest: 7,189 images, 1,645 pages, 5,000 edited (D48). Code refuses to read it without a final flag.

**A trusted scorer.** `evaluate.py` copies DocTwin's own scoring method (D33, D55).
- Check: the published DocTwin-Det weights reproduce the paper's per-corpus scores within 0.05 points (allowed: 2 points). Source: `results/rule4_reproduction.json`.

**Baselines on validation** (never the test set, D1).
- DocTwin-Det under 20 damage conditions, 3 seeds (`results/doctwin-det_val_damage.json`).
- CPU time per page (`results/cpu_timing_doctwin-det-s0*.json`).
- TruFor works but is slow (about 2.8 s per page on GPU). Full validation runs are not done yet.

## Results so far

DocTwin-Det, published weights, mean of 3 seeds.

**Test set, clean, DocTwin-Bench without DocILE** (`rule4_reproduction.json`)

| Measure | Ours | Paper (with DocILE) |
|---|---|---|
| AUC, held-out generator | 0.695 | 0.665 |
| Genuine pages flagged | 7.7% | 6.8% |

Not a gain: this is the paper's own model on a smaller test set. Without DocILE we lose 468 of the paper's 2,192 held-out forgeries (21%). The two columns differ in data, not in model. The rule 4 check uses only per-corpus scores that exclude DocILE, and those match within 0.05 points.

**Validation, AIForge-Doc v1, generators it never saw** (`doctwin-det_val_damage.json`)

| Condition | AUC | Genuine pages flagged |
|---|---|---|
| Clean | 0.656 | 10.4% |
| JPEG 50 | 0.588 | 5.6% |
| Resize 0.5 + JPEG 75 | 0.564 | 4.7% |
| Greyscale | 0.534 | 2.4% |

**CPU time per page** (`cpu_timing_doctwin-det-s0*.json`): 284 ms median on 8 threads, 474 ms on 2.

**What we learned**
1. Damage does not raise false alarms. It lowers all scores.
2. Compression hurts detection. Greyscale almost removes it: the model relies on colour.
3. The false-alarm rate is already too high on clean pages.

**R0 vs DocTwin-Det, validation, AIForge-Doc v1** (`r0_val_damage.json`, `doctwin-det_val_damage.json`)

| | DocTwin-Det | R0 |
|---|---|---|
| Main score: Ideogram AUC, mean of 20 conditions | 0.574 | 0.588 |
| Ideogram AUC, clean | 0.675 | 0.619 |
| Ideogram AUC, greyscale | 0.543 | 0.585 |
| Genuine pages flagged, clean | 10.4% | 13.2% |
| Genuine pages flagged, worst damage | 9.9% | 17.3% |

R0 trained on about a fifth of DocTwin-Det's data: 78% of DocTwin-Train is DocILE, which we do not have. R0 is the baseline from now on, because R1 to R3 share its data.

**R1 (+ Gemini) vs R0, validation, AIForge-Doc v1** (`r1_val_damage.json`, `r0_val_damage.json`)

| | R0 | R1 |
|---|---|---|
| Main score: Ideogram AUC, mean of 20 conditions | 0.588 | **0.608** |
| Ideogram AUC, clean | 0.619 | 0.684 |
| Ideogram AUC, greyscale | 0.585 | 0.586 |
| Gemini AUC, clean / greyscale | 0.619 / 0.544 | 0.968 / 0.545 |
| Genuine pages flagged, clean | 13.2% | 6.4% |
| Genuine pages flagged, worst damage | 17.3% | 6.9% |

Every R1 seed beats every R0 seed. But R1 adds a generator and 79% more images at once, so we cannot say which helped. The model sees Gemini edits almost perfectly in colour and not at all in grey: it learns colour traces. R1 is the baseline for R2 and R3.

**Redrawn fields: generated, or changed?** (`*_redraw_val.json`, D70)

Each field is redrawn twice by FLUX: once with its own text ("same"), once with new text ("changed"). Matched AUC, clean:

| | DocTwin's own FLUX edit | Same text | Changed text |
|---|---|---|---|
| DocTwin-Det | 0.958 | 0.964 | 0.971 |
| R0 | 0.886 | 0.886 | 0.939 |
| R1 | 0.901 | 0.926 | 0.954 |

A field redrawn with its *own* text is caught as often as a real forgery. On the same page, the changed version scores higher only 58-63% of the time (50% = text does not matter). So the models read generator traces, not content. A genuine field touched by a generator would be flagged too.

**R3: redraws as training signal** (`r3_val_damage.json`, `r3c_val_damage.json`, D71)

| | R0 | R3 (+ same text) | R3c (+ changed text) |
|---|---|---|---|
| Main score: Ideogram, mean of 20 conditions | 0.588 | 0.586 | 0.596 |
| Ideogram clean / greyscale | 0.619 / 0.585 | 0.614 / 0.583 | 0.628 / 0.598 |
| Genuine flagged, clean / worst damage | 13.2% / 17.3% | 12.7% / 16.3% | 12.9% / 17.7% |

Same-text redraws change nothing. Changed-text redraws help a little, about as much as seed noise. Redraws are dropped from R4.

**R2: random damage in training** (`r2_val_damage.json`, D73)

Half of the training images get JPEG, WebP or resizing, and 20% are made greyscale. Screenshots are never used in training.

| | R1 | R2 |
|---|---|---|
| Main score: Ideogram, mean of 20 conditions | 0.608 | **0.642** |
| Ideogram clean / greyscale | 0.684 / 0.586 | 0.663 / **0.648** |
| Ideogram screenshot (damage never trained on) | 0.690 | 0.641 |
| Gemini greyscale | 0.545 | 0.796 |
| Genuine flagged, clean / worst damage (threshold 0.5) | 6.4% / 6.9% | 12.3% / 32.1% |

Every R2 seed beats every R1 seed on the main score, and greyscale nearly reaches its target. But the model is worse on clean pages and on screenshots, which it never trained on, and it flags far more genuine pages. It is a trade-off.

**R2g: greyscale copies only** (`r2g_val_damage.json`, `compare_r0_r1_r2_r2g_val.json`, D75)

| | R1 | R2 | R2g |
|---|---|---|---|
| Main score (95% interval) | 0.608 (0.587-0.632) | **0.642** (0.613-0.672) | 0.634 (0.606-0.663) |
| Ideogram clean / greyscale | 0.684 / 0.586 | 0.663 / 0.648 | 0.651 / 0.655 |
| Ideogram screenshot | 0.690 | 0.641 | 0.650 |
| Edits found when at most 5% of genuine pages are flagged in every condition | 15.0% | **18.2%** | 11.8% |

The greyscale gain needs only greyscale copies. The losses on clean pages and screenshots come with them too, not with the other damage. JPEG, WebP and resizing help on compressed pages and reduce false alarms on screenshots. All models still miss most Ideogram edits at 5% false alarms.

**R4: R2 plus screenshots in training** (`r4_val_damage.json`, `compare_r1_r2_r2g_r4_val.json`, D77)

| | R2 | R4 |
|---|---|---|
| Main score (95% interval) | 0.642 (0.613-0.672) | **0.645** (0.617-0.674) |
| Ideogram clean / greyscale / screenshot | 0.663 / 0.648 / 0.641 | 0.670 / 0.654 / 0.653 |
| Genuine flagged at 0.5, v1: screenshot / screenshot+grey | 22.5% / 32.1% | 13.9% / 21.7% |
| Threshold set for 5% on clean pages: worst condition flagged | 12.2% | **5.4%** |
| Edits found when at most 5% are flagged in every condition | 18.2% | **19.4%** |

Same AUC as R2, but one threshold now holds across damage. R4 trains on the same screenshot simulator it is scored on, so the phone photos are the real test of unseen damage.

**Week 3: export and speed** (`variants_r4-s0_val.json`, `cpu_timing_r4-s0*`, D79)

| R4 seed 0 | CPU, 2 threads, median per page | Validation main score |
|---|---|---|
| PyTorch | 405 ms | 0.6365 |
| ONNX Runtime, float (served) | **293 ms** | 0.6366 |
| ONNX Runtime, INT8 | 144 ms | 0.502 (chance) |

INT8 erases the faint pixel traces the detector relies on. TensorRT on the GPU takes about 80 ms per page, mostly reading the file.

## Targets (confirmed 2026-12-18)

Measured once on the locked test, DocTwin-Bench without DocILE, at the frozen threshold.

| Measure | DocTwin-Det | Target |
|---|---|---|
| AUC, unseen generator | 0.695 | 0.75 or higher |
| AUC on greyscale copies, unseen generator | 0.534 (v1 val) | 0.65 or higher |
| Genuine pages flagged, clean | 7.7% | 5% or lower |
| Genuine pages flagged, worst of 19 damage conditions | 9.9% (v1 val) | 5% or lower |
| CPU time per page, 2 threads | 474 ms | Under 300 ms |

Note: DocTwin-Det already uses our planned network (EfficientNet-B0, 512 px). Its model step alone takes 398 ms on 2 threads, so the speed target depends on week 3 (ONNX, INT8).

## What we are trying now

**Week 2: a stronger detector.** Each change is run alone against a baseline, 3 seeds each.

- **How runs are compared:** AUC on Ideogram (v1), the generator kept out of training, averaged over all 20 damage conditions.
- **How epochs are chosen:** on validation pages of the training generators only. Ideogram is never seen during a run (D64).
- **R0 recipe:** DocTwin-Det's exact settings, read from its released checkpoint. So any change in R0 comes from the data alone (D64).
- Training speed: about 75 s per epoch, about 45 minutes per seed.

## Open decisions


- Which damage conditions TruFor gets on the test set: it is too slow for all 20 (D59).
- The photo print list is ready (`results/photo_print_list.csv`). You can start printing and taking photos.

## Next (week 2, plan to be approved)

Retrain an EfficientNet-B0 detector on the cleaned data. Then test, one at a time with 3 seeds: another generator, random damage in training, greyscale copies, and redrawn genuine fields.
