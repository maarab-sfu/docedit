# Redrawn fields: plan

Status: approved 2026-12-19 (D68), with exact text matching for field selection and for the validation renders. Covers two week 2 items: "Redraw about 200 fields with their original value, then test whether the model flags them" and "Try such redrawn fields as a separate training signal, using different pages from the 200".

## Question

Does the detector flag a field because it was *generated*, or because its *text changed*? A field redrawn with its own value has generator traces but no new content. If the detector misses those fields but catches changed ones, it is partly reading content, not pixels.

## Design: a 2 × 1 contrast on the same fields

Every field is rendered twice by the same generator (FLUX.2-klein-4B):

| Version | Text | What it tests |
|---|---|---|
| **Same** | original value | generator traces only |
| **Changed** | DocTwin's planned new value | traces + new content |

Same page, same field, same box, same generator and settings. Only the text differs. The gap in detection between the two versions measures how much the detector relies on content. DocTwin's own FLUX-9B forgery of the same field (it exists for 325 of the 335 validation pages) is a third, reference row.

## Pages

- **Test set for this question: 200 validation pages** from DocTwin val. One field per page: the field in DocTwin's family A plan, which is the field DocTwin's own single-field forgery changed.
- **Training signal (R3): different pages,** from DocTwin train. 1,603 pages have plans. The number is set after timing (see Cost).
- Pages are chosen in hash order, as elsewhere. A field is used only if Tesseract can read the *original* field (read-back ratio at least 0.85). Otherwise no render could pass the check, and GPU time is wasted.
- No test pages, ever (rule 3). Each redraw stays in its page's split (rule 5).

## Rendering

- DocTwin's own code (`third_party/DocTwin/pipeline/run_edits.py`, Apache-2.0): `render_page`, DocTwin's default crop (`tight-upscale`, 64 px), 4 steps, guidance 1.0, bf16.
- Model offload (`enable_model_cpu_offload`), so it fits in 16 GB. DocTwin notes that offload does not change output pixels.
- **DocTwin's quality checks, unchanged:** nothing outside the box changes, the box does change, ink at least 25% and edges at least 40% of the original, and the OCR read-back matches the target value (ratio at least 0.85). Up to 3 retries with new seeds, as in DocTwin. A field that never passes is dropped, and the drop rate is reported.
- One extra number, logged but not used to filter: a texture ratio (pixel variance in the box against a ring around it). The first test showed a flat, textureless box. We report how often that happens for our renders and for DocTwin's own forgeries, so a "flat patch" clue can be seen, not assumed.

## Outputs

- Images in `data/redraws/` (never committed).
- A separate manifest, `data/manifests/redraws.parquet`, with dataset `redraw`, generator `flux.2-klein-4b`, scope `single-field-splice`, and `value` = `same` or `changed`. It is checked by the same manifest rules. `splits.parquet` and the test lock are not touched.
- Scores: `evaluate.py` on this manifest gives matched AUC (each render against its own genuine page) and the share flagged, per version, for DocTwin-Det, R0 and later models. Summary in `results/redraw_*.json`.

## R3: redraws as a training signal

- R3 = R0 + **same-value** redraws on train pages, labelled edited.
- Control R3c = R0 + **changed-value** renders on the *same* train pages, same count.
- R3 vs R3c holds the generator, pages and count fixed, so it isolates the effect of "same value" alone. R3 vs R0 alone would mix that with "more forgeries" and "a new generator", the problem R1 has (D66).

## The script stays private

The render script is a thin wrapper around DocTwin's public code, but with one argument changed it makes forged documents. CLAUDE.md says not to publish such a tool. It lives in `private/` (git-ignored). The repo gets the manifest format, the scoring and the results, not the renderer.

## Cost

- Measured once: about 17 s per render without offload. Offload and retries make it slower. A 20-field timing run comes first.
- Estimate before timing: 400 validation renders (200 fields × 2) plus 2 × N training renders. With N = 500, about 1,400 renders, roughly 10 to 15 GPU hours. Generation shares the GPU with training, so it runs between training runs or overnight.

## Needs your OK

1. Install Tesseract OCR (about 50 MB, `winget install UB-Mannheim.TesseractOCR`) and `pytesseract` in `.venv-gen`.
2. The 2 × 1 design, with the R3c control (doubles generation cost).
3. N = 500 training pages, revised after the timing run.
