# Decisions

One entry per choice, newest last. Each says what was decided and why.

## 2026-12-17: Choices agreed before week 1

**D1. Measure baselines on validation, not on the test set.** In week 1, DocTwin-Det runs on DocTwin-Bench only to reproduce its published clean scores (rule 4). The CPU time and the false-positive rate after damage are measured on validation data. *Why:* rule 4 allows the test-set run for one purpose only.

**D2. Compare runtimes on validation.** PyTorch, ONNX Runtime, TensorRT and INT8 are compared on validation data. The single final test run scores the frozen model, plus at most one export format named before the run. *Why:* four test runs would break rule 3.

**D3. Hold out Ideogram v2 for validation; train on Gemini 2.5 Flash Image.** This will be checked against the page counts once the data is in. If Ideogram has too few pages for tight intervals, the choice is revisited before any training, and the change is logged here. *Why:* rule 2 needs one unseen v1 generator.

**D4. The extra week 2 generator is one we run ourselves.** It is a local open model that edits training pages only. Its outputs and code are never published. *Why:* every listed generator is already used for training, validation or the test.

**D5. AIForge-Doc v2: use its own test split from `cross_generation_split.csv`.** Pages that also appear in v1 are dropped from our training data, not from the test. *Why:* the shared-page rule says to drop matches from training, and a full-size test gives tighter intervals.

**D6. Page groups that cross generators go to validation.** If one v1 source page has edits from both the training and the validation generator, the whole group goes to validation. *Why:* rule 5 (split by page) and rule 2 (the validation generator stays unseen).

**D7. "Not sure" counts as flagged.** In the false-positive targets, a genuine page that gets "not sure" counts as flagged. *Why:* it is the stricter reading and easier to defend.

**D8. Metric definitions follow DocTwin.** "AUC on spliced fields" uses exactly the definition behind DocTwin-Det's published 0.665, as stated in the paper. "Within about 2 points" means 2 points on a 0 to 100 scale. *Why:* comparisons are only fair when the metric is the same.

**D9. Reproduction only where the paper allows it.** If the paper gives scores per source, we match the sources that do not need DocILE. If it gives only pooled scores, we stop and decide together. *Why:* we cannot download DocILE, and a pooled score that includes it is not comparable.

**D10. CPU time is measured twice.** Week 1 uses the local CPU. Week 4 uses the AWS instance. Both are reported with the hardware named. *Why:* the target is about serving cost, but week 1 has no server yet.

**D11. Check every source before use.** Each source is checked against its actual repo before we rely on it: the DocTwin paper, AIForge-Doc v2, the generator names, the 479/613 overlap, the split file name, sizes and licences. Any difference from the brief is reported before we go on. *Why:* most of these sources are recent, and the brief may not match them.

**D12. Check the DocTwin licence first.** The brief does not give one for DocTwin's code, data or weights. *Why:* the licence decides what can be served and shared.

**D13. TruFor is a baseline only.** It lives in `third_party/`, which is never committed. It is never served and never put in the Docker image. *Why:* its licence allows non-profit use only.

**D14. Downloads over 5 GB need approval.** This includes AIForge-Doc v1 at about 9.6 GB. *Why:* project rule.

**D15. Write the photo print list early.** It is written as soon as the test set is locked, so the 100 phone photos can be taken before week 3. *Why:* printing and photographing take time.

**D16. GPU stack.** The RTX 5060 Ti is a Blackwell card (sm_120), so it needs a PyTorch build for CUDA 12.8 or later. TensorRT on Windows is the first thing to drop if time is short. *Why:* older builds do not support this card.

**D17. CI runs on CPU with no data.** GitHub Actions runs ruff and pytest. Tests marked `gpu` or `data` are skipped there. Nothing is pushed without approval. *Why:* project rules.

## 2026-12-17: Repo setup

**D18. Use a `src/` layout and hatchling.** *Why:* tests then run against the installed package, not the working folder. This catches packaging mistakes early.

**D19. Keep core dependencies small.** The base install has numpy, Pillow, pandas, pyarrow and pydantic. Torch, ONNX and FastAPI are added as extras when they are first needed. *Why:* CI stays fast, and the serving image stays small later.

## 2026-12-17: Manifest format

**D20. One Parquet table, one row per image, checked with pydantic.** A row is checked on its own: a genuine image has no generator or boxes, every box lies inside the image, and paths are relative with forward slashes. The table is then checked as a whole: no duplicate IDs or paths, and every `page_id` sits in one split. *Why:* converters for five datasets will produce the same format, and bad rows fail early instead of skewing a score later. The one-split check enforces rule 5.

**D21. The test lock hashes the content, not the file.** `manifest_digest` is the SHA-256 of a sorted, canonical CSV of the table. *Why:* Parquet file bytes depend on the writer version. A lock tied to the file would break on a library upgrade, while one tied to the content breaks only if a row changes.

**D22. Removed pages stay in the manifest with split `dropped`.** *Why:* the shared-page report can then count what was removed, and from where, straight from the manifest.

## 2026-12-17: Shared-page check

**D23. Perceptual hashes are 1024 bits, not the usual 64.** On synthetic receipts, 64-bit pHash put two unrelated pages at distance 0, and the typical gap between unrelated pages was 12 of 64 bits. Shrunk to 8×8, every receipt is a white strip with grey lines. At 1024 bits (32×32), the closest unrelated pair is 0.21 apart and the farthest true copy is 0.17. *Why:* a hash that cannot tell receipts apart would drop training pages at random.

**D24. Trim blank margins before hashing.** Without trimming, a 1% border crop moved pHash by up to 0.19. With trimming it moved by 0. *Why:* re-hosted copies of a page often differ only in their border. A crop that cuts into the content (3%) is still missed. That is a known limit.

**D25. Match rule: identical SHA-256, or pHash ≤ 0.20 and dHash ≤ 0.12.** Distances are fractions of the 1024 bits. On synthetic pages, every true copy fell below both thresholds: JPEG 30–50, half size, 1% crop, a field edit, and a field edit combined with JPEG and resizing. Every different page, including pages with the same store template, lay above them (pHash ≥ 0.24, dHash ≥ 0.14). Both hashes must agree, because one hash alone was sometimes fooled by look-alike templates. The thresholds sit loose under that gap, because a missed copy leaks the test while a false match only costs one training page. *These thresholds come from synthetic pages.* After download, they will be checked against the real distance histogram and a visual check of the near misses, before any split is locked. Any change will be logged here.

**D26. Compare hashes with one matrix product.** Hash bits are stored as ±1, so `Hamming = (bits − a·b) / 2`, which float32 computes exactly. 100 million pairs take 2.5 s on CPU. *Why:* comparing every training image with every test image is about 10⁹ pairs. A plain loop would take hours.

**D27. Validation pages are checked against the test set too.** Every image that is not in the test set is compared with every test image. *Why:* validation picks the model and threshold. A leak there biases the choices that rule 1 protects.
