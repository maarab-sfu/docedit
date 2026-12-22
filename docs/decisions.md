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

## 2026-12-18: After checking the sources

The sources were checked on 2026-12-17 against their dataset cards, repos and the DocTwin paper (arXiv 2612.17277, HTML v1). Differences from the brief were reported and the choices below were approved.

**D28. Download only what is needed.** DocTwin is 55 GB. We take `bench/` (9.0 GB), `train/` (13.6 GB) and `models/doctwin-det/` (0.06 GB). We skip the Qwen3-VL model (18 GB), `viewer/` (a second copy of bench in another format) and `aiforge/recovered.tar`. Every source is pinned to a full commit hash in `src/docedit/data/download.py`. *Why:* to save 30 GB, and so the data cannot change under us.

**D29. Pinned versions.** AIForge-Doc v1 is pinned at v1.0.2 (`2f75862`), the current release. It keeps the images, masks and splits of v1.0.1 and corrects the box documentation. AIForge-Doc v2 is pinned at v2.0.2 (`cc5ba8d`). DocTwin is pinned at `21a7d57`. v2's genuine pages exist only in the "full package" zip on Google Drive. When the zip's `dataset_info.json` is older than 2.0.2, its `metadata.jsonl` is not used and the Hugging Face copy is used instead, as the card says.

**D30. Replaces D5. The v2 final test is the 602 rows marked `testing` in `cross_generation_split.csv`.** These v2 forgeries use pages from v1's test split. The card's protocol is to train on v1 training data and test on these rows. v1's test pages therefore leave our training and validation data. The shared-page check enforces this. *Why:* it is the dataset authors' protocol, so our numbers can be compared with others.

**D31. Confirms D3, with a caveat. Ideogram v2 is the validation generator.** v1 has 403 Ideogram forgeries and 3,567 Gemini forgeries. Validation intervals will be about ±0.04 AUC. Holding out Gemini instead would leave only 403 v1 forgeries for training. In v1's metadata, Ideogram is labelled `qwen-inpaint`. The card calls this label "historical". The converter maps it to `ideogram-v2`, and a test checks that it is never read as Qwen-Image-Edit.

**D32. Replaces the reproduction target in D9.** The paper gives no per-corpus scores for the held-out generator. Table 5 gives DocTwin-Det's detection AUC per corpus, with generators and edit types pooled: CORD .816, SROIE .893, WildReceipt .878, XFUND .867, Ghega .877 (DocILE .850 is out of reach). The week 1 check is to match these five within about 2 points. They will be checked against the PDF first. The same table has TruFor per corpus, which checks our TruFor wrapper. Our own held-out number without DocILE is reported separately and marked "not comparable to 0.665".

**D33. Detection AUC follows DocTwin's scoring code.** The paper says only that each forgery is "ranked against its own twin", per scope × generator cell, with the six cells averaged. We copy the exact formula from DocTwin's scoring script (Apache-2.0) and record it here before `evaluate.py` is used.

**D34. TruFor runs on CPU through its own Docker image.** It pins Python 3.7, PyTorch 1.11 and CUDA 11.3, which do not support the RTX 5060 Ti. If it does not run within half a day, we drop it and cite its Table 5 numbers instead.

**D35. The clean false-positive starting point is 6.8%, not 6.1%.** Table 3 gives FAR .061 at threshold 0.5 without saying which genuine pages it covers. Table 4 gives 6.8% on untouched genuine pages and 4.5% on resized ones. We use 6.8%, the stricter number for "clean". CLAUDE.md is updated to match.

**D36. Ghega is DocTwin's sixth source corpus.** It was missing from the brief. It is not in AIForge-Doc, so it cannot cause overlap. It gets its own row in every report, and its licence is checked before any Ghega page is shown in public.

**D37. DocTwin-Det weights are for evaluation only.** No licence is stated for the weights. They are never redistributed, never served and never put in the Docker image.

**D38. All of DocTwin-Bench is locked, including its FLUX.2-klein part.** Only the rule 4 check runs on it before week 3. DocTwin's own AIForge-Doc score (0.769) was measured on v1.0.0's test split (812 forgeries; v1.0.2 has 781), so we do not try to reproduce it.

**D39. The DocTwin-Det overlap trap still applies.** The weights were not trained on AIForge-Doc. But they were trained on the training splits of CORD, XFUND, WildReceipt and DocILE, and v2 draws pages from the same corpora. The shared-page hashes flag v2 pages that match DocTwin-Train, and those pages are reported separately when DocTwin-Det is scored.

**D33, resolved (2026-12-18). Detection AUC, as defined in DocTwin's `eval/metrics.py` (commit `40dd38a`, read only, not run):**
- A *cell* is one edit type (F1, F2 or F3) × one generator. Each forgery in the cell brings its own matched twin from its negative pool: the untouched original for F2 and F3, the resized original for F1. Forgeries without a twin are left out.
- Cell AUC is ordinary ROC AUC (`sklearn.metrics.roc_auc_score`) over the cell's forgeries plus one twin row *per forgery*. A twin shared by several forgeries appears once for each of them.
- The headline ("Avg") is the unweighted mean of the cell AUCs. "Held-out" (0.665) is the mean over the F2 and F3 cells of Qwen-Image-Edit.
- The per-corpus AUC (Table 5) uses the same rule on every forgery from one corpus, with all cells pooled.
- The 95% interval is a bootstrap with 2,000 draws, resampling pages (`boot_group`, else `doctwin_id`).
- The paired win rate (forgery score > twin score, ties count 0.5) is reported separately. It is not the AUC.

`evaluate.py` implements exactly this, and a unit test checks it against hand-computed values. *Why:* the reproduction check is only meaningful if the metric is identical.

## 2026-12-18: Manifest additions and the v2 converter

**D40. The manifest gains `edit_scope` and `twin_id`.** `edit_scope` uses one vocabulary for every dataset: `single-field-splice` (DocTwin F2 and all AIForge-Doc forgeries), `multi-field-splice` (F3) and `page-regen` (F1). `twin_id` names the genuine image that an edit is scored against. It must be genuine and on the same page. *Why:* DocTwin's AUC scores each forgery against its own twin, and an F1 forgery's twin is the resized original, not the untouched one. So the link must be stored, not inferred from `page_id`. Per-scope reporting is required by rule 7.

**D41. The v2 converter keeps only the final test rows.** Each of the 602 cross-generation test forgeries becomes an edited row plus its genuine twin, all with split `test`. The 2,464 other v2 rows never enter a manifest. *Why:* v2 is used only for the final test (D30), so other v2 rows have no role.

First real numbers (not results, just data facts): 602 forgeries and 602 twins on 600 pages. Corpora: WildReceipt 260, CORD 197, XFUND 84, SROIE 61. 38 genuine twins are pure greyscale and no forgery is, which confirms the colour shortcut. 153 test forgeries use CORD *training-split* pages and 66 use XFUND *training-split* pages, which DocTwin-Train also draws on, so the shared-page check is expected to drop some DocTwin-Train pages.

## 2026-12-18: DocTwin converter

**D42. The manifest gains `damage`, default `none`.** DocTwin's F1 twins and resampled genuine pages get `resample1024`. Step F's damage variants will use the same column. *Why:* the false-positive baseline (D35) is on untouched pages, so untouched and resampled genuine pages must be told apart. Rule 8 is also checked by comparing `damage` across labels.

**D43. DocTwin rows come from the tables DocTwin itself uses.** Bench rows come from `eval/test.json`, filtered to `core_entries.txt` (7,624 rows). Train and val rows come from `train/v2/{train,val}.json`. Twins come from the bench table's own `twin_id`. Train entries for F1 use the resampled original. *Why:* our rows then match what DocTwin scored, which the rule 4 reproduction needs.

Data facts, without DocILE (no pixels are shipped):
- Left out: 1,639 bench rows, 9,775 train entries and 1,117 val entries.
- Kept: 13,623 rows. Test (bench, locked): 1,045 pages, 4,398 forgeries, 1,587 genuine images. Train: 1,999 pages, 3,994 forgeries. Val: 238 pages.
- DocTwin-Train shrinks from 8,139 to 1,999 pages. AIForge-Doc v1 becomes our main training source.
- **The colour shortcut is in DocTwin too.** 16.9% of genuine images are pure greyscale, against 0% of forgeries. The brief flags this only for AIForge-Doc. Greyscale reporting applies to every dataset. DocTwin-Det's published scores may partly rely on colour.

## 2026-12-18: Shared-page thresholds rechecked on real pages

**D44. Replaces the thresholds in D25. Match if the SHA-256 is identical, or dHash ≤ 0.19 and pHash ≤ 0.30.** This was checked on DocTwin train and val against DocTwin-Bench and the v2 test set: 7,638 images against 7,189, before v1 arrived.
- Nearest-neighbour distances are bimodal. Copies sit at pHash 0.00–0.18, and most are under 0.04. Different pages sit at 0.40 and above.
- A visual check of the sparse middle band found **true copies that the synthetic thresholds missed**: a WildReceipt photo at pHash 0.21 and dHash 0.08, a CORD receipt photo at dHash 0.12–0.13, and a stock-photo receipt at dHash 0.127.
- On real pages, dHash separates better than pHash. No image has its nearest test image between dHash 0.18 and 0.20, and every image above that gap has pHash ≥ 0.28.
- XFUND forms re-filled on the same template sit inside the copy zone (dHash 0.12–0.16). No hash can tell them apart from copies, so they are dropped. That is the cautious side, given that a missed copy leaks the test.
- Cost: 289 pages dropped instead of 286. The three extra pages are one true WildReceipt copy and two re-filled XFUND forms.
- Synthetic tests still pass. The report now includes a dHash histogram too.

Preview facts, before v1:
- 272 of the 600 v2 test pages (45%) also appear in DocTwin's train or val data. The DocTwin-Det overlap trap (D39) is large.
- DocTwin's own split leaks too: at least one DocTwin-Bench page also appears in DocTwin-Train.

## 2026-12-18: v1 converter and the full shared-page check

**D45. v1 converter.** Only v1's `training` split is used. Its `testing` pages are the pages of the v2 final test (D30). Ideogram v2 forgeries go to validation (D31). The 4 pages edited by both tools go to validation as a whole (D6). Pages are identified by the full `page_sha256`. A truncated hash collided in a unit test, so the full hash is kept.

**D46. Full shared-page check, run once with the D44 rule.** Command: `python -m docedit.data.shared_pages --manifest data/manifests/aiforge-v1.parquet data/manifests/aiforge-v2.parquet data/manifests/doctwin.parquet --data-root data --out-manifest data/manifests/all_clean.parquet --report-dir results`. Report: `results/shared_pages.json` and `results/shared_pages_pairs.csv`.
- 14,016 training and validation images were compared with 7,189 test images.
- **916 pages (2,203 images) were dropped**: 627 v1 pages (SROIE 272, WildReceipt 194, CORD 102, XFUND 59) and 289 DocTwin pages.
- **300 of the 600 v2 test pages** and 525 DocTwin-Bench pages had a copy in training or validation data.
- Review of the 57 pages that were kept but had a near miss: every one checked by eye was a *different* receipt from the same shop, or a form on the same template. Examples: Evergreen Light No. 142507 vs No. 139110, and Unihakka receipts with different dates and items. No copy was found among them. The rule stands.

**Known limit: same-shop receipts.** SROIE has many receipts from the same shops, and some of those shops appear in both training and test data. These are different pages, so the shared-page rule allows them. But they share printer, font and layout, which may make the test slightly easier than a truly new shop. This is reported as a limitation, not fixed.

After the check, the Ideogram validation set shrinks from 327 to **245 forgeries**. Validation intervals will be wider than the ±0.04 expected in D31.

## 2026-12-18: Final splits and the test lock

**D47. Near-duplicate pages are grouped across collections, and a group that spans train and val moves to val as a whole.** Grouping uses the D44 rule on all train and val images, closed by union-find. Command: `python -m docedit.data.splits --manifest data/manifests/all_clean.parquet --out-manifest data/manifests/splits.parquet --results results`. Report: `results/splits.json` and `results/splits_moved_to_val.csv`.
- 4,489 train and val pages form 3,068 groups. The largest has 14 pages (WildReceipt), so there are no runaway chains.
- 259 groups spanned train and val. 274 train pages moved to val (v1 144, DocTwin 130).
- Before this step, 125 of the 243 Ideogram validation pages had a copy in training, mostly in DocTwin-Train.

*Why move to val, not to train:* moving to train would cut the Ideogram set (our only unseen-generator stand-in) roughly in half. Moving to val keeps all 243 Ideogram pages and loses no data: the moved pages are scored as in-distribution validation. Training loses about 7% of its pages. *Why it matters:* rule 5 is about pages, and a copy of a page under another `page_id` is still the same page.

After this step: train has 2,167 Gemini and 3,211 FLUX.2-klein forgeries. Val has 243 Ideogram, 146 Gemini and 724 FLUX.2-klein forgeries.

**D48. The test split is locked.** `results/test_lock.json` holds the digest of the 7,189 test rows (1,645 pages, 5,000 forgeries), locked on 2026-12-18. The digest covers every column, including each file's SHA-256, so any change to the rows or the pixels breaks it.
- `splits.load_split` refuses the test split unless `final=True`, and then checks the digest. `evaluate.py` (step G) must load data through it.
- `write_lock` never replaces a lock with a different digest.
- The digest is also written in `tests/test_splits.py`, so a change needs edits in two files and fails CI otherwise.
- Only train and val may change later (for example the week 2 generator). The test may not.

Data fact: **698 of 1,587 genuine DocTwin-Bench images (44%) are pure greyscale, against 0 forgeries.** In the v2 test it is 38 of 602 (6%). The greyscale reporting rule matters most on DocTwin-Bench.

**D49. Photo print list.** `results/photo_print_list.csv` lists 50 test pages: 25 from v2 (GPT-Image-2) and 25 from DocTwin-Bench (Qwen-Image-Edit). For each page, print the untouched genuine twin and one splice forgery: 50 genuine and 50 edited prints. Pages are drawn by a fixed hash order on `page_id`. Page-regen forgeries are left out because their twin is resampled, not untouched. *Why paired:* genuine and edited prints of the same page differ only in the edit, so print and photo conditions cannot become a clue (rule 8). *Why only held-out generators:* the photos are part of the final test. Prints are for private photographs only and are not published.

## 2026-12-18: Damage set

**D50. Damage is applied in memory when an image is loaded, never saved.** Code: `docedit.damage.ops.apply_damage(img, boxes, name, page_id)`. Random settings come from `sha256(page_id | damage name)`. *Why:* the locked test files stay exactly as they are, nothing extra is stored, and seeding by page (not by image) gives a genuine page and its edited copies identical settings (rule 8). All source images are PNG, so a clean page carries no earlier compression that genuine and edited pages might differ in.

**D51. The evaluation damage set is fixed now, before any model is scored:** `none`, `jpeg90`, `jpeg75`, `jpeg50`, `webp80`, `webp50`, `resize0.75`, `resize0.5`, `resize0.5+jpeg75` and `screenshot`. Each one is also scored on its greyscale copy, which makes 20 conditions. *Why these:* JPEG and WebP at mild, common and harsh quality. Shrinking by a fixed factor affects small and large pages alike. `resize0.5+jpeg75` stands in for sending a page through a messaging app. Fixing the list before scoring stops us from picking conditions that flatter the model. Pillow 13.0.0 with libjpeg 8.0 and libwebp 1.6.0. Scores must record the codec versions, because other builds encode slightly differently.

**D52. A screenshot is the whole page redrawn at screen scale inside viewer chrome.** The page is 600 to 1,400 px wide on screen (bilinear filtering), with a top bar of 48 to 140 px, a bottom bar of 0 to 120 px, side margins of 0 to 48 px, and a dark or light viewer theme. It is saved losslessly. The page is never cropped, so the edited field is always in the picture. Boxes are mapped through the same scale and offset, rounded outwards. *Why:* a cropped screenshot could cut out the edit and silently change the label.

**D53. The greyscale copy comes last and shares its colour version's settings.** `screenshot+grey` is exactly `screenshot` followed by an exact greyscale conversion. *Why:* the two scores then differ only in colour, which is what the colour-shortcut check needs. Grey goes last because JPEG of a grey image is not exactly grey.

Cost noted by eye on 4 validation pages: WebP takes about 0.5 s on a full-size DocTwin page (2480 × 3508). Other steps take 30 to 60 ms. Evaluation will load images in parallel workers.

Visual check (`python -m docedit.damage.preview --manifest data/manifests/splits.parquet`, val only): boxes stay on the edited field under every condition. Photo simulation is not in the week 1 set. It is the second thing to drop if time is short, and real phone photos come in week 3.

## 2026-12-18: evaluate.py and the DocTwin-Det wrapper

**D54. Bootstrap groups live beside the manifest.** DocTwin-Bench pages that belong to one document share a `boot_group` (1,424 bench pages without DocILE fall into 1,398 documents). DocTwin's intervals resample whole documents, so ours do too. The groups are stored in `data/manifests/doctwin_boot_groups.parquet`, written by the DocTwin converter. Other pages are their own group. *Why not a manifest column:* adding a column would change the locked test rows (D48). Point estimates do not depend on groups, only intervals do.

**D55. Metrics are checked against DocTwin's own code.** `docedit.metrics` follows `eval/metrics.py` (D33): matched twins (a shared twin counts once per forgery), rank-based AUC (equal to scikit-learn's, checked on random data with ties), the same bootstrap draws (`random.Random(0)`, sorted groups, 2,000 draws). A unit test copies DocTwin's `matched` and `bootstrap` functions (Apache-2.0, credited) and checks that our AUC and interval are *identical* on random multi-page benches. A hand-computed cell (AUC 12.5/16, win rate 2.5/4) is also tested. Additions of ours, labelled as such in reports: an interval for macro AUC (a joint bootstrap that resamples groups once per draw for all cells), and the share of genuine pages flagged, with an interval.

**D56. DocTwin-Det wrapper.** The joint network is copied from DocTwin's `train/model.py` (Apache-2.0, credited in the file) with unchanged parameter names, so checkpoints load strictly. Preprocessing and score copy `run_doctwin_det.py`: squash to 512 × 512 with PIL bilinear, ImageNet normalization, score = `sigmoid(cls_logit)` (the runner passes this score explicitly, so its `max`-over-map default does not apply). Checkpoints load with `weights_only=True`, so no pickled code runs. On 6 real validation pages our scores equal those of DocTwin's own code exactly (difference 0.0), and a data-marked test keeps checking this.

**D57. How evaluate.py guards the test split.**
- `--split test` needs `--purpose rule4` or `--purpose final`, and the test lock must match (D48).
- `rule4` allows only DocTwin-Det, only the `doctwin` dataset, only undamaged pages (rule 4).
- `final` must score the whole test split, and runs once per model: `results/test_runs.jsonl` logs every test-split run, and a second `final` run of a model is refused (rule 3).
- Every report records the git commit, whether the tree was dirty, the digest of the scored rows, the model's checkpoint hash, and the Pillow, libjpeg, libwebp and torch versions.
- When DocTwin-Det is scored, test pages with a copy in DocTwin's own train or val data are reported as a separate stratum (D39). There are 275 such pages.
- "Genuine pages flagged" is reported for untouched genuine pages (the D35 baseline) and for all genuine pages, including DocTwin's resampled ones.

CI now installs CPU PyTorch, so the wrapper tests run there too.

**D58. TruFor runs in process on the GPU, not in Docker on CPU (changes D34).** DocTwin ran TruFor the same way (`eval/baselines/run_trufor.py`): TruFor's own network from `test_docker/src` (commit `ae54475`), on a current PyTorch, at native resolution, score `sigmoid(det)`. Weights: `TruFor_weights.zip`, MD5 `7bee48f3476c75616c3c5721ab256ff8` as published (SHA-256 `953f1f7e…`). The checkpoint loads with `weights_only=True`; only numpy scalar and dtype types are allowed, which carry data, not code. Code and weights stay in `third_party/` and `data/` (D13).
*Why not Docker on CPU:* the image pins PyTorch 1.11 with CUDA 11.3, which cannot use this GPU. On CPU a full page would take tens of seconds and need more than this machine's 15.6 GB of RAM.

Two changes so that large pages fit in 16 GB. Each changes only float rounding:
- Attention is computed in chunks of queries. The original builds one matrix of about 18 GB on a 2480 × 3508 page. Softmax is per query row, so chunking gives the same output. A unit test checks this against TruFor's formula.
- cuDNN is on, deterministic, without autotuning, and TF32 is off. TruFor's config turns cuDNN off, and the fallback convolution then needs a 20 GiB workspace. With TF32 left on, scores moved by up to 0.0022, so it is off.
- Check: on 8 validation pages, scores with these changes differ from TruFor's original settings by at most 9e-8.

**Open: the largest pages still do not fit.** The limit is about 7 MP. Pages at or under 7 MP: v2 test 83%, DocTwin-Bench 48%, v1 val 55%, DocTwin val 40%. The largest page is 35 MP. How to handle bigger pages is not decided yet.

**D59. TruFor: pages over 7 MP are shrunk to 7 MP, and every report adds a native-size row.** Decided with the user on 2026-12-18, closing the open point in D58. A page over 7,000,000 pixels is resized to that area, keeping its shape (bicubic, as in DocTwin's runner fallback). The limit applies to the page *after* damage, so a screenshot (at most 1,400 px wide) is never shrunk. `evaluate.py` records every image's size after damage and a `shrunk` flag. When any image of a dataset was shrunk, the report adds:
- `shrunk`: images and pages affected;
- `native_size_only`: the full report again, on pages where *no* image was shrunk. Whole pages are left out, so a forgery and its twin are always treated the same (rule 8).
*Why:* TruFor's authors warn that Noiseprint++ is sensitive to resizing. Scores on shrunk pages are therefore a weaker test of TruFor, and are shown separately rather than mixed in silently. The alternatives were to score only pages that fit (more than half of DocTwin's pages left out) or to drop TruFor.

GPU memory is capped at 92% while TruFor runs. Without the cap, Windows spills GPU memory into system RAM and a run crawls instead of failing.

**Cost to plan for.** On a 20-page smoke run (val, dev only, not a result), TruFor took about 2.8 s per undamaged image, because of the large DocTwin pages. All 20 damage conditions would take about 20 hours on validation, and about 5 hours per condition on the test set. TruFor's test conditions must therefore be chosen before week 3, together with D2.

## 2026-12-18: Rule 4 reproduction

**D60. DocTwin-Det's published per-corpus scores are reproduced within 0.05 points.** We checked the targets against the paper's PDF (arXiv 2612.17277v1). Table 5 (page 19) gives detection AUC by corpus, "all scopes and generators pooled within a corpus, each against its own matched negatives", mean of three seeds. Its DocTwin-Det row matches D32. DocILE (0.850) is not a target (D9).

The single rule 4 run (`results/test_runs.jsonl`): released weights, seeds 0, 1 and 2, DocTwin-Bench without DocILE (5,985 images), undamaged. Summary: `results/rule4_reproduction.json`, made by `python -m docedit.summarize rule4` from the three per-seed reports.
- Mean of three seeds against the paper: CORD 0.8165 (0.816), SROIE 0.8929 (0.893), WildReceipt 0.8779 (0.878), XFUND 0.8670 (0.867), Ghega 0.8772 (0.877). Largest gap 0.05 points, against a tolerance of 2. **evaluate.py reproduces the published scores.**
- Numbers the paper reports *with* DocILE, so not comparable, kept for the record: held-out macro 0.695 (paper 0.665), mean of all cells 0.879 (paper 0.873), untouched genuine pages flagged 7.7% (paper 6.8%), all genuine pages flagged 6.9% (paper FAR 6.1%). The FAR in Table 3 is on all genuine twins at threshold 0.5. The 6.8% in Table 4 is on untouched originals only.
- Only 3 DocTwin-Bench pages have a copy in DocTwin's own train or val data.

Provenance note: all three runs used commit `90bfe2c`, with no code changes. Seeds 1 and 2 are marked `dirty` because seed 0 had already written its report into `results/`. `evaluate.py` now reads the git state at the start of a run and ignores `results/`.

This run is not used to make any choice about our model (rule 4).

## 2026-12-18: Week 1 baselines on validation (D1)

**D61. DocTwin-Det under damage, on validation.** Released weights, seeds 0, 1 and 2, all 20 damage conditions (D50-D53), commit `18cde2b`, clean tree. Per-seed reports: `results/doctwin-det-s{0,1,2}_val_dev.json`. Summary: `results/doctwin-det_val_damage.json`, made by `python -m docedit.summarize damage --model doctwin-det`. Numbers below are means over the three seeds.

What the validation data can and cannot say about DocTwin-Det:
- **AIForge-Doc v1 (Gemini, Ideogram) is a fair unseen-generator check.** DocTwin-Det never saw these generators.
- **DocTwin val is not.** Of its 1,234 images, 492 come from DocTwin's own training table (moved to val by D47) and 742 from DocTwin's val table, which likely chose the checkpoint. The generator, FLUX.2-klein, is DocTwin-Det's training generator. Its clean AUC there (0.969) is in-distribution and is not a baseline for the research question.
- Some v1 genuine pages may be copies of DocTwin-Train pages (shared corpora, D39). We did not split them out on validation.

Findings:
1. **Damage does not raise false alarms. It lowers all scores.** Untouched genuine pages flagged at threshold 0.5: clean, v1 10.4% and DocTwin 7.9%. Under each colour damage the rate is the same or lower; the highest is resize0.75 on v1 (9.9%). So the "flagged after damage" target is set by the clean rate for this model.
2. **Compression hurts detection.** v1 macro AUC: clean 0.656, jpeg75 0.600, jpeg50 0.588, webp50 0.588, resize0.5+jpeg75 0.564. Resizing alone and screenshots cost little (0.630-0.644). On DocTwin's own generator, jpeg50 drops AUC from 0.969 to 0.696.
3. **Greyscale nearly removes the signal.** Grey copies: v1 macro AUC 0.534, DocTwin 0.597, with 1.5-2.4% flagged. The model leans heavily on colour. This is the colour trap in CLAUDE.md, seen in a model that was not trained on AIForge-Doc.

*Why it matters for week 2:* the clean false-alarm rate and the grey and compressed AUC are the gaps to close. Random damage and grey copies during training (week 2) target findings 2 and 3 directly.

**D62. DocTwin-Det CPU time per page.** `results/cpu_timing_doctwin-det-s0.json` and `..._2threads.json`. Batch 1, 100 hash-ordered validation pages after 5 warmup pages, median page 8.7 MP, Ryzen 7 8700F, torch 2.11. Read PNG + preprocess + model:
- 8 threads: median 283.9 ms, p90 328.5 ms. By step: decode 44.1, preprocess 38.6, model 200.8 ms.
- 2 threads: median 473.9 ms, p90 572.4 ms, model 397.9 ms.
- An earlier 8-thread run gave a median of 302.6 ms, so run-to-run spread is about 20 ms.
A small cloud CPU will have 2 to 4 cores. The 2-thread number is the closer guide for the live service.

**D63. Targets confirmed with the user (2026-12-18), with two changes.** Written into CLAUDE.md and `rules.md`.
- **CPU time is measured on 2 threads.** A small cloud CPU has 2 to 4 cores, so 8 threads would overstate our speed. DocTwin-Det takes 474 ms (D62), so it misses this target.
- **New target: AUC of 0.65 or higher on greyscale copies.** Flag rates alone hide the failure in D61: damage lowers every score, so fewer pages are flagged because less is detected.
- The AUC baselines are our runs without DocILE (D60), so they compare like with like. "After damage" means the highest flag rate of the 19 conditions other than clean, plain greyscale included.
- The flag-rate targets hold at the threshold frozen on validation. Raising the threshold alone can meet them, so they count only together with the AUC targets.

## 2026-12-18: Week 2 starts (plan approved)

**D64. Training: DocTwin-Det's recipe, epochs chosen on the training generators only.** Code: `docedit.train`, one config per run in `configs/`. Command: `python -m docedit.train --config configs/r0_baseline.json --seed 0`.
- **Recipe copied, not tuned.** Settings come from the `args` stored in DocTwin-Det's released checkpoint and match DocTwin's `configs/doctwin_det.json`: EfficientNet-B0 (ImageNet weights from timm), joint head, squash to 512 px, flips (horizontal 0.5, vertical 0.1), loss `BCE + 2 × (BCE + Dice)` with the map term on edited pages only, AdamW (lr 1e-4, weight decay 1e-4), cosine over 40 epochs, batch 16, bf16, early stop after 10 epochs without a gain in validation AUC. Page-regen (F1) edits are included, as in DocTwin's `build_manifest_v2.py`. *Why:* R0 then differs from DocTwin-Det only in its data, so a gain or loss in R0 is about the data.
- **The best epoch is chosen on validation pages of the training generators** (`select_val`, plain image-level AUC as in DocTwin). Ideogram, the held-out generator (rule 2), is never used during a run. It only compares finished runs, through `evaluate.py`. *Why:* choosing epochs on Ideogram would make it less of an unseen generator.
- **Pages are read from 512 px copies** (`docedit.data.cache`, `data/cache/sq512/`, keyed by SHA-256). They are made the way DocTwin made `train/v2_512`, and are identical to what `evaluate.py` feeds the model: checked on 5 validation pages, difference 0.0. Only train and val rows can be cached.
- 1,305 genuine images have identical bytes in DocTwin and v1 (the same source page). Each such pair sits in one split (D47), so nothing leaks. When both datasets are trained on (R1), these pages count twice.
- Weights stay in `data/runs/` (never committed). The config, data counts and the epoch log go to `results/train/{run}.json`.
- Speed: images and weights use the `channels_last` memory layout. It changes no maths and raised measured training speed from 65 to 82 images per second. An epoch of R0 then takes about 80 s; the first is slower because Windows starts the loader workers.
- Differences from DocTwin's run, kept on purpose: no DocILE (D9), our cleaned splits (D44, D47), and current timm/torch versions.

## 2026-12-19: R0 results

**D65. R0 (DocTwin-Det's recipe on our data) scored on validation.** Seeds 0-2, all 20 conditions, commit `38442e0`, clean tree. Summary: `results/r0_val_damage.json` (`python -m docedit.summarize damage --model r0`); DocTwin-Det for comparison: `results/doctwin-det_val_damage.json`. Means over seeds.

**R0 had about a fifth of DocTwin-Det's training data.** DocTwin's training table (`train/v2/train.json`) has 12,579 pages, 9,775 of them DocILE (78%). DocILE forgeries are 15,442 of its 19,436. We have no DocILE pixels (D9), and the shared-page check dropped 289 more DocTwin pages (937 images). R0 trained on 5,467 images, 3,211 of them forgeries. This was allowed for in CLAUDE.md ("Everything must work without it"), but its size was not stated before.

Main score (D64 plan): Ideogram AUC, mean over 20 conditions, per seed:
- DocTwin-Det: 0.5705, 0.5755, 0.5744 (mean 0.574).
- R0: 0.5876, 0.5851, 0.5910 (mean 0.588).

By condition, on AIForge-Doc v1 (fair to both: neither model saw Gemini or Ideogram):
- **Clean: R0 is worse.** Ideogram AUC 0.619 vs 0.675; genuine pages flagged 13.2% vs 10.4%.
- **Compressed and greyscale: R0 is a little better.** Ideogram on grey 0.585 vs 0.543; jpeg50 0.596 vs 0.567.
- **False alarms are worse everywhere.** Highest after damage: 17.3% (webp80) vs 9.9%.
- The DocTwin val column favours DocTwin-Det, which trained on 492 of those images (D61), so it is not used to compare.

Reading, kept as hypotheses until a run tests them: the clean drop and the extra false alarms fit having a fifth of the data. Why R0 depends less on colour is not known.

*Consequence:* R0, not DocTwin-Det, is the baseline that R1-R3 are compared with, because they share its data. DocTwin-Det stays as a reference row.

**D66. R1 adds Gemini; genuine pages follow their edits' generator.** Config: `configs/r1_gemini.json`. R1 trains on R0's data plus AIForge-Doc v1's Gemini forgeries and their genuine pages: 9,801 images instead of 5,467.
- `select_rows` now keeps a genuine page only if one of its edited copies comes from a listed generator. Before this, R1's epoch choice would also have used the 241 genuine v1 validation pages whose only edits are Ideogram. Now Ideogram, forgeries and twins alike, is never seen during a run. R0's rows are unchanged by this (5,467 train, 1,234 select-val), so R0 stays valid.
- **R1 changes two things at once:** a new generator and 79% more training images (67% more forgeries). We cannot add the same amount of FLUX data as a control, because all our FLUX pages are already used (D65). R1's result is reported with this caveat.

**FLUX.2-klein-4B test, one field (2026-12-19).** Weights: `data/raw/generators/FLUX.2-klein-4B`, revision `e7b7dc2`, Apache 2.0, ungated; separate venv `.venv-gen` (torch 2.11, diffusers 0.43). Code: DocTwin's own `render_page` (`third_party/`, never committed), with the new value set to the old one, DocTwin's defaults (`tight-upscale`, 4 steps, guidance 1.0). One DocTwin validation page, field "33-869 A":
- Nothing outside the box changed. Inside, 7,217 of 7,232 pixels changed.
- **The redraw failed:** the text came out as "333-69", and the box lost its paper texture, which is a visible clue.
- GPU memory reached 16.0 GB, the size of the card. Generation used about 17 s per field.
*Consequence:* the 200 redrawn fields need DocTwin's OCR read-back check with retries, as DocTwin used, and model offload to fit memory. They are designed after R1.

**D67. Redraw timing test, 20 validation fields (2026-12-19).** Tesseract 5.4.0 (UB-Mannheim build) and `pytesseract` in `.venv-gen`. Script: `private/redraw.py` (git-ignored). Fields: the family A plan field of each page, kept only if Tesseract reads the original at a ratio of 0.85 or more: 200 of 221 validation pages and 500 of 591 training pages qualify. R1 was stopped between seed 0 and seed 1 for this test, so no seed shared the GPU and no seed was resumed.
- **Speed:** with model offload, 60-100 s per render (8 renders), far too slow. Without offload, 0.6-0.8 s per render, peak GPU memory 16.3 GB. The 17 s in the first test was start-up. All 1,400 planned renders take under an hour, so cost no longer limits the design.
- **Pass rate:** 40 of 40 renders pass DocTwin's checks, 37 on the first try.
- **By eye (contact sheet, not committed):**
  - On clean, digital forms, "same" redraws are hard to tell from the original.
  - On photographed receipts the box comes back lighter and flatter, with sharper text. This is a visible patch, likely the same kind of trace DocTwin's own FLUX forgeries carry.
  - "Same" is not always the same text. The plan's value comes from DocTwin's OCR: for a field that reads "123,000" the plan says "123,00", and the "same" render drops a zero.
  - The 0.85 OCR ratio lets one-character errors pass ("dispersivo" rendered as "dspersivo").
- The texture-ratio statistic in the plan did not work (originals score 6.2, the same as renders): it measures text edges, not paper grain. It is dropped.

**D68. Redraw plan approved (2026-12-19), with exact text matching.** Plan: `docs/redraw_plan.md`.
- **Field selection:** a field is used only if Tesseract reads the original *exactly* as the plan's value (after DocTwin's whitespace and case normalisation). This replaces the 0.85 ratio. It removes fields where DocTwin's OCR misread the original, so a "same" render really keeps the text (D67: "123,000" planned as "123,00"). Kept: 200 of the first 252 validation pages, 500 of the first 669 training pages, in hash order.
- **Test renders (validation) must read back exactly.** Otherwise they are retried, up to DocTwin's 3 retries, then dropped. Training renders keep DocTwin's 0.85 ratio: in DocTwin's ablation, training without its OCR check did not hurt (held-out 0.687 against 0.665).
- **Manifest:** `python -m docedit.data.redraws` builds `data/manifests/redraws.parquet` from the render logs. Renders are `doctwin` rows with generator `flux.2-klein-4b-same` or `flux.2-klein-4b-changed`, paired with the page's untouched genuine image. Validation pages also carry DocTwin's own F2 forgery of the same field as a reference cell. Test pages are refused. `splits.parquet` and the test lock are not touched.
- **Training:** a config can list `extra_manifests`. Their rows join `splits.parquet` by split, and a twin shared by both is kept once. R3 (`configs/r3_redraw_same.json`) and its control R3c (`configs/r3c_redraw_changed.json`) choose epochs on R0's validation pages, so the 200 validation redraws are never seen during a run.
- The renderer stays in `private/` (git-ignored). The repo has only the manifest builder, which makes no images.

**D69. R1 (+ Gemini) results (2026-12-19).** Files: `results/train/r1-s{0,1,2}.json`, `results/r1-s{0,1,2}_val_dev.json`, `results/r1_val_damage.json`. Same recipe as R0 (D64). Training adds AIForge-Doc v1 Gemini forgeries and their genuine pages: 9,801 images, 3,764 pages (R0: 5,467). Epochs chosen on validation pages of FLUX and Gemini only; Ideogram never seen.
- Best epochs 22, 38, 38. Seed 0 stopped early at epoch 33. Select-val AUC 0.946, 0.955, 0.955.
- **Main score (Ideogram AUC, mean of 20 conditions): 0.608** (seeds 0.597, 0.610, 0.619). R0: 0.588 (0.585 to 0.591). Every R1 seed is above every R0 seed.
- Ideogram clean 0.684 (R0 0.619). Ideogram greyscale 0.586 (R0 0.585): **no gain on greyscale.**
- Gemini: 0.968 clean, but 0.545 on greyscale and 0.741 averaged over the 20 conditions. The model learned Gemini's colour trace, which damage and greyscale remove.
- Genuine pages flagged at threshold 0.5, v1: 6.4% clean (R0 13.2%), worst damage 6.9% (screenshot; R0 17.3%, webp80). DocTwin: 7.5% clean, worst 8.0%.
- **Caveat:** R1 changes two things at once, a new generator and 79% more images. It does not show which one helped.
- Seeds ran on three commits (1d2f5ff, 23c8d36, 2f79214). The changes between them touch only redraw code and the optional `extra_manifests` key, which R1 does not use. All three train on the same rows (digest `f30ad908...`) and none was dirty.
- **Consequence:** R1 becomes the baseline for R2 and R3. Greyscale stays the main weakness (target 0.65).

**D70. Redrawn fields rendered and scored (2026-12-19).** Files: `results/{doctwin-det,r0,r1}_redraw_val.json` and the per-seed `*_redraw_val.json` reports.
- **Renders:** 1,400 attempted. Validation: 192 of 200 "same" and 159 of 200 "changed" pass, 154 pages have both. Training: 499 "same", 482 "changed". Most validation failures are the exact read-back rule (D68).
- **Memory fix:** the text encoder and transformer together need about 16 GB, so with other apps open Windows spilled into system RAM (30 s per render). The renderer now encodes each 50 fields' prompts with only the text encoder on the GPU, then renders with only the transformer. 6 re-rendered images were identical to the pixel. GPU memory 8.4 GB, 0.5-2 s per render, 44 min in all.
- **Matched AUC, clean (mean of 3 seeds):**

| | DocTwin's FLUX-9B edit (ref) | Same text | Changed text |
|---|---|---|---|
| DocTwin-Det | 0.958 | 0.964 | 0.971 |
| R0 | 0.886 | 0.886 | 0.939 |
| R1 | 0.901 | 0.926 | 0.954 |

- **Greyscale:** all fall to 0.59-0.75. Same 0.595 / 0.678 / 0.664, changed 0.647 / 0.746 / 0.727 (DocTwin-Det / R0 / R1).
- **Paired, on the 154 pages with both versions:** the changed version scores above the same version on 58% (DocTwin-Det), 61% (R0), 63% (R1) of pages, clean. 50% would mean the text does not matter.
- **Answer to the plan's question:** the detectors flag a field mainly because it was generated, not because its text changed. Redrawing a field with its own value is caught about as often as a real FLUX forgery. New text adds a small effect.
- **Caveat:** DocTwin-Det trained on copies of 275 of these pages (genuine images from DocTwin's training table, D61), so its numbers here are optimistic. R0 and R1 never saw these pages.
- **Consequence for R3:** "same" redraws carry the same trace as forgeries, so training on them labelled edited should change little. R3 against R3c still tests this, as planned. Both add to R0, as approved (D68), not to R1.

**D71. R3 and R3c results (2026-12-20).** Files: `results/train/r3{,c}-s{0,1,2}.json`, `results/r3{,c}_val_damage.json`, `results/r3{,c}_redraw_val.json`. Both add redraws to R0 (D68): R3 adds 499 "same" redraws (5,966 images), R3c adds 482 "changed" redraws on the same training pages (5,949). The genuine twins were already in R0. Paused once between runs (no run was resumed mid-way). All runs clean; commits differ only in docs and results.
- Best epochs: R3 38, 34, 36 (select-val AUC 0.941, 0.941, 0.944). R3c 34, 24, 38 (0.937, 0.940, 0.937); R3c seed 1 stopped early at epoch 34.
- **Main score (Ideogram AUC, mean of 20 conditions):** R0 0.588 (0.585-0.591), **R3 0.586** (0.581-0.589), **R3c 0.596** (0.592-0.600).
- Ideogram clean / grey: R0 0.619 / 0.585, R3 0.614 / 0.583, R3c 0.628 / 0.598.
- Genuine pages flagged, v1, clean / worst damage: R0 13.2% / 17.3%, R3 12.7% / 16.3%, R3c 12.9% / 17.7%.
- Validation redraws, clean, matched AUC same / changed: R0 0.886 / 0.939, R3 0.904 / 0.945, R3c 0.898 / 0.944.
- **Reading:** same-text redraws as training signal do nothing for the unseen generator: R3 equals R0 within seed noise. R3c is a little higher than R0 and than R3 in every seed (+0.008), but the gain is small, about the size of R0's seed spread. It fits "more forgeries help a little", not "same-text redraws teach the model something".
- **Consequence:** redraws are not carried into R4. R1's gain (D69) is much larger (+0.020), so a new generator and more data matter more than this signal. The redraw result stays as a finding about what the detector reads (D70).

**D72. R2: random damage in training (approved 2026-12-20).** Config `configs/r2_damage.json`: R1 (D69) plus damage.
- **Mix** (`damage.ops.sample_train_damage`): half the training images get one of JPEG (quality 50-95), WebP (50-90), resize (0.50-0.95) or resize then JPEG, chosen evenly. Independently, 20% get greyscale. Validation images used to pick the epoch are never damaged.
- **Rule 8:** damage is drawn per image from one mix, whatever the label, so it carries no clue.
- **Full size, as in evaluation:** the page is read at full size, damaged with the same `apply_damage` code that `evaluate.py` uses, then squashed to 512 px; boxes move with the page. JPEG on a 512 px copy would be a different damage. Greyscale alone uses the 512 px cache (greyscale and the squash commute to within rounding). With no damage, the loader returns the cached pixels exactly as before (tested), so R0-R3 are unaffected.
- **Held out:** screenshots are never used in training, so the screenshot conditions show transfer to unseen damage.
- **Caveat:** the other validation conditions (jpeg50-90, webp50-80, resize0.5-0.75) lie inside the training ranges. Part of any gain there is from having seen that damage.
- **Speed:** WebP at full size takes about 480 ms per image, the others 50-90 ms. The loader gives 61 img/s with 12 workers (65 with 14), below the GPU's 82, so epochs take about 160 s. 12 workers leave a core for the training process.
- **Memory (same day):** the first start failed in its first epoch ("OpenBLAS error: Memory allocation still failed"). 12 training plus 12 select-val workers, each holding torch, used up Windows' commit limit (36 GB free with other apps open). Fix: a `val_workers` setting (default: same as `workers`, so older configs are unchanged), 2 for R2, and `OPENBLAS_NUM_THREADS=1` for the run. Neither changes what the model sees. No epoch had finished, so nothing was resumed.
- **GPU out-of-memory crashes (same day):** seed 1 failed twice in its first epoch and seed 2 once at start, with "CUDA error: out of memory" or a cuDNN failure, while the GPU held only about 7 of 16 GB. Likely cause: on Windows, GPU memory also needs room in the system's virtual memory, which R2's 14 loader workers keep near its limit. The scores the chain made from seed 1's epoch-0 checkpoint were deleted. Decided with the user: seed 1 is rerun with 8 training workers (`--workers 8`, saved in its run record). This changes only the random order of the damage draws, not the mix. Seeds 0 and 2 used 12.

**D73. R2 (+ random damage) results (2026-12-20).** Files: `results/train/r2-s{0,1,2}.json`, `results/r2_val_damage.json`, `results/r2_redraw_val.json`. Same rows as R1 (digest `f30ad908...`). All runs clean; seeds 0 and 2 on `bf657c0` (12 workers), seed 1 on `c119db0` (8 workers, D72). Means of 3 seeds, compared with R1 (D69).
- Best epochs 36, 33, 37; no early stop. Select-val AUC (undamaged FLUX and Gemini pages) 0.912, 0.910, 0.912 (R1 0.946-0.955).
- **Main score (Ideogram AUC, mean of 20 conditions): 0.642** (seeds 0.645, 0.640, 0.642). R1: 0.608 (0.597-0.619). Every R2 seed is above every R1 seed.
- **Greyscale gains most.** Ideogram grey 0.648 (R1 0.586). Gemini grey 0.796 (R1 0.545). FLUX grey 0.777 (R1 0.649).
- **Clean drops a little.** Ideogram clean 0.663 (R1 0.684). FLUX clean 0.883 (R1 0.943).
- **Held-out damage drops.** Ideogram on screenshots 0.641 (R1 0.690). Screenshots were never used in training (D72), so this is the honest test of transfer to unseen damage, and it is worse. Part of the main-score gain comes from conditions inside the training ranges (D72 caveat).
- **False alarms rise, at the fixed 0.5 threshold.** Genuine pages flagged, v1: 12.3% clean (R1 6.4%), 17.3% worst without screenshots, **32.1% worst (screenshot+grey)** (R1 6.9%). DocTwin: 15.4% clean, 41.0% worst. AUC does not depend on the threshold, but these rates show that screenshots push genuine scores up.
- **Redraws:** the changed version scores above the same version on 57% of the 154 pages (R1 63%). Matched AUC, clean, same / changed: 0.864 / 0.913 (R1 0.926 / 0.954).
- **Reading:** damage in training buys robustness to greyscale and to the damage it saw, at a cost on clean pages, on unseen damage (screenshots) and in calibration. It is a trade-off, not a clear win.
- **Consequence:** R4's design (which parts of R2 to keep, and how much damage) is to be agreed with the user before it runs.

**D74. R2g: greyscale only (chosen by the user, 2026-12-20).** Config `configs/r2g_grey.json`: R1 (D69) plus 20% greyscale training images, nothing else. It tests whether R2's greyscale gain (D73) needs the JPEG, WebP and resize damage, which cost clean pages, screenshots and false alarms.
- Same greyscale share as R2 (20%), so the two differ only in the other damage.
- Greyscale is taken from the 512 px cache, as in R2 (D72), so the loader is as fast as R1's.
- Compared with R1 and R2 on the main score, Ideogram clean, greyscale and screenshots, and genuine pages flagged.

**D75. R2g (greyscale only) results, and models compared at the same false-alarm rate (2026-12-21).** Files: `results/train/r2g-s{0,1,2}.json`, `results/r2g_val_damage.json`, `results/r2g_redraw_val.json`, `results/compare_r0_r1_r2_r2g_val.json` (`python -m docedit.summarize compare --models r0 r1 r2 r2g`). Same rows as R1 (digest `f30ad908...`), all runs clean, best epochs 36, 37, 39. Paused between seeds 1 and 2; no run was resumed partway.
- **Main score 0.634** (seeds 0.639, 0.636, 0.626). R1 0.608, R2 0.642. Paired differences, 95% interval by page: R2g minus R1 +0.025 (0.010 to 0.040); R2 minus R1 +0.034 (0.015 to 0.052); R2g minus R2 -0.009 (-0.021 to 0.003), so R2 and R2g are not clearly different on this score.
- **Greyscale needs only greyscale copies.** Ideogram grey 0.655 (R2 0.648, R1 0.586).
- **Compression needs the other damage.** Ideogram jpeg50: R2 0.641, R2g 0.616, R1 0.604.
- **D73 blamed the wrong part.** It put the screenshot and clean losses on the damage mix. R2g has no such damage and loses the same: screenshots 0.650 (R1 0.690, R2 0.641), clean 0.651 (R1 0.684, R2 0.663). So these losses come with the greyscale copies.
- **False alarms at threshold 0.5:** v1 clean 10.7%, worst 38.3% (screenshot+grey). R2: 12.3% and 32.1%.
- **Why a second comparison:** 0.5 is not the final threshold, and R1 flags few greyscale pages partly because it flags few greyscale edits either. So each model's threshold is set to flag at most 5% of genuine pages, and we count the Ideogram edits it finds (mean of 20 conditions):

| Threshold set for 5% flagged on | R0 | R1 | R2 | R2g |
|---|---|---|---|---|
| Clean pages: edits found | 13.8% | 15.5% | 21.1% | 20.8% |
| Clean pages: worst condition flagged | 6.5% | 5.6% | 12.2% | 20.9% |
| Worst condition: edits found | 12.7% | 15.0% | **18.2%** | 11.8% |

- **Reading:** R2 is the best of the four when the false-alarm target must hold in every condition. R2g pays more for screenshots. All four miss most Ideogram edits at 5% false alarms.
- **Caveat:** the thresholds are set on the same pages they are scored on, so this compares models and is not a final result.
- **Consequence:** R2 already contains everything that helped (Gemini, damage, greyscale), so it is the R4 candidate. Its weak spot is screenshots. Whether to add screenshots to training is the user's choice, because it ends their use as damage never seen in training (D72).

**D76. R4: R2 plus screenshots in training (approved by the user, 2026-12-21).** Config `configs/r4_screenshot.json`. R2 is the best model so far and already holds everything that helped (D75). Screenshots cause its worst false alarms, and the 5% target covers them.
- **One change from R2:** screenshots join JPEG, WebP, resize and resize+JPEG as a fifth kind, chosen evenly. The damaged share stays 50%, so about 10% of training images are screenshots and each other kind falls from 12.5% to 10%. Greyscale stays at 20%.
- **A new layout each time.** Evaluation fixes one screenshot layout per page. In training that would show the same screenshot of a page in every epoch, so the layout is drawn anew. R0-R3 and R2g are not affected.
- **Cost:** screenshots stop being damage the model never saw. Training and validation use the same simulator, so a gain on screenshots shows it learned this simulation, not that it handles real screenshots. The phone photos (week 3) take over as the unseen-damage test.
- **Judged against R2** on the main score, on genuine pages flagged, and on edits found at a matched false-alarm rate (D75). If it does not beat R2, R2 is kept.
- 8 loader workers for all seeds, because of the memory crashes with 12 (D72).

**D77. R4 (R2 + screenshots) results; R4 is week 2's model (2026-12-21).** Files: `results/train/r4-s{0,1,2}.json`, `results/r4_val_damage.json`, `results/r4_redraw_val.json`, `results/compare_r1_r2_r2g_r4_val.json`. Same rows as R1 (digest `f30ad908...`), all on commit `ec6202b`, clean, 8 workers. Best epochs 36, 32, 31; select-val AUC 0.922, 0.921, 0.919.
- **Main score 0.645** (seeds 0.637, 0.650, 0.647). R2 0.642. R4 minus R2: +0.002 (95% interval by page -0.005 to 0.010): no clear difference.
- Ideogram clean 0.670 (R2 0.663), greyscale 0.654 (0.648), screenshot 0.653 (0.641), jpeg50 0.639 (0.641).
- **False alarms on screenshots fall.** At threshold 0.5, v1: screenshot 13.9% (R2 22.5%), screenshot+grey 21.7% (R2 32.1%). Clean 12.1% (R2 12.3%).
- **One threshold now works across damage.** With the threshold set so 5% of clean genuine pages are flagged, the worst condition flags 5.4% (R2 12.2%, R1 5.6%). With it set on the worst condition, R4 finds 19.4% of Ideogram edits (seeds 18.9-19.8%), R2 18.2% (16.7-20.9%), R1 15.0%.
- **Caveat:** R4 trains and is scored on the same screenshot simulator, so its screenshot gain is not evidence about real screenshots. The phone photos are the unseen-damage test. As before, thresholds here are set on the same pages they score.
- **Decision:** R4 is kept over R2. Its AUC is the same, but its false alarms hold steady across damage, which the 5% targets need. R4 is the model carried into week 3.
- **Week 2 summary, main score:** R0 0.588, R1 0.608, R2 0.642, R2g 0.634, R3 0.586, R3c 0.596, R4 0.645.

## 2026-12-21: Week 3 starts (plan approved: steps 1 to 3)

**D78. R4 and its thresholds frozen, from validation only.** File: `results/frozen_r4.json` (`python -m docedit.freeze --model r4`; it refuses to overwrite). No test score has been read.
- **Seeds:** all three are reported on the final test (rule 6). **Served seed: s0**, chosen by the highest select-val AUC (0.922; s1 0.9207, s2 0.9194). That is the score each run used to pick its own epoch, so the choice never looks at Ideogram.
- **"Possibly edited" (the frozen threshold):** the lowest score that flags at most 5% of untouched genuine validation pages in every one of the 20 conditions. Both validation datasets pooled (724 pages per condition). One threshold per seed: s0 0.773, s1 0.842, s2 0.698. Because it holds in every condition, the clean rate is lower than 5% (s0: 4.8%).
- **"Not sure":** from the score where 20% of clean genuine pages are above it, up to the frozen threshold. s0 0.407, s1 0.486, s2 0.363. Below it: "no sign of editing".
- **Why 20%:** it is a choice for the demo, not a target. It gives a wide "not sure" band, which is honest for a model that finds about 1 in 5 Ideogram edits at 5% false alarms (D77).
- **Exported versions** (ONNX, INT8) get their own thresholds, set the same way on validation, because quantizing shifts scores.

**D79. Export, speed and accuracy of R4 seed 0 (2026-12-21).** Files: `results/export_r4-s0*.json`, `results/cpu_timing_r4-s0*_2threads.json`, `results/trt_r4-s0-trt-fp{16,32}.json`, `results/variants_r4-s0_val.json` (`python -m docedit.summarize variants --models r4-s0 r4-s0-ort r4-s0-int8-ort`), and the two `r4-s0*-ort_val_dev` reports.
- **ONNX:** opset 18, legacy TorchScript exporter (stable for this static CNN), dynamic batch, two outputs: the page score and the edit map. Matches PyTorch to 0.00002 on 32 validation pages. 16.8 MB.
- **Speed, CPU, 2 threads, median per page, end to end** (read PNG, squash, model; 100 validation pages; AMD Ryzen 7 8700F):

| Version | Median | Model step | Validation main score |
|---|---|---|---|
| PyTorch | 405 ms | 318 ms | 0.6365 |
| ONNX Runtime, float | **293 ms** | 222 ms | **0.6366** |
| ONNX Runtime, INT8 | 144 ms | 74 ms | 0.502 (chance) |

- **Float ONNX is the served version.** It meets the target (under 300 ms) with little room: the p90 is 320 ms. Its three-way answer differs from PyTorch's on 0.1% of validation images. Its own thresholds (D78 method): not sure above 0.407, possibly edited above 0.774 (PyTorch 0.407, 0.773).
- **INT8 fails.** Static INT8 (QDQ, per-channel weights, MinMax, 128 training pages for calibration) drops the main score to chance. On 48 validation pages, quantizing only convolutions did not fix it, and neither did other calibration settings. Keeping the early layers in float helps, and even with 60 of 91 convolutions in float, some scores still move a lot. Reading: the detector relies on faint pixel-level traces that 8-bit activations in early layers erase. Fixing this would need quantization-aware training, which is out of scope. The INT8 timing is kept only as a bound.
- **TensorRT (GPU, RTX 5060 Ti):** TF32, on by default for float layers on this GPU, moved some scores by up to 0.12; it is now turned off. FP32 engine: matches ONNX to 0.00002, 7.2 ms model time. FP16: 3.3 ms, but scores move by up to 0.11 on 32 pages, so it was not scored further. End to end both take about 80 ms, mostly reading and squashing the page on the CPU. The demo runs on a CPU, so TensorRT is reported, not served.
- **Consequence:** the speed target is met by float ONNX alone. The final test scores the PyTorch model (3 seeds) and the served float ONNX version.
