# Rules for a fair test

Fixed on 2026-12-17. Copied word for word from the project brief. These rules are never loosened. If one turns out to be wrong, it is tightened, and the change is dated and explained in `decisions.md`.

1. Tune only on training and validation data. Choose models, thresholds and settings there.
2. Keep one generator from AIForge-Doc v1 out of training. Use it for validation, to imitate an unseen generator.
3. Run the final test once, in week 3, after the model and threshold are frozen.
4. One exception: the published DocTwin-Det weights may be run on DocTwin-Bench in week 1, only to check that `evaluate.py` reproduces the published scores. Never use that run to make choices about our model.
5. Split by page, never by image. A genuine page and its edited copies stay in the same split.
6. Use 3 seeds per experiment. Report means and 95% intervals, resampled by page.
7. Report scores per dataset, per generator and per type of damage, not only an average.
8. Apply the same damage to genuine and edited pages, or the damage itself becomes a clue.
