# Phase 11D — Calibration within approved groups

Use `Options(protected=["group"], calibration_by_group=True)` only for explicitly authorized columns. Approved intersections are included. Standard and detailed reports show comparisons after prediction reproduction. No group is inferred. Do not distribute private findings without reviewing disclosure risk.

We bin the probability given to the predicted label into five bands, closed on the left and including 1 in the last band. Each group is compared with the other eligible rows in the same band. Missing group labels are excluded on both sides. Both sides must meet minimum_group, default 20. The first 100 supported comparisons are kept. Slice sizes can overlap. Smaller groups may be omitted. These discrepancies are descriptive. They do not test discrimination or prove equal treatment. Existing rate comparisons and multiplicity checks remain separate.

Run `python -m pytest backend/tests/test_xai_phase11d.py`. On the Adult test split with sex and race and their intersection, CatBoost produced 36 comparisons, XGBoost 35 and LightGBM 36. We independently checked single sex-group bin counts, correct counts and mean confidence. The 54 combined group comparisons are included in those totals.
