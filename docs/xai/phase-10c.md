# Phase 10C — How dependable is the leading factor?

A stable list can hide changes in first place. In the smartphone activity trial for XGBoost, training seed 73, output 4, all five factors stayed on the list in every resample. The original leader, `f139_tBodyGyro-energy()-Z`, came first only 17 times out of 32. Review the leading factors together before using one to guide a decision.

## How to read the report

- We keep the trained model fixed and resample explained rows with replacement. Stratified samples retain their original population shares. We recompute the weighted mean absolute contribution for each input.
- A tie for first or fewer than 80% outright wins triggers a review. The lead is the original leader's score minus the strongest competing score on each draw. A negative value means another factor overtook it.
- Ties share top-list positions. Zero contributions cannot fill empty places. When average overlap reaches 70% but the fifth percentile falls below 70%, the report highlights the less consistent samples.
- Both thresholds are review guidelines. The middle 90% describes these draws. It does not measure prediction accuracy, establish causation or guarantee performance on new populations. With 32 draws, one win changes the rate by 3.125 percentage points.
- Effective sample size equals the squared sum of weights divided by the sum of squared weights. Below 10 effective rows, or when declared time or repeated entity structure makes ordinary row resampling unsuitable, the report gives a reason for skipping the check. Evaluation remains available.

## Validation

Run the following from the repository root with the project environment active. Use the six original Phase 8A dataset folders and a fresh destination outside the repository.

```powershell
python -m pytest backend/tests/test_xai_phase10c.py -q
python -m backend.app.pipeline.xai.research_study $source $destination
```

Adult, Bank Marketing, Bike Sharing, Concrete Strength, Smartphone Activity and Forest Cover were each fitted with XGBoost, LightGBM and CatBoost at training seeds 42, 73 and 101. We used the existing split, 128 explained rows per fit and 32 resamples. All 54 trials matched the earlier metrics, split records, probe IDs and rankings. All 153 output rankings were assessed. Five triggered first-place review, four of those despite at least 90% average overlap. One output triggered the lower-tail overlap warning. Outputs from the same fit share data.

For the smartphone example, we reloaded the saved booster, computed native per-row contributions for output 4, removed the bias column and independently averaged absolute contributions over duplicated rows. This reproduced 17 wins and the fifth-percentile lead of −0.01902. A second check with NumPy default_rng seed 2026 sampled rows directly within each group 500 times. The leader won 267 times (53.4%) with unchanged top-five membership throughout.

These are row-level sensitivity checks. Repeated subjects in activity data and time dependence in bike rentals limit interpretation. Testing new people or future periods would require group or time splits. Schema 15 records ranking evidence. Earlier reports retain their original calculation for replay.
