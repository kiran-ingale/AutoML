# Phase 10G — Selection evidence

Use the recorded `RouteDecision.as_dict()` for the route argument. Schema 20 distinguishes a policy choice, an override and the later test comparison. Planned and evaluated engines and row counts can differ. Investigate a mismatch using the actual attempt records. Missing rationale or timing evidence stays unknown.

Optional `route["training_seconds"]` maps exact evaluated model names to supplied nonnegative seconds. This is contextual information, without independent hardware validation. Only compare timings under equivalent conditions. The nearest alternative uses the absolute difference in the primary score with matching units and direction. This is descriptive and cannot prove superiority. Training failures and memory usage require evidence from training.

The real-data check ran the project router on Adult and Concrete with simulated CPU-only capabilities and an explainability priority. It planned AutoGluon. We intentionally evaluated three separate research pipelines with fixed XGBoost selection to verify mismatch guidance. These checks do not demonstrate a live fallback.

Standard print displays the score calculation directly. Earlier schemas keep their original layouts. Run the Phase 10G, Phase 10E and decision support test files together.
