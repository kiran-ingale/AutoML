# What the experiments tell us

The [six public datasets](dataset-sources.md) cover classification and regression. The [main study](phase-8b-results.md) compared XGBoost, LightGBM and CatBoost with three seeds on a fixed internal split per dataset. These 54 fits measure variation across training seeds. The same test rows recur, so these are not 54 independent population samples.

| Question | Evidence | How to use it |
|---|---|---|
| Did highly ranked features matter to predictions? | Shuffling the leading group changed predictions more on average than shuffling random or bottom groups in 54 of 54 fits. | Inspect correlated inputs. Shuffling can create unrealistic rows and does not establish cause. |
| Was high accuracy sufficient? | Bank Marketing accuracy averaged about 89.4% while subscriber recall was about 16%. | Check the cost of missed positives and compare class-specific measures. |
| Can the data reveal the answer? | [Phase 9A](phase-9a.md) covers call duration and the Bike Sharing total from two counts. | Confirm when each field is available. Supply known late fields. Review exact sum matches with the data owner. |
| Can a subgroup be missed? | [Phase 9B](phase-9b.md) recorded 66 supported Adult comparisons including 35 for combined groups. Another 15 lacked support. | Review sample counts and uncertainty. Withheld results are unknown. Differences alone cannot establish bias. |
| Can an ensemble be explained? | [Phase 9C](phase-9c.md) checked regression combinations against independent contributions. | Require a verified mapping and supported aggregation. Never present a member as the whole model. |
| Can the audit scale? | [Phase 9D](phase-9d.md) measured up to 500,000 rows or 2,000 features in separate cases. | Check sample size and skipped diagnostics before relying on a result. |

Use the [comparison workflow](phase-8c.md) to reproduce the summary from stored results. For a new application, predefine the outcome, time of prediction, error costs and eligible groups. Use a fresh split matching the intended deployment and repeat measurements on that hardware. No benchmark here certifies an unknown dataset.
