# UCI dataset sources for Phase 8A

These six public datasets are provided through the UCI Machine Learning Repository under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit the creators and list the changes below when reusing the results. No dataset files are included in this repository.

| Key | Dataset and attribution | Selected files and changes |
|---|---|---|
| adult | Becker and Kohavi (1996), [Adult](https://doi.org/10.24432/C5XW20) | Read adult.data followed by adult.test. Remove test label punctuation, convert question marks to missing cells and encode income above $50K as 1. Only the training file supplies pilot rows. |
| bank | Moro, Rita and Cortez (2014), [Bank Marketing](https://doi.org/10.24432/C5K306) | Use bank.zip / bank-full.csv. Exclude last contact duration. Keep the explicit unknown category. Map yes to 1. |
| concrete | Yeh (1998), [Concrete Compressive Strength](https://doi.org/10.24432/C5PK67) | Read Concrete_Data.xls. Shorten the eight input names in workbook order. Strength is in MPa. |
| bike | Fanaee-T (2013), [Bike Sharing](https://doi.org/10.24432/C5W894) | Read hour.csv. UCI lists 17,389 instances. The pinned file has 17,379 data records. Use the observed count. Validate time ordering and that casual plus registered equals cnt before removing both components, the date and record ID. Reserve 2012. |
| har | Reyes-Ortiz, Anguita, Ghio, Oneto and Parra (2013), [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K) | Load the 561 summary features from the nested archive. Prefix each name with its feature number to disambiguate repeated labels. Verify 30 distinct people and disjoint original partitions. Omit person IDs from predictors. Use only the original training partition for the pilot. |
| cover | Blackard (1998), [Covertype](https://doi.org/10.24432/C50K5N) | Load covtype.data.gz with the documented ordered continuous and indicator fields. Preserve all 54 inputs before preprocessing. |

Activity and forest class numbers are shifted from one-based to zero-based for XGBoost. Every target is named target for the shared evaluation code. Class names are recorded in numerical order. All row counts below describe the full loaded tables, before the pilot selection.

| Dataset | Rows | Numeric / categorical inputs | Missing input cells | Repeated rows |
|---|---:|---:|---:|---:|
| Adult | 48,842 | 6 / 8 | 6,465 | 52 |
| Bank | 45,211 | 6 / 9 | 0 | 16 |
| Concrete | 1,030 | 8 / 0 | 0 | 25 |
| Bike | 17,379 | 12 / 0 | 0 | 2 |
| Activity | 10,299 | 561 / 0 | 0 | 0 |
| Forest | 581,012 | 54 / 0 | 0 | 0 |

Repeated rows count additional copies of an entire normalized row including its target, after exclusions. A match across training and testing compares features alone. The two counts answer different questions. Numeric counts include numeric category codes and indicator columns. Bank has 52,124 cells with the explicit value unknown. Adult has 2,799 missing workclass, 2,809 missing occupation and 857 missing country values.

## Snapshot checks

[research_datasets.py](../../backend/app/pipeline/xai/research_datasets.py) stores UCI download slugs, full SHA-256 fingerprints, expected shapes and classes. The fingerprints were computed on the first HTTPS downloads. They identify the copies used here. UCI did not independently sign these fingerprints. The loader checks each archive before parsing and refuses changed content. Review new releases separately before updating the pins. The CLI defaults to offline operation and reads fixed archive members without extracting the entire archive to disk.

The six archives are named adult.zip, bank.zip, concrete.zip, bike.zip, har.zip and cover.zip. Each pilot profile contains the source URL, archive fingerprint, excluded fields, missing data and class counts where applicable. Full profiles include descriptive counts from reserved rows. Those rows are excluded from pilot training and scoring.
