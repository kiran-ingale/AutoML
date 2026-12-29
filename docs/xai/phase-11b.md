# Phase 11B — A bounded input dictionary

Use `Options(column_limit=30)` for the first 30 retained raw inputs. The default is off. At most 100 columns and two million cells are reviewed. The module leaves preprocessing unchanged and stores aggregate counts. Read the scope and limitations before interpreting the report. Standard and detailed reports display the entries.

Training quartiles define numeric fences. Values strictly beyond Q1 − 1.5 IQR or Q3 + 1.5 IQR count as unusual when at least 20 training values exist and IQR is positive. Missing counts use all partition rows. Unseen category counts include repeated occurrences and exclude missing cells. A ten-point rise in missing share is flagged with at least 20 test rows. Text and identifier heuristics require human confirmation. No sensitive traits are inferred. Date or nested structures unsupported by preparation remain unavailable. Interpret none of these checks as proof of representativeness.

Run `python -m pytest backend/tests/test_xai_phase11b.py`. All 33 retained input columns across Concrete, Bike and Adult matched independently counted train and test missing cells. Adult contained 4,262 missing cells among these inputs.
