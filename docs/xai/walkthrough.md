# Beginner walkthrough

Start with demo.py to see dataset preparation, model training, Module 08 scoring and run_audit in one example. Then read contracts.py to understand the fields shared by all functions.

runner.py checks the split and predictor before asking trees.py for contributions. For a binary model the baseline plus feature contributions gives a raw margin. Apply the logistic function to get a probability. For multiclass use softmax on all class margins. For regression the sum gives the predicted target value.

trees.py groups contributions by the verified feature mapping. Global importance is the mean absolute grouped contribution. diagrams and chart names are described in validation.md. Review the three largest features, then examine one row and manually add its baseline and contributions from explanation.json.

diagnostics.py compares supported group loss and class performance. Inspect sample sizes before interpreting a finding. The default minimum group is 20. Classification review gaps use 0.10 error-rate difference. Regression uses 10% of overall MAE. These defaults can be changed in Options. They are exploratory thresholds.

report.py saves artifacts and plots without changing evaluation.json. verification.py checks persisted files against their checksums and source evaluation. Try the test suite's simulated plot failure to see how a valid report can keep its evaluation and record missing charts.

validation.py reproduces the nine real dataset experiments and sampling comparisons. Explain why varying explanation samples differs from retraining the model. Compare ranks as well as top-feature overlap, especially with only four Iris features.

For a project demonstration, show an HTML report, its matching evaluation.json, one local contribution sum and the provenance fields. Then show the support matrix in validation.md and explain the explicit MATLAB unavailable state. Record any unresolved limitation honestly.

All reports use small educational datasets. These results do not establish production readiness or clinical validity.
