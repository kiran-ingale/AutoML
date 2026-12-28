# Phase 9E — Choosing what to save and share

Choose the setting before running the audit. With schema 12 the following rules apply.

| individual_examples | Private explanation.json | Report and charts |
|---|---|---|
| exclude | Effective local count is zero | Global results only for feature explanations |
| ask (default) | Can retain local contributions | Examples and row charts hidden pending a choice |
| include | Up to the requested local count | Examples and row charts allowed when available |

If permission is unknown, use exclude for data minimization. Changing a preference later does not erase previous files. Restrict access to all originals. Row indices, categories, feature names, group findings and supplied text can identify people. Even a one-page audit may contain these fields.

With include, report_examples limits the examples in the text. A dependence or beeswarm plot can use more stored rows. Use local to limit stored cases. Waterfalls combine the remaining signed contributions when there are too many features to show separately.

## Make a separate, limited summary

1. Keep evaluation.json in the run directory and the original bundle in its xai subfolder. Verify against independent evidence first using the [handover](team-handover.md).
2. From the repository root in PowerShell, replace the sample paths below with the original bundle directory and a new output filename.

       .venv/Scripts/python.exe -m backend.app.pipeline.xai.sharing "C:\runs\example\xai\bundle-id" "C:\runs\example\review.html"

3. [The exporter](../../backend/app/pipeline/xai/sharing.py) checks reproducibility and requires review guidance. It refuses an existing filename or a destination inside the bundle. It writes one standalone HTML file using aggregate scores, statuses and review information. It omits row identifiers, group and feature names, charts and caller descriptions. With fewer than 20 test rows it withholds scores.
4. Check the totals and the audience's permission. A small group or a known score may still reveal information. This is a disclosure reduction step, with no formal anonymity guarantee.
5. Open the reviewed file in a browser. Use Print, select A4 and turn off headers and footers so local paths stay off the page. Check the preview before sharing. For internal technical review use audit-print.html with its original assets.

The exporter cannot independently authenticate the training source. Verification checks consistency with supplied files. A trusted reference must come from the training owner. Never treat a successful export as approval to use a model.
