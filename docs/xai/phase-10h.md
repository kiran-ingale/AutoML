# Phase 10H — Compare individual cases

Set `Options(individual_examples="include", include_outcomes=True, local=8, report_examples=3, report_level="standard")` to show up to three recorded answers. Actual outcomes require the second explicit opt-in. The default does not copy them into this field. Summary records no actual outcomes. These files are private. Exclude individual examples entirely if you need to suppress local contributions too.

Use `sampling="error"` to focus on errors or `sampling="boundary"` where supported for uncertain cases. A targeted selection cannot estimate population error rates. The extra comparison uses the first two displayed cases for each plotted output, including the change in baseline and the net remainder after the largest three changes. These are differences between observed cases. A classification margin change is not a probability difference.

Run `python -m pytest backend/tests/test_xai_phase10h.py`. Binary, multiclass and regression tests cover optional consent, outcome alignment and invalid counts. Real-data checks used 64 selected rows and compared the four reported outcomes to the recorded test targets for Adult, Bike and Concrete.

The detailed provenance section shows only the option fields supported by its original schema. Regression checks replayed 201 earlier bundles through Phase 10C and 18 subsequent real-data reports. Reproduction checks layout and internal evidence consistency. It cannot establish that an untrusted original data source was correct.
