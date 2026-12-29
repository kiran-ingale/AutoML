# Phase 10F — Offline contribution explorer

Opt in with `Options(contribution_explorer=True, report_level="standard", individual_examples="include", report_examples=8, local=10)`. Keep the report private. The explorer uses existing saved contributions. It works independently of Matplotlib and requires no external scripts or downloads.

Summary omits the explorer. The other lengths show up to twelve leading inputs for each plotted output. Without individual consent only aggregate bars appear. With at least three displayed cases and two factors, choose two axes, rotate the 3D view, adjust zoom or reset. Focus a dot or read the data table for values. Zoom can move points outside the visible area.

Each dot represents one displayed example. X and Y are signed contributions. Z is the raw explained output including baseline and other factors. Different axis scales can distort distances. Coincident examples may overlap. This view cannot establish interaction, causation, calibration or uncertainty. Print uses a fixed two-dimensional projection and a compact table for the first two factors. The HTML screen report retains the table even if scripts are blocked.

Run `python -m pytest backend/tests/test_xai_phase10f.py` to check consent, output limits, screen and print separation and replay. Real runs used 64 explained rows and eight displayed cases for Concrete, Bike and Adult. This increment covers contribution plots. Other chart families and independent user comprehension tests remain separate work.
