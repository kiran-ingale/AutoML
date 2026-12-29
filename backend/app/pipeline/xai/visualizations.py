"""Static charts derived from validated, persisted contributions."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .report_contracts import csv_label


def context_charts(features, audit, save):
    """Bound plotting work and label scope explicitly."""
    if features is not None and len(features):
        import numpy as np
        import pandas as pd

        frame = features.iloc[:, :100]
        missing = (
            frame.isna().mean().sort_values(ascending=False, kind="stable").head(12)
        )
        if len(missing):
            fig, ax = plt.subplots(figsize=(10, 5))
            values = missing.to_numpy()[:, None]
            ax.imshow(values, vmin=0, vmax=1, cmap="Blues", aspect="auto")
            ax.set_yticks(range(len(missing)), [str(k)[:50] for k in missing.index])
            ax.set_xticks([])
            for j, v in enumerate(values[:, 0]):
                ax.text(
                    0,
                    j,
                    f"{v:.2%}",
                    ha="center",
                    va="center",
                    color="white" if v > 0.55 else "black",
                )
            ax.set_title(
                f"Missing test values · {len(features)} rows · {len(missing)} of first {frame.shape[1]} inputs"
            )
            save(fig, "missing_test.png")
        numeric = frame.select_dtypes(include="number").iloc[:, :8]
        if numeric.shape[1] >= 2:
            clean = numeric.replace([np.inf, -np.inf], np.nan)
            valid = clean.notna().astype("int64")
            counts = valid.T.dot(valid)
            corr = clean.corr(min_periods=10)
            fig, ax = plt.subplots(figsize=(11, 8))
            image = ax.imshow(corr.to_numpy(), vmin=-1, vmax=1, cmap="RdBu_r")
            for i in range(len(corr)):
                for j in range(len(corr)):
                    v = corr.iat[i, j]
                    score = "—" if pd.isna(v) else f"{v:.2f}"
                    ax.text(
                        j,
                        i,
                        f"{score}\nn={counts.iat[i, j]}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white" if abs(v) > 0.65 else "black",
                    )
            names = [str(c)[:26] for c in corr.columns]
            ax.set_xticks(range(len(corr)), names, rotation=40, ha="right")
            ax.set_yticks(range(len(corr)), names)
            ax.set_title("Test correlations · first numeric inputs among the first 100")
            fig.colorbar(image, ax=ax, shrink=0.65)
            save(fig, "correlation_test.png")
    if audit.stability and audit.stability.status == "completed":
        for k, rank in enumerate(
            audit.stability.rankings[: audit.options.plot_outputs]
        ):
            pairs = sorted(
                rank.features.items(), key=lambda pair: -pair[1].top_k_frequency
            )[:12]
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.barh(
                range(len(pairs)),
                [100 * v.top_k_frequency for _, v in pairs],
                color="#167d9a",
            )
            ax.set_yticks(range(len(pairs)), [str(name)[:50] for name, _ in pairs])
            ax.set(
                xlim=(0, 100),
                xlabel="Share of resamples in the leading list (%)",
                title=f"Top {audit.stability.top_k} membership · {rank.label} · {audit.stability.repeats} resamples",
            )
            ax.invert_yaxis()
            save(fig, f"stability_{k}.png")


def render(folder, audit, features=None, target=None):
    folder.mkdir(exist_ok=True)
    images = []
    design = audit.sampling
    targeted = design and design.scope == "targeted"

    def save(fig, name):
        if targeted and name.startswith(
            ("importance_", "beeswarm_", "waterfall_", "dependence_")
        ):
            fig.suptitle(f"Selected {design.strategy} cases only", color="#b00020")
        fig.tight_layout()
        fig.savefig(folder / name, dpi=140, bbox_inches="tight")
        plt.close(fig)
        images.append(name)

    with (folder.parent / "feature_importance.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        column = design.importance_column if design else "mean_absolute_contribution"
        writer.writerow(["output", "feature", column])
        for k, output in enumerate(audit.outputs):
            ordered = sorted(output.importance, key=output.importance.get, reverse=True)
            writer.writerows(
                (
                    csv_label(output.label, audit.schema_version),
                    csv_label(c, audit.schema_version),
                    output.importance[c],
                )
                for c in ordered
            )
            if k >= audit.options.plot_outputs:
                continue
            top = ordered[:12][::-1]
            fig, ax = plt.subplots(figsize=(9, 6))
            ax.barh(top, [output.importance[c] for c in top], color="#167d9a")
            ax.set(
                xlabel="Mean absolute contribution",
                title=f"Output {output.label} — {audit.scale}",
            )
            save(fig, f"importance_{k}.png")
            if audit.options.individual_examples != "include":
                continue
            rows = output.examples
            if not rows:
                continue
            values = np.array([[r.contributions[c] for c in top] for r in rows])
            fig, ax = plt.subplots(figsize=(9, 6))
            rng = np.random.default_rng(audit.seed)
            for j, c in enumerate(top):
                ax.scatter(
                    values[:, j],
                    j + rng.uniform(-0.22, 0.22, len(rows)),
                    s=14,
                    alpha=0.65,
                )
            ax.set(
                yticks=range(len(top)),
                yticklabels=top,
                xlabel="Feature contribution",
                title=f"Contribution distribution — output {output.label}, n={len(rows)}",
            )
            ax.axvline(0, color="grey", linewidth=1)
            save(fig, f"beeswarm_{k}.png")
            displayed = (
                rows[: min(3, audit.options.report_examples)]
                if audit.options.individual_examples == "include"
                else []
            )
            for i, row in enumerate(displayed):
                names = sorted(
                    row.contributions,
                    key=lambda c: abs(row.contributions[c]),
                    reverse=True,
                )
                amounts = [row.contributions[c] for c in names]
                if len(names) > 16:
                    rest = len(names) - 15
                    names = names[:15] + [f"Remaining {rest} inputs (net)"]
                    amounts = amounts[:15] + [sum(amounts[15:])]
                contributions = np.array(amounts)
                start = row.baseline + np.r_[0, contributions.cumsum()[:-1]]
                fig, ax = plt.subplots(figsize=(10, max(4, len(names) * 0.23)))
                ax.barh(
                    names,
                    np.abs(contributions),
                    left=np.minimum(start, start + contributions),
                    color=np.where(contributions >= 0, "#d95f59", "#167d9a"),
                )
                ax.axvline(row.baseline, color="grey", linestyle="--", label="Baseline")
                ax.axvline(row.output, color="black", label="Output")
                ax.set(
                    title=f"Row {row.row_index}, output {output.label}",
                    xlabel=audit.scale,
                )
                ax.legend()
                save(fig, f"waterfall_{k}_{i}.png")
            if features is not None:
                c = ordered[0]
                selected = features.loc[[r.row_index for r in rows], c]
                fig, ax = plt.subplots(figsize=(8, 5))
                ax.scatter(selected, [r.contributions[c] for r in rows], alpha=0.65)
                ax.set(
                    xlabel=c,
                    ylabel="Feature contribution",
                    title=f"Dependence — output {output.label}, n={len(rows)}",
                )
                save(fig, f"dependence_{k}.png")
    if target is not None:
        fig, ax = plt.subplots(figsize=(7, 4))
        target.value_counts().sort_index().plot.bar(ax=ax, color="#167d9a")
        ax.set(
            xlabel="Class label",
            ylabel="Training rows",
            title="Training class distribution",
        )
        save(fig, "class_distribution.png")
    groups = [
        f
        for f in audit.findings
        if f.kind in {"fairness", "segment"} and "group_loss" in f.measures
    ]
    if groups:
        groups = groups[:30]
        fig, ax = plt.subplots(figsize=(10, max(4, len(groups) * 0.4)))
        ax.barh(range(len(groups)), [f.measures["group_loss"] for f in groups])
        ax.set_yticks(
            range(len(groups)), [f"{f.kind} / {f.detail} / n={f.rows}" for f in groups]
        )
        ax.set(
            xlabel="Error rate or MAE, as stated in labels",
            title="Group performance (first 30 supported groups)",
        )
        save(fig, "group_performance.png")
    if audit.options.error_charts:
        before = set(plt.get_fignums())
        try:
            with plt.rc_context({"text.parse_math": False}):
                context_charts(features, audit, save)
        except Exception as exc:  # noqa: BLE001 - retain the original chart set
            audit.limitations.append(
                f"Additional charts incomplete ({type(exc).__name__})."
            )
        finally:
            for number in set(plt.get_fignums()) - before:
                plt.close(number)
    return images
