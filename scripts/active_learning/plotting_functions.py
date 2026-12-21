#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd


# Poster-oriented figure dimensions
FIGURE_WIDTH = 14
FIGURE_HEIGHT = 8

TITLE_SIZE = 20
LABEL_SIZE = 18
TICK_SIZE = 18
LEGEND_SIZE = 16
ANNOTATION_SIZE = 18


MODEL_COLORS = { 
    "NaiveBayes": "#0072B2",          # Strong blue
    "NeuralNetwork": "#D55E00",       # Vermillion
    "LogisticRegression": "#009E73",  # Emerald green
    "SVM": "#CC79A7",                 # Magenta
    "RandomForest": "#E69F00",        # Amber orange
    "LightGBM": "#56B4E9",            # Sky blue
    "XGBoost": "#6A3D9A",             # Deep purple
    "Random": "#555555"              # Charcoal gray
}

def get_model_order(summary_df, steps):
    """Return models sorted by descending final enrichment factor."""

    df = summary_df.copy()

    if "acquisition" in df.columns:
        df = df[df["acquisition"].str.lower() == "greedy"]

    final_results = (
        df[df["step"] == steps]
        .groupby("model")["mean_actives"]
        .mean()
        .sort_values(ascending=False)
    )

    return final_results.index.tolist()



def plot_greedy_training(
    summary_df: pd.DataFrame,
    dataset_name: str,
    output_dir: Path,
    total_compounds: int,
    total_actives: int,
    steps: int,
    batch_size: float,
) -> None:
    """Plot cumulative actives recovered across active-learning rounds."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    initial_size = int(batch_size)
    compounds_per_round = int(batch_size)

    plot_df = summary_df.copy()
    rounds = np.arange(0, steps + 1)
    compounds_tested = initial_size + rounds * compounds_per_round

    tick_step = 5 if steps > 10 else 1
    tick_rounds = np.arange(0, steps + 1, tick_step)
    tick_compounds = initial_size + tick_rounds * compounds_per_round

    fig, ax1 = plt.subplots(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))


    # Always draw Random first, underneath the other models
    model_names = summary_df["model"].unique().tolist()
    model_names = (
        ["Random"] if "Random" in model_names else []
    ) + [m for m in model_names if m != "Random"]

    for model_name in model_names:
        model_df = (
            plot_df[plot_df["model"] == model_name]
            .sort_values("step")
        )

        mean = model_df["mean_actives"].to_numpy()
        std = model_df["std_actives"].fillna(0).to_numpy()

        is_random = model_name == "Random"

        ax1.plot(
            model_df["step"],
            mean,
            marker="o",
            linewidth=2.8,
            markersize=8,
            label=model_name,
            color=MODEL_COLORS[model_name],
            zorder=1 if is_random else 3,
        )

        ax1.fill_between(
            model_df["step"],
            mean - std,
            mean + std,
            alpha=0.12,
            color="black" if is_random else None,
            zorder=1 if is_random else 2,
        )

    # Y-axis: active counts and percentages
    ax1.set_ylabel(
        "Actives recovered",
        fontsize=LABEL_SIZE,
        labelpad=12,
    )

    ax1.yaxis.set_major_formatter(
        FuncFormatter(
            lambda value, position: (
                f"{value:,.0f}\n({value / total_actives * 100:.1f}%)"
            )
        )
    )

    ax1.set_ylim(bottom=0)

    # X-axis: compounds tested and percentage of library
    ax1.set_xlabel(
        "Cumulative compounds tested",
        fontsize=LABEL_SIZE,
        labelpad=12,
    )

    ax1.set_xticks(tick_rounds)
    ax1.set_xticklabels([
        f"{n:,}\n({n / total_compounds * 100:.1f}%)"
        for n in tick_compounds
    ])

    # Top axis: active-learning round
    ax_top = ax1.secondary_xaxis("top")
    ax_top.set_xlabel(
        "Active-learning round",
        fontsize=LABEL_SIZE,
        labelpad=12,
    )
    ax_top.set_xticks(tick_rounds)
    ax_top.set_xticklabels([str(r) for r in tick_rounds])
    ax_top.tick_params(axis="x", labelsize=TICK_SIZE, pad=8)

    # Larger tick labels
    ax1.tick_params(
        axis="both",
        which="major",
        labelsize=TICK_SIZE,
        pad=8,
    )

    initial_actives = int(
        summary_df.loc[
            summary_df["step"] == 0, "mean_actives"
        ].iloc[0]
    )
    initial_pct = initial_actives / total_actives * 100

    # Title and legend
    ax1.set_title(
        f"Active Learning Performance",
        fontsize=TITLE_SIZE,
        pad=18,
    )

    # Reorder legend by final enrichment factor (highest to lowest).
    model_order = get_model_order(summary_df, steps)

    handles, labels = ax1.get_legend_handles_labels()
    label_to_handle = dict(zip(labels, handles))

    ordered_labels = [
        model for model in model_order
        if model in label_to_handle
    ]

    ax1.legend(
        [label_to_handle[label] for label in ordered_labels],
        ordered_labels,
        loc="upper left",
        fontsize=LEGEND_SIZE,
        frameon=True,
        framealpha=0.95,
        edgecolor="gray",
        facecolor="white",
    )
    
    ax1.legend(
        [label_to_handle[label] for label in ordered_labels],
        ordered_labels,
        loc="center right",
        bbox_to_anchor=(1.0, 0.40),
        fontsize=LEGEND_SIZE,
        frameon=True,
        framealpha=0.95,
        edgecolor="gray",
        facecolor="white",
    )

    fig.tight_layout(pad=1.5)

    fig.savefig(
        output_dir / "learning_curve.png",
        dpi=300,
        bbox_inches="tight",    
    )

    fig.savefig(
        output_dir / "learning_curve.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)
     

def plot_test_recovery(
    test_summary_df: pd.DataFrame, 
    dataset_name: str,
    output_dir: Path,
    total_compounds: int,
    total_actives: int,
    steps: int,
    batch_size: float,
) -> None:
    """Plot cumulative test actives recovered across active-learning rounds."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    initial_size = int(batch_size)
    compounds_per_round = int(batch_size)

    tick_step = 5 if steps > 10 else 1
    tick_rounds = np.arange(0, steps + 1, tick_step)
    tick_compounds = initial_size + tick_rounds * compounds_per_round

    

    fig, ax1 = plt.subplots(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))


    # Plot Random first, underneath greedy models
    groups = list(
        test_summary_df.groupby(["acquisition", "model"])
    )

    groups.sort(
        key=lambda x: (
            x[0][0].lower() != "random",
            x[0][1]
        )
    )

    for (acquisition, model_name), model_df in groups:

        model_df = model_df.sort_values("step")

        mean = model_df["mean_test_actives_found"].to_numpy()
        std = model_df["std_test_actives_found"].fillna(0).to_numpy()

        is_random = acquisition.lower() == "random"

        ax1.plot(
            model_df["step"],
            mean,
            marker="o",
            linewidth=2.8,
            markersize=8,
            label=model_name,
            color=MODEL_COLORS[model_name],
            linestyle="-",
            zorder=1 if is_random else 3,
        )

        ax1.fill_between(
            model_df["step"],
            mean - std,
            mean + std,
            alpha=0.12,
            color=MODEL_COLORS[model_name],
            zorder=1 if is_random else 2,
        )

    # Y-axis: test active counts and percentages 
    ax1.set_ylabel(
        "Test actives recovered",
        fontsize=LABEL_SIZE,
        labelpad=12,
    )

    ax1.yaxis.set_major_formatter(
        FuncFormatter(
            lambda value, position: (
                f"{value:,.0f}\n({value / total_actives * 100:.1f}%)"
            )
        )
    )

    ax1.set_ylim(bottom=0)

    # X-axis: compounds screened and percentage of library
    ax1.set_xlabel(
        "Cumulative compounds screened",
        fontsize=LABEL_SIZE,
        labelpad=12,
    )
    ax1.set_xticks(tick_rounds)
    ax1.set_xticklabels([
        f"{n:,}\n({n / total_compounds * 100:.1f}%)"
        for n in tick_compounds
    ])

    # Top axis: active-learning round
    ax_top = ax1.secondary_xaxis("top")
    ax_top.set_xlabel(
        "Active-learning round",
        fontsize=LABEL_SIZE,
        labelpad=12,
    )
    ax_top.set_xticks(tick_rounds)
    ax_top.set_xticklabels([str(r) for r in tick_rounds])
    ax_top.tick_params(axis="x", labelsize=TICK_SIZE, pad=8)

    ax1.tick_params(
        axis="both",
        which="major",
        labelsize=TICK_SIZE,
        pad=8,
    )

    # Title and legend
    ax1.set_title(
        f"Test active recovery: {dataset_name}",
        fontsize=TITLE_SIZE,
        pad=18,
    )

    ax1.legend(
        loc="upper left",
        fontsize=LEGEND_SIZE,
        frameon=True,
        framealpha=0.95,
        edgecolor="gray",
        facecolor="white",
    )

    fig.tight_layout(pad=1.5)

    fig.savefig(
        output_dir / "test_learning_curve.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        output_dir / "test_learning_curve.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)

    
    
def plot_test_performance(
    test_summary_df,
    dataset_name,
    output_dir,
    steps,
    batch_size
):
    test_summary_df = test_summary_df[
        test_summary_df["acquisition"] == "Greedy"
    ].copy()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = [
        ("mean_test_pr_auc", "std_test_pr_auc", "Test PR-AUC"),
        ("mean_test_roc_auc", "std_test_roc_auc", "Test ROC-AUC")
    ]

    for mean_col, std_col, metric_name in metrics:

        fig, ax = plt.subplots(
            figsize=(FIGURE_WIDTH, FIGURE_HEIGHT)
        )


        # Plot Random acquisition first, underneath greedy
        groups = list(
            test_summary_df.groupby(["acquisition", "model"])
        )

        groups.sort(
            key=lambda x: (
                x[0][0] != "random",
                x[0][1]
            )
        )

        for (acquisition, model), group in groups:
            group = group.sort_values("step")

            mean = group[mean_col].to_numpy()
            std = group[std_col].fillna(0).to_numpy()

            is_random = acquisition.lower() == "random"

            ax.plot(
                group["step"],
                mean,
                marker="o",
                linewidth=2.8,
                markersize=8,
                color=MODEL_COLORS[model],
                linestyle="-",
                label=model,
                zorder=1 if is_random else 3
            )

            ax.fill_between(
                group["step"],
                mean - std,
                mean + std,
                alpha=0.12,
                color=MODEL_COLORS[model],
                zorder=1 if is_random else 2
            )

        ax.set_xlabel(
            "Active-learning round",
            fontsize=LABEL_SIZE,
            labelpad=12
        )

        ax.set_ylabel(
            metric_name,
            fontsize=LABEL_SIZE,
            labelpad=12
        )

        ax.set_title(
            f"Active Learning Performance on Test Data",
            fontsize=TITLE_SIZE,
            pad=18
        )

        ax.set_xticks(range(steps + 1))

        ax.tick_params(
            axis="both",
            which="major",
            labelsize=TICK_SIZE,
            pad=8
        )

        ax.legend(
            loc="best",
            fontsize=LEGEND_SIZE,
            frameon=True,
            framealpha=0.95,
            edgecolor="gray",
            facecolor="white"
        )

        ax.grid(alpha=0.3)

        fig.tight_layout(pad=1.5)

        filename = (
            f"{dataset_name}_test_"
            f"{mean_col}_batch{batch_size}"
        )

        fig.savefig(
            output_dir / f"{filename}.png",
            dpi=300,
            bbox_inches="tight"
        )

        fig.savefig(
            output_dir / f"{filename}.pdf",
            bbox_inches="tight"
        )

        plt.close(fig)
        




def plot_enrichment_factor(
    summary_df,
    dataset_name,
    output_dir,
    total_compounds,
    total_actives,
    steps,
    batch_size
):

    from matplotlib.patches import Patch
    from matplotlib.colors import to_rgb

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Filter to greedy acquisition if acquisition column exists.
    df = summary_df.copy()

    if "acquisition" in df.columns:
        df = df[
            df["acquisition"].str.lower() == "greedy"
        ].copy()

    baseline_prevalence = total_actives / total_compounds

    # Aggregate replicate results.
    df = (
        df.groupby(["model", "step"], as_index=False)
        ["mean_actives"]
        .mean()
    )

    df["step"] = df["step"].astype(int)

    # Create model x step matrix.
    pivot = df.pivot(
        index="model",
        columns="step",
        values="mean_actives"
    )

    required_steps = list(range(steps + 1))

    missing_steps = [
        step for step in required_steps
        if step not in pivot.columns
    ]

    if missing_steps:
        raise ValueError(
            f"Missing screening steps: {missing_steps}"
        )

    pivot = pivot[required_steps]

    if pivot.isna().any().any():
        raise ValueError(
            "Missing model/step combinations in summary data."
        )

    # Calculate newly discovered actives per round.
    incremental = pivot.diff(axis=1)
    incremental.iloc[:, 0] = pivot.iloc[:, 0]

    if (incremental < -1e-8).any().any():
        raise ValueError(
            "Cumulative active counts decreased between steps."
        )

    incremental = incremental.clip(lower=0)

    # Calculate final EF for each model.
    total_screened = (steps + 1) * batch_size

    final_ef = (
        pivot[steps] /
        (total_screened * baseline_prevalence)
    )

    # Sort models from highest to lowest final EF.
    models = final_ef.sort_values(
        ascending=False
    ).index.tolist()

    # Figure setup.
    fig, ax = plt.subplots(
        figsize=(FIGURE_WIDTH, FIGURE_HEIGHT)
    )

    x = np.arange(len(models))
    bar_width = 0.65

    # Progressively lighten each model's original color.
    def lighten_color(color, step):

        base = np.array(to_rgb(color))

        if steps == 0:
            return base

        lighten = 0.70 * (step / steps)

        return base * (1 - lighten) + np.ones(3) * lighten

    # Stack each screening round.
    bottom = np.zeros(len(models))

    for step in range(steps + 1):

        heights = (
            incremental.loc[models, step].to_numpy() /
            (total_screened * baseline_prevalence)
        )

        step_colors = [
            lighten_color(MODEL_COLORS[model], step)
            for model in models
        ]

        ax.bar(
            x,
            heights,
            bar_width,
            bottom=bottom,
            color=step_colors,
            edgecolor="white",
            linewidth=0.7,
            zorder=3
        )

        bottom += heights

    # Annotate final EF above each bar.
    for i, model in enumerate(models):

        ax.text(
            x[i],
            final_ef[model],
            f"{final_ef[model]:.1f}x",
            ha="center",
            va="bottom",
            fontsize=ANNOTATION_SIZE,
            fontweight="bold"
        )

    # X-axis.
    ax.set_xticks(x)
    ax.set_xticklabels(
        models,
        rotation=14,
        ha="right",
        fontsize=TICK_SIZE-6
    )
    
    ax.tick_params(axis="y", labelsize=TICK_SIZE)

    ax.set_xlabel(
        "Model",
        fontsize=LABEL_SIZE,
        labelpad=12
    )

    ax.set_ylabel(
        "Cumulative Enrichment Factor",
        fontsize=LABEL_SIZE,
        labelpad=12
    )

    ax.set_title(
        f"Enrichment Factor by Model",
        fontsize=TITLE_SIZE,
        pad=18
    )

    # Leave room above bars for EF annotations.
    ax.set_ylim(
        bottom=0,
        top=max(final_ef) * 1.18
    )

    # Neutral grey legend showing screening rounds.
    legend_colors = plt.cm.Greys(
        np.linspace(0.80, 0.25, steps + 1)
    )

    legend_handles = [
        Patch(
            facecolor=legend_colors[step],
            edgecolor="white",
            label=f"Step {step}"
        )
        for step in range(steps + 1)
    ]



    ax.grid(
        axis="y",
        alpha=0.3,
        zorder=0
    )

    ax.set_axisbelow(True)

    # Reserve space for the legend underneath.
    fig.tight_layout(
        rect=[0, 0.16, 1, 1],
        pad=1.5
    )

    filename = (
        f"{dataset_name}_enrichment_factor_batch{batch_size}"
    )

    fig.savefig(
        output_dir / f"{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        output_dir / f"{filename}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)




        
        
        
        
