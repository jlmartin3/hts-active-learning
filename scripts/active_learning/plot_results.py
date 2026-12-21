
import argparse
from pathlib import Path

import pandas as pd
import plotting_functions


def main():

    parser = argparse.ArgumentParser(
        description="Regenerate active-learning plots from saved results."
    )

    parser.add_argument(
        "--dataset",
        type=str,
        required=True
    )

    parser.add_argument(
        "--steps",
        type=int,
        required=True
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        required=True
    )

    parser.add_argument(
        "--width",
        type=float,
        default=12
    )

    parser.add_argument(
        "--height",
        type=float,
        default=10
    )

    parser.add_argument(
        "--total_compounds",
        type=int,
        required=True
    )

    parser.add_argument(
        "--total_actives",
        type=int,
        required=True
    )

    parser.add_argument(
        "--test_compounds",
        type=int,
        required=True
    )

    parser.add_argument(
        "--test_actives",
        type=int,
        required=True
    )

    args = parser.parse_args()

    # Set figure dimensions in plotting_functions.py
    plotting_functions.FIGURE_WIDTH = float(args.width)
    plotting_functions.FIGURE_HEIGHT = float(args.height)

    print(
        f"Plot dimensions set to: "
        f"{plotting_functions.FIGURE_WIDTH} x {plotting_functions.FIGURE_HEIGHT}"
    )

    # Locate project directory
    project_dir = Path(__file__).resolve().parents[3]

    # Results directory
    results_dir = (
        Path(__file__).resolve().parents[2]
        / "results"
        / args.dataset
    )

    if not results_dir.exists():
        raise FileNotFoundError(
            f"Results directory not found: {results_dir}"
        )

    # Load saved summary data
    summary_df = pd.read_csv(
        results_dir / "summary_results.csv"
    )

    test_summary_df = pd.read_csv(
        results_dir / "test_summary_results.csv"
    )

    print(f"\nGenerating plots for: {args.dataset}")
    print(f"Results directory: {results_dir}")
    print(f"Figure dimensions: {args.width} x {args.height}\n")

    # Training acquisition plot
    plotting_functions.plot_greedy_training(
        summary_df=summary_df,
        dataset_name=args.dataset,
        output_dir=results_dir,
        total_compounds=args.total_compounds,
        total_actives=args.total_actives,
        steps=args.steps,
        batch_size=args.batch_size
    )

    # Test active recovery plot
    plotting_functions.plot_test_recovery(
        test_summary_df=test_summary_df,
        dataset_name=args.dataset,
        output_dir=results_dir,
        total_compounds=args.test_compounds,
        total_actives=args.test_actives,
        steps=args.steps,
        batch_size=args.batch_size
    )

    # Test predictive performance plots
    plotting_functions.plot_test_performance(
        test_summary_df=test_summary_df,
        dataset_name=args.dataset,
        output_dir=results_dir,
        steps=args.steps,
        batch_size=args.batch_size
    )
    
    plotting_functions.plot_enrichment_factor(
        summary_df=summary_df,
        dataset_name=args.dataset,
        output_dir=results_dir,
        total_compounds=args.total_compounds,
        total_actives=args.total_actives,
        steps=args.steps,
        batch_size=args.batch_size
    )

    print("\nAll plots regenerated successfully.")


if __name__ == "__main__":
    main()

