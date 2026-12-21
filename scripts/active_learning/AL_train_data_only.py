#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compare multiple greedy active-learning classifiers against random sampling
on the training set only.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.naive_bayes import BernoulliNB
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils import get_labels
from active_learning_functions import greedy_actives_found, random_actives_found
from plotting_functions import plot_greedy_training


# ---------------------------------------------------------------------
# Models to evaluate
# ---------------------------------------------------------------------
def get_models(seed, y_train):
    y_train = np.asarray(y_train).ravel()

    negatives = np.sum(y_train == 0)
    positives = np.sum(y_train == 1)

    if positives == 0:
        raise ValueError("Training labels contain no active compounds.")

    scale_pos_weight = negatives / positives

    return {
        "NaiveBayes": BernoulliNB(alpha=1.0),
        "NeuralNetwork": MLPClassifier(
            hidden_layer_sizes=(256, 128),
            activation="relu",
            solver="adam",
            alpha=0.0001,
            learning_rate_init=0.001,
            max_iter=300,
            early_stopping=False,
            random_state=seed,
        ),
        "LogisticRegression": LogisticRegression(
            class_weight="balanced",
            solver="liblinear",
            max_iter=1000,
            random_state=seed,
        ),
        "SVM": SGDClassifier(
            loss="hinge",
            class_weight="balanced",
            max_iter=1000,
            tol=1e-3,
            random_state=seed,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            n_jobs=-1,
            class_weight="balanced",
            random_state=seed,
        ),
        "LightGBM": LGBMClassifier(
            random_state=seed,
            verbosity=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=seed,
        ),
    }


# ---------------------------------------------------------------------
# Command-line arguments
# ---------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare greedy active-learning models against random sampling."
    )
    parser.add_argument("--dataset")
    parser.add_argument(
        "--representation",
        default="ECFP",
        choices=["ECFP", "RDKIT", "ecfp", "rdkit"],
    )
    parser.add_argument("--steps", default=5, type=int)
    parser.add_argument("--batch_size", default=0, type=float)
    parser.add_argument("--replicates", default=5, type=int)
    parser.add_argument("--seed", default=777, type=int)
    return parser.parse_args()


# ---------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------
def main(
    dataset,
    representation,
    steps,
    batch_size,
    replicates,
    seed,
):
    datasets_dir = PROJECT_ROOT / "datasets"
    descriptors_dir = PROJECT_ROOT / "datasets"
    results_dir = PROJECT_ROOT / "results" 
    results_dir.mkdir(parents=True, exist_ok=True)

    name = dataset

    rng = np.random.default_rng(seed)
    replicate_seeds = rng.integers(0, 2**31 - 1, size=replicates)

    print("\nStarting active-learning evaluation")
    print("-----------------------------------")
    print(f"Dataset:       {dataset}")
    print(f"Representation: {representation}")
    print(f"Steps:          {steps}")
    print(f"Batch size:     {batch_size} compounds")
    print(f"Replicates:     {replicates}")


    print(f"\nProcessing dataset")

    dataset_results_dir = results_dir / name
    dataset_results_dir.mkdir(parents=True, exist_ok=True)

    representation_path = descriptors_dir / name / f"{name}_train.pkl"
    x_train = pd.read_pickle(representation_path).to_numpy()

    train_csv_path = datasets_dir / name / f"{name}_train.csv"
    train_df = pd.read_csv(train_csv_path)

    y_p_train, _, _, _ = get_labels(train_df)
    y_train = np.asarray(y_p_train).ravel()

    total_compounds = len(y_train)
    total_actives = int(np.sum(y_train))

    if len(x_train) != len(y_train):
        raise ValueError(
            f"{name}: representation ({len(x_train)}) and label ({len(y_train)}) counts do not match."
        )
    if total_actives == 0:
        raise ValueError(f"{name}: training labels contain no active compounds.")

    print(f"Training compounds: {total_compounds}")
    print(f"Primary actives:    {total_actives}")

    all_results = []
    runtime_results = []

    for rep, replicate_seed in enumerate(replicate_seeds):
        replicate_seed = int(replicate_seed)
        print(f"\nReplicate {rep + 1}/{replicates} (seed={replicate_seed})")

        models = get_models(replicate_seed, y_train)

        # Random baseline
        start_time = time.perf_counter()
        random_counts = random_actives_found(
            x_train=x_train,
            y_train=y_train,
            steps=steps,
            batch_size=batch_size,
            seed=replicate_seed,
        )
        random_runtime = time.perf_counter() - start_time

        for step, count in enumerate(random_counts):
            all_results.append({
                "dataset": name,
                "replicate": rep + 1,
                "seed": replicate_seed,
                "model": "Random",
                "step": step,
                "actives_found": count,
                "fraction_of_training_actives_found": count / total_actives,
            })

        runtime_results.append({
            "dataset": name,
            "replicate": rep + 1,
            "seed": replicate_seed,
            "model": "Random",
            "runtime_seconds": random_runtime,
        })
        print(f"  Random baseline after {steps} rounds: {random_counts[-1]}")

        # Greedy active learning
        for model_name, model in models.items():
            print(f"  Running {model_name}...")
            start_time = time.perf_counter()
            greedy_counts = greedy_actives_found(
                x_train=x_train,
                y_train=y_train,
                steps=steps,
                batch_size=batch_size,
                seed=replicate_seed,
                model=model,
            )
            greedy_runtime = time.perf_counter() - start_time

            if len(greedy_counts) != steps + 1:
                raise ValueError(
                    f"{model_name} returned {len(greedy_counts)} results; "
                    f"expected {steps + 1}."
                )

            for step, count in enumerate(greedy_counts):
                all_results.append({
                    "dataset": name,
                    "replicate": rep + 1,
                    "seed": replicate_seed,
                    "model": model_name,
                    "step": step,
                    "actives_found": count,
                    "fraction_of_training_actives_found": count / total_actives,
                })

            runtime_results.append({
                "dataset": name,
                "replicate": rep + 1,
                "seed": replicate_seed,
                "model": model_name,
                "runtime_seconds": greedy_runtime,
            })

            print(f"    Actives found after {steps} rounds: {greedy_counts[-1]}")

        results_df = pd.DataFrame(all_results)
        results_df.to_csv(dataset_results_dir / "replicate_results.csv", index=False)

        summary_df = (
            results_df
            .groupby(["model", "step"])
            .agg(
                mean_actives=("actives_found", "mean"),
                std_actives=("actives_found", "std"),
                mean_fraction=("fraction_of_training_actives_found", "mean"),
                std_fraction=("fraction_of_training_actives_found", "std"),
            )
            .reset_index()
        )

        runtime_df = pd.DataFrame(runtime_results)
        runtime_summary = (
            runtime_df
            .groupby("model")
            .agg(
                mean_runtime_seconds=("runtime_seconds", "mean"),
                std_runtime_seconds=("runtime_seconds", "std"),
            )
            .reset_index()
        )

        summary_df = summary_df.merge(runtime_summary, on="model", how="left")
        summary_df.to_csv(dataset_results_dir / "summary_results.csv", index=False)
        runtime_df.to_csv(dataset_results_dir / "runtime_results.csv", index=False)

        plot_greedy_training(
            summary_df=summary_df,
            dataset_name=name,
            output_dir=dataset_results_dir,
            total_compounds=total_compounds,
            total_actives=total_actives,
            steps=steps,
            batch_size=batch_size,
        )


if __name__ == "__main__":
    args = parse_args()
    main(
        dataset=args.dataset,
        representation=args.representation,
        steps=args.steps,
        batch_size=args.batch_size,
        replicates=args.replicates,
        seed=args.seed
    )
