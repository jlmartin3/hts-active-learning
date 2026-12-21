
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compare greedy active learning against random sampling using a fixed
scaffold split.

Models are trained exclusively on the training set.

At every active-learning checkpoint, models are evaluated on the
entire held-out test set.
"""

import argparse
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



from utils import get_labels, take_rows, append_rows, load_representation

from active_learning_functions import greedy_active_learning, random_active_learning, random_test_sampling
from plotting_functions import plot_greedy_training, plot_test_recovery, plot_test_performance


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

        "NaiveBayes": BernoulliNB(
            alpha=1.0
        ),

        "NeuralNetwork": MLPClassifier(
            hidden_layer_sizes=(256, 128),
            activation="relu",
            solver="adam",
            alpha=0.0001,
            learning_rate_init=0.001,
            max_iter=300,
            early_stopping=False,
            random_state=seed
        ),

        "LogisticRegression": LogisticRegression(
            class_weight="balanced",
            solver="liblinear",
            max_iter=1000,
            random_state=seed
        ),

        "SVM": SGDClassifier(
            loss="hinge",
            class_weight="balanced",
            max_iter=1000,
            tol=1e-3,
            random_state=seed
        ),

        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            n_jobs=-1,
            class_weight="balanced",
            random_state=seed
        ),

        "LightGBM": LGBMClassifier(
            random_state=seed,
            verbosity=-1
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
            random_state=seed
        )
    }





# ---------------------------------------------------------------------
# Command-line arguments
# ---------------------------------------------------------------------

parser = argparse.ArgumentParser(
    description="Active learning with a fixed scaffold train/test split."
)

parser.add_argument(
    "--dataset"
)

parser.add_argument(
    "--representation",
    default="ECFP",
    choices=["ECFP", "RDKIT", "ecfp", "rdkit"]
)

parser.add_argument("--steps", default=5, type=int)
parser.add_argument("--batch_size", default=1400, type=int)
parser.add_argument("--replicates", default=5, type=int)
parser.add_argument("--seed", default=777, type=int)


args = parser.parse_args()


# ---------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------

def main(
    dataset,
    representation,
    steps,
    batch_size,
    replicates,
    seed
):

    # Resolve paths relative to root directory 
    project_root = Path(__file__).resolve().parent.parent.parent

    datasets_dir = project_root / "datasets"
    descriptors_dir = project_root / "datasets"

    results_dir = (
        project_root / "results" 
    )

    results_dir.mkdir(parents=True, exist_ok=True)

    name = dataset

    rng = np.random.default_rng(seed)

    replicate_seeds = rng.integers(
        0,
        2**31 - 1,
        size=replicates
    )

    print("\nStarting scaffold-split active-learning evaluation")
    print("--------------------------------------------------")
    print(f"Dataset:       {dataset}")
    print(f"Representation: {representation}")
    print(f"Steps:          {steps}")
    print(f"Batch size:     {int(batch_size)}")
    print(f"Replicates:     {replicates}")
    print(f"Seed:           {seed}")



    print(f"\nProcessing dataset")

    dataset_dir = datasets_dir / name

    dataset_results_dir = results_dir / name
    dataset_results_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------
    # Load training and test representations.
    # -------------------------------------------------------------

    x_train = load_representation(
        descriptors_dir,
        name,
        representation,
        "train"
    )

    x_test = load_representation(
        descriptors_dir,
        name,
        representation,
        "test"
    )

    # -------------------------------------------------------------
    # Load labels.
    # -------------------------------------------------------------

    train_df = pd.read_csv(
        dataset_dir / f"{name}_train.csv"
    )

    test_df = pd.read_csv(
        dataset_dir / f"{name}_test.csv"
    )

    y_p_train, _, _, _ = get_labels(train_df)
    y_p_test, _, _, _ = get_labels(test_df)

    y_train = np.asarray(y_p_train).ravel()
    y_test = np.asarray(y_p_test).ravel()

    if len(x_train) != len(y_train):
        raise ValueError(
            "Training representations and labels do not match."
        )

    if len(x_test) != len(y_test):
        raise ValueError(
            "Test representations and labels do not match."
        )

    if len(np.unique(y_test)) != 2:
        raise ValueError(
            "The held-out test set must contain both classes."
        )

    total_compounds = len(y_train)
    total_actives = int(np.sum(y_train))

    test_compounds = len(y_test)
    test_actives = int(np.sum(y_test))

    print(f"\nTraining compounds: {total_compounds}")
    print(f"Training actives:   {total_actives}")
    print(f"Test compounds:     {test_compounds}")
    print(f"Test actives:       {test_actives}")

    # -------------------------------------------------------------
    # Results containers.
    # -------------------------------------------------------------

    all_results = []
    test_results_all = []
    runtime_results = []

    # -------------------------------------------------------------
    # Replicates.
    # -------------------------------------------------------------

    for rep, replicate_seed in enumerate(replicate_seeds):

        replicate_seed = int(replicate_seed)

        print(
            f"\nReplicate {rep + 1}/{replicates} "
            f"(seed={replicate_seed})"
        )

        models = get_models(
            replicate_seed,
            y_train
        )

        # ---------------------------------------------------------
        # Random training and test baselines.
        # ---------------------------------------------------------

        print("  Running random sampling...")

        start_time = time.perf_counter()

        random_counts = random_active_learning(
            x_train=x_train,
            y_train=y_train,
            steps=steps,
            batch_size=batch_size,
            seed=replicate_seed
        )

        random_test_counts = random_test_sampling(
            y_test=y_test,
            steps=steps,
            batch_size=batch_size,
            seed=replicate_seed + 1
        )

        random_runtime = time.perf_counter() - start_time

        # Record random training recovery.
        for step, count in enumerate(random_counts):

            all_results.append({
                "dataset": name,
                "replicate": rep + 1,
                "seed": replicate_seed,
                "model": "Random",
                "step": step,
                "actives_found": count,
                "fraction_of_training_actives_found":
                    count / total_actives
            })

        # Record independent random test recovery.
        for step, count in enumerate(random_test_counts):

            test_budget = min(
                int(batch_size) * (step + 1),
                test_compounds
            )

            test_results_all.append({
                "dataset": name,
                "replicate": rep + 1,
                "seed": replicate_seed,
                "acquisition": "Random",
                "model": "Random",
                "step": step,
                "screening_budget": test_budget,
                "new_test_actives_found": (
                    count if step == 0
                    else count - random_test_counts[step - 1]
                ),
                "test_actives_found": count,
                "test_precision_at_k": count / test_budget,
                "test_recall_at_k": count / test_actives,
                "test_roc_auc": np.nan,
                "test_pr_auc": np.nan,
                "test_precision": np.nan,
                "test_recall": np.nan,
                "test_f1": np.nan
            })

        runtime_results.append({
            "replicate": rep + 1,
            "seed": replicate_seed,
            "model": "Random",
            "runtime_seconds": random_runtime
        })

        print(
            f"    Random training actives after {steps} rounds: "
            f"{random_counts[-1]} "
            f"({random_counts[-1] / total_actives * 100:.1f}%)"
        )

        print(
            f"    Random test actives after {steps} rounds: "
            f"{random_test_counts[-1]} "
            f"({random_test_counts[-1] / test_actives * 100:.1f}%)"
        )

        # ---------------------------------------------------------
        # Greedy active learning.
        # ---------------------------------------------------------

        for model_name, model in models.items():

            print(f"  Running {model_name}...")

            start_time = time.perf_counter()

            greedy_counts, greedy_test_results = greedy_active_learning(
                x_train=x_train,
                y_train=y_train,
                x_test=x_test,
                y_test=y_test,
                steps=steps,
                batch_size=batch_size,
                seed=replicate_seed,
                model=model,
                model_name=model_name
            )

            greedy_runtime = time.perf_counter() - start_time

            if len(greedy_counts) != steps + 1:
                raise ValueError(
                    f"{model_name} returned an unexpected "
                    "number of active-learning results."
                )

            # Record training recovery.
            for step, count in enumerate(greedy_counts):

                all_results.append({
                    "dataset": name,
                    "replicate": rep + 1,
                    "seed": replicate_seed,
                    "model": model_name,
                    "step": step,
                    "actives_found": count,
                    "fraction_of_training_actives_found":
                        count / total_actives
                })

            # Record test recovery and predictive metrics.
            for result in greedy_test_results:

                test_results_all.append({
                    "dataset": name,
                    "replicate": rep + 1,
                    "seed": replicate_seed,
                    **result
                })

            runtime_results.append({
                "replicate": rep + 1,
                "seed": replicate_seed,
                "model": model_name,
                "runtime_seconds": greedy_runtime
            })

            print(
                f"    Training actives after {steps} rounds: "
                f"{greedy_counts[-1]} "
                f"({greedy_counts[-1] / total_actives * 100:.1f}%)"
            )

            greedy_test_actives = (
                greedy_test_results[-1]["test_actives_found"]
            )

            print(
                f"    Testing actives after {steps} rounds: "
                f"{greedy_test_actives} "
                f"({greedy_test_actives / test_actives * 100:.1f}%)"
            )

            print(
                f"    Final test ROC-AUC: "
                f"{greedy_test_results[-1]['test_roc_auc']:.4f}"
            )

            print(
                f"    Final test PR-AUC:  "
                f"{greedy_test_results[-1]['test_pr_auc']:.4f}"
            )
        # -------------------------------------------------------------
        # Save training-set active recovery results.
        # -------------------------------------------------------------

        results_df = pd.DataFrame(all_results)
        
        dataset_results_dir.mkdir(parents=True, exist_ok=True)

        results_df.to_csv(
            dataset_results_dir / "replicate_results.csv",
            index=False
        )

        summary_df = (
            results_df
            .groupby(["model", "step"])
            .agg(
                mean_actives=("actives_found", "mean"),
                std_actives=("actives_found", "std"),
                mean_fraction=(
                    "fraction_of_training_actives_found", "mean"
                ),
                std_fraction=(
                    "fraction_of_training_actives_found", "std"
                )
            )
            .reset_index()
        )

        # -------------------------------------------------------------
        # Save held-out test results.
        # -------------------------------------------------------------

        test_results_df = pd.DataFrame(test_results_all)

        test_results_df.to_csv(
            dataset_results_dir / "test_replicate_results.csv",
            index=False
        )

        
        test_summary_df = (
            test_results_df
            .groupby(["acquisition", "model", "step"])
            .agg(
                mean_screening_budget=("screening_budget", "mean"),

                mean_test_actives_found=(
                    "test_actives_found", "mean"
                ),
                std_test_actives_found=(
                    "test_actives_found", "std"
                ),

                mean_test_precision_at_k=(
                    "test_precision_at_k", "mean"
                ),
                std_test_precision_at_k=(
                    "test_precision_at_k", "std"
                ),

                mean_test_recall_at_k=(
                    "test_recall_at_k", "mean"
                ),
                std_test_recall_at_k=(
                    "test_recall_at_k", "std"
                ),

                mean_test_roc_auc=("test_roc_auc", "mean"),
                std_test_roc_auc=("test_roc_auc", "std"),

                mean_test_pr_auc=("test_pr_auc", "mean"),
                std_test_pr_auc=("test_pr_auc", "std"),

                mean_test_precision=("test_precision", "mean"),
                std_test_precision=("test_precision", "std"),

                mean_test_recall=("test_recall", "mean"),
                std_test_recall=("test_recall", "std"),

                mean_test_f1=("test_f1", "mean"),
                std_test_f1=("test_f1", "std")
            )
            .reset_index()
        )

        
        

        test_summary_df.to_csv(
            dataset_results_dir / "test_summary_results.csv",
            index=False
        )

        # -------------------------------------------------------------
        # Save runtime results.
        # -------------------------------------------------------------

        runtime_df = pd.DataFrame(runtime_results)

        runtime_summary = (
            runtime_df
            .groupby("model")
            .agg(
                mean_runtime_seconds=("runtime_seconds", "mean"),
                std_runtime_seconds=("runtime_seconds", "std")
            )
            .reset_index()
        )

        summary_df = summary_df.merge(
            runtime_summary,
            on="model",
            how="left"
        )

        summary_df.to_csv(
            dataset_results_dir / "summary_results.csv",
            index=False
        )

        runtime_df.to_csv(
            dataset_results_dir / "runtime_results.csv",
            index=False
        )

       

        print("\nSaved results to:")
        print(dataset_results_dir)

        print("\nFinal test performance summary:")
        print(
            test_summary_df[
                test_summary_df["step"] == steps
            ][
                [
                    "acquisition",
                    "model",
                    "mean_test_roc_auc",
                    "mean_test_pr_auc"
                ]
            ].to_string(index=False)
        )
        
        



# ---------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------

if __name__ == "__main__":

    main(
        dataset=args.dataset,
        representation=args.representation,
        steps=args.steps,
        batch_size=args.batch_size,
        replicates=args.replicates,
        seed=args.seed
    )

    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
