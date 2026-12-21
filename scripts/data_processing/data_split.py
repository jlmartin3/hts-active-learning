
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Split molecular datasets into training and holdout test sets.

Methods:
    random   : Stratified random split.
    scaffold : Class-aware Bemis-Murcko scaffold split.

Default:
    80% training
    20% testing

Inputs:
    ../Datasets/<dataset>/<dataset>_full.csv
    ../Datasets_descr/<dataset>/<dataset>_full.pkl

Outputs:
    ../Datasets/<dataset>/<dataset>_train.csv
    ../Datasets/<dataset>/<dataset>_test.csv

    ../Datasets_descr/<dataset>/<dataset>_train.pkl
    ../Datasets_descr/<dataset>/<dataset>_test.pkl
"""

import argparse
import numpy as np
import pandas as pd

from pathlib import Path
from tqdm import tqdm

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from sklearn.model_selection import train_test_split


# ---------------------------------------------------------------------
# Random split
# ---------------------------------------------------------------------

def random_split(indices, labels, train_size, seed):

    train_idx, test_idx = train_test_split(
        indices,
        train_size=train_size,
        random_state=seed,
        shuffle=True,
        stratify=labels
    )

    return train_idx, test_idx


# ---------------------------------------------------------------------
# Scaffold extraction
# ---------------------------------------------------------------------

def get_scaffold(smiles):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(f"Invalid SMILES encountered: {smiles}")

    scaffold = MurckoScaffold.GetScaffoldForMol(mol)

    scaffold_smiles = Chem.MolToSmiles(
        scaffold,
        canonical=True
    )

    # Acyclic molecules have empty Bemis-Murcko scaffolds.
    # Use canonical molecular SMILES to avoid grouping every
    # acyclic molecule into one enormous group.
    if not scaffold_smiles:

        scaffold_smiles = Chem.MolToSmiles(
            mol,
            canonical=True,
            isomericSmiles=True
        )

    return scaffold_smiles





# ---------------------------------------------------------------------
# Scaffold split objective
# ---------------------------------------------------------------------

def partition_cost(
    total,
    active,
    inactive,
    target_total,
    target_active,
    target_inactive,
    total_compounds,
    total_active,
    total_inactive
):
    """
    Calculate normalized deviation from the desired training partition.

    The objective considers:
        1. Total compound count
        2. Active compound count
        3. Inactive compound count

    Deviations are normalized against the full dataset so that
    the minority active class does not get overwhelmed by total counts.
    """

    cost = (
        ((total - target_total) / max(total_compounds, 1)) ** 2
        +
        ((active - target_active) / max(total_active, 1)) ** 2
        +
        ((inactive - target_inactive) / max(total_inactive, 1)) ** 2
    )

    return cost


# ---------------------------------------------------------------------
# Scaffold split
# ---------------------------------------------------------------------

def scaffold_split(db, train_size, seed, n_restarts=50):

    rng = np.random.default_rng(seed)

    scaffold_groups = {}

    labels = db["Primary"].to_numpy(dtype=int)

    print("\nExtracting molecular scaffolds...")

    for idx, smiles in enumerate(
        tqdm(db["SMILES"], desc="Generating scaffolds", unit="mol")
    ):

        scaffold = get_scaffold(smiles)

        if scaffold not in scaffold_groups:
            scaffold_groups[scaffold] = []

        scaffold_groups[scaffold].append(idx)

    # Convert scaffold groups to arrays.
    groups = [
        np.asarray(indices, dtype=int)
        for indices in scaffold_groups.values()
    ]

    if len(groups) < 2:
        raise ValueError(
            "Scaffold splitting requires at least two distinct "
            "scaffold groups."
        )

    # Full dataset statistics.
    total_compounds = len(db)

    total_active = int(np.sum(labels == 1))
    total_inactive = int(np.sum(labels == 0))

    # Training targets.
    target_total = total_compounds * train_size
    target_active = total_active * train_size
    target_inactive = total_inactive * train_size

    # Calculate statistics for each scaffold group.
    group_stats = []

    for group in groups:

        group_labels = labels[group]

        group_stats.append({
            "indices": group,
            "total": len(group),
            "active": int(np.sum(group_labels == 1)),
            "inactive": int(np.sum(group_labels == 0))
        })

    print(
        f"\nAssigning {len(groups):,} scaffold groups "
        f"using {n_restarts} randomized attempts..."
    )

    best_assignment = None
    best_cost = float("inf")

    # -------------------------------------------------------------
    # Randomized optimization
    # -------------------------------------------------------------

    for restart in range(n_restarts):

        # Randomize ordering among groups of equal size.
        tie_breakers = rng.random(len(group_stats))

        order = sorted(
            range(len(group_stats)),
            key=lambda idx: (
                -group_stats[idx]["total"],
                tie_breakers[idx]
            )
        )

        train_groups = []
        train_counts = {
            "total": 0,
            "active": 0,
            "inactive": 0
        }

        selected = np.zeros(len(group_stats), dtype=bool)

        # ---------------------------------------------------------
        # First pass: largest scaffold groups first
        # ---------------------------------------------------------

        for group_idx in order:

            group = group_stats[group_idx]

            # Cost before adding this group.
            current_cost = partition_cost(
                total=train_counts["total"],
                active=train_counts["active"],
                inactive=train_counts["inactive"],
                target_total=target_total,
                target_active=target_active,
                target_inactive=target_inactive,
                total_compounds=total_compounds,
                total_active=total_active,
                total_inactive=total_inactive
            )

            # Cost after adding this group.
            candidate_cost = partition_cost(
                total=train_counts["total"] + group["total"],
                active=train_counts["active"] + group["active"],
                inactive=train_counts["inactive"] + group["inactive"],
                target_total=target_total,
                target_active=target_active,
                target_inactive=target_inactive,
                total_compounds=total_compounds,
                total_active=total_active,
                total_inactive=total_inactive
            )

            # Add the complete scaffold group only if it improves
            # the training partition's composition.
            if candidate_cost < current_cost:

                train_groups.append(group_idx)
                selected[group_idx] = True

                train_counts["total"] += group["total"]
                train_counts["active"] += group["active"]
                train_counts["inactive"] += group["inactive"]

        # ---------------------------------------------------------
        # Second pass: revisit skipped groups, smallest first
        # ---------------------------------------------------------

        skipped_groups = [
            idx for idx in range(len(group_stats))
            if not selected[idx]
        ]

        skipped_groups.sort(
            key=lambda idx: group_stats[idx]["total"]
        )

        for group_idx in skipped_groups:

            group = group_stats[group_idx]

            current_cost = partition_cost(
                total=train_counts["total"],
                active=train_counts["active"],
                inactive=train_counts["inactive"],
                target_total=target_total,
                target_active=target_active,
                target_inactive=target_inactive,
                total_compounds=total_compounds,
                total_active=total_active,
                total_inactive=total_inactive
            )

            candidate_cost = partition_cost(
                total=train_counts["total"] + group["total"],
                active=train_counts["active"] + group["active"],
                inactive=train_counts["inactive"] + group["inactive"],
                target_total=target_total,
                target_active=target_active,
                target_inactive=target_inactive,
                total_compounds=total_compounds,
                total_active=total_active,
                total_inactive=total_inactive
            )

            if candidate_cost < current_cost:

                train_groups.append(group_idx)
                selected[group_idx] = True

                train_counts["total"] += group["total"]
                train_counts["active"] += group["active"]
                train_counts["inactive"] += group["inactive"]

        # ---------------------------------------------------------
        # Evaluate this complete assignment
        # ---------------------------------------------------------

        if len(train_groups) == 0 or len(train_groups) == len(groups):
            continue

        total_cost = partition_cost(
            total=train_counts["total"],
            active=train_counts["active"],
            inactive=train_counts["inactive"],
            target_total=target_total,
            target_active=target_active,
            target_inactive=target_inactive,
            total_compounds=total_compounds,
            total_active=total_active,
            total_inactive=total_inactive
        )

        if total_cost < best_cost:

            best_cost = total_cost

            best_assignment = selected.copy()

    if best_assignment is None:
        raise RuntimeError(
            "Unable to generate a valid scaffold split."
        )

    # -------------------------------------------------------------
    # Construct final partitions
    # -------------------------------------------------------------

    train_idx = np.concatenate([
        group_stats[idx]["indices"]
        for idx in np.where(best_assignment)[0]
    ])

    # Test is the complement of training.
    test_mask = np.ones(total_compounds, dtype=bool)
    test_mask[train_idx] = False

    test_idx = np.where(test_mask)[0]

    # Preserve original dataset ordering.
    train_idx = np.sort(train_idx)

    # -------------------------------------------------------------
    # Report assignment quality
    # -------------------------------------------------------------

    actual_train_size = len(train_idx)
    actual_test_size = len(test_idx)

    print("\nBest scaffold assignment:")
    print(f"Training compounds: {actual_train_size:,}")
    print(f"Test compounds:     {actual_test_size:,}")

    print(
        f"Training fraction:  "
        f"{actual_train_size / total_compounds:.2%}"
    )

    print(
        f"Target fraction:    "
        f"{train_size:.2%}"
    )

    print(
        f"Training deviation: "
        f"{abs(actual_train_size / total_compounds - train_size):.2%}"
    )

    print(f"Training scaffolds: {int(np.sum(best_assignment)):,}")
    print(f"Test scaffolds:     {len(groups) - int(np.sum(best_assignment)):,}")

    return train_idx, test_idx






# ---------------------------------------------------------------------
# Class distribution report
# ---------------------------------------------------------------------

def report_class_balance(db, train_idx, test_idx):

    print("\n" + "=" * 65)
    print("CLASS BALANCE")
    print("=" * 65)

    print(
        f"{'Partition':<12}"
        f"{'Total':>12}"
        f"{'Active':>12}"
        f"{'Inactive':>12}"
        f"{'Active %':>12}"
    )

    print("-" * 65)

    for name, idx in (
        ("Full", np.arange(len(db))),
        ("Train", train_idx),
        ("Test", test_idx)
    ):

        labels = db.iloc[idx]["Primary"].to_numpy(dtype=int)

        total = len(labels)
        active = int(np.sum(labels == 1))
        inactive = int(np.sum(labels == 0))

        active_pct = active / total * 100 if total else 0

        print(
            f"{name:<12}"
            f"{total:>12,}"
            f"{active:>12,}"
            f"{inactive:>12,}"
            f"{active_pct:>11.2f}%"
        )

    print("=" * 65)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main(dataset, method, representation, train_size, seed):

    project_root = Path("../../")

    datasets_dir = project_root / "datasets"
    descriptors_dir = project_root / "datasets"

    dataset_dir = datasets_dir / dataset
    descriptor_dir = descriptors_dir / dataset

    csv_path = dataset_dir / f"{dataset}_full.csv"

    fingerprint_path = (
        descriptor_dir /
        f"{dataset}_full.pkl"
    )

    # -----------------------------------------------------------------
    # Validate input files
    # -----------------------------------------------------------------

    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    if not fingerprint_path.exists():
        raise FileNotFoundError(
            f"Fingerprint file not found: {fingerprint_path}"
        )

    if not 0 < train_size < 1:
        raise ValueError("train_size must be between 0 and 1.")

    # -----------------------------------------------------------------
    # Load dataset and fingerprints
    # -----------------------------------------------------------------

    print(f"\nLoading dataset: {dataset}")

    db = pd.read_csv(csv_path)
    fingerprints = pd.read_pickle(fingerprint_path)

    print("Dataset shape:", db.shape)
    print("Fingerprint shape:", fingerprints.shape)

    if len(db) != len(fingerprints):
        raise ValueError(
            "Dataset and fingerprint row counts do not match. "
            "Cannot safely split."
        )

    if "SMILES" not in db.columns:
        raise ValueError("Dataset must contain a SMILES column.")

    if "Primary" not in db.columns:
        raise ValueError("Dataset must contain a Primary activity column.")

    # Validate activity labels.
    labels = pd.to_numeric(
        db["Primary"],
        errors="coerce"
    )

    if labels.isna().any():
        raise ValueError(
            "Primary contains missing or non-numeric activity labels."
        )

    if not set(labels.unique()).issubset({0, 1}):
        raise ValueError(
            "Primary must contain only binary labels: 0 and 1."
        )

    db["Primary"] = labels.astype(int)

    if db["Primary"].nunique() != 2:
        raise ValueError(
            "Dataset must contain both active (1) and inactive (0) compounds."
        )

    if db["Primary"].value_counts().min() < 2:
        raise ValueError(
            "At least two compounds from each class are required."
        )

    indices = np.arange(len(db))

    # -----------------------------------------------------------------
    # Perform split
    # -----------------------------------------------------------------

    print(f"\nSplit method: {method}")

    if method == "random":

        train_idx, test_idx = random_split(
            indices,
            db["Primary"].to_numpy(),
            train_size,
            seed
        )

    elif method == "scaffold":

        train_idx, test_idx = scaffold_split(
            db,
            train_size,
            seed
        )

    else:
        raise ValueError(f"Unknown split method: {method}")

    # -----------------------------------------------------------------
    # Validate partitions
    # -----------------------------------------------------------------

    if len(np.intersect1d(train_idx, test_idx)) != 0:
        raise RuntimeError("Training and test partitions overlap.")

    if len(train_idx) + len(test_idx) != len(db):
        raise RuntimeError("Some compounds were lost during splitting.")

    if len(train_idx) == 0 or len(test_idx) == 0:
        raise RuntimeError("One of the partitions is empty.")

    # -----------------------------------------------------------------
    # Save partitions
    # -----------------------------------------------------------------

    print("\nSaving partitions...")

    splits = {
        "train": train_idx,
        "test": test_idx
    }

    for name, idx in splits.items():

        split_db = db.iloc[idx].reset_index(drop=True)

        split_fingerprints = (
            fingerprints.iloc[idx].reset_index(drop=True)
        )

        csv_output = dataset_dir / f"{dataset}_{name}.csv"

        fingerprint_output = (
            descriptor_dir /
            f"{dataset}_{name}.pkl"
        )

        split_db.to_csv(csv_output, index=False)
        split_fingerprints.to_pickle(fingerprint_output)

        print(f"Saved: {csv_output}")
        print(f"Saved: {fingerprint_output}")

    # -----------------------------------------------------------------
    # Verify scaffold separation
    # -----------------------------------------------------------------

    if method == "scaffold":

        print("\nVerifying scaffold separation...")

        train_scaffolds = {
            get_scaffold(smiles)
            for smiles in db.iloc[train_idx]["SMILES"]
        }

        test_scaffolds = {
            get_scaffold(smiles)
            for smiles in db.iloc[test_idx]["SMILES"]
        }

        overlap = train_scaffolds & test_scaffolds

        print("Training scaffolds:", len(train_scaffolds))
        print("Test scaffolds:", len(test_scaffolds))
        print("Overlapping scaffolds:", len(overlap))

        if overlap:
            raise RuntimeError(
                "Scaffold overlap detected between training and test sets."
            )

    # -----------------------------------------------------------------
    # Report results
    # -----------------------------------------------------------------

    print("\n" + "=" * 65)
    print("DATA SPLIT SUMMARY")
    print("=" * 65)

    print(f"Dataset: {dataset}")
    print(f"Method: {method}")
    print(f"Seed: {seed}")
    print(f"Training fraction requested: {train_size:.0%}")

    report_class_balance(db, train_idx, test_idx)

    print("\nSplitting completed successfully.")


# ---------------------------------------------------------------------
# Command-line arguments
# ---------------------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Random or class-aware scaffold splitting."
    )

    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Dataset name or 'all'."
    )

    parser.add_argument(
        "--method",
        type=str,
        default="random",
        choices=["random", "scaffold"],
        help="Splitting method."
    )

    parser.add_argument(
        "--representation",
        type=str,
        default="ecfp",
        help="Fingerprint filename suffix."
    )

    parser.add_argument(
        "--train_size",
        type=float,
        default=0.80,
        help="Training fraction (default: 0.80)."
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed."
    )

    args = parser.parse_args()

    datasets = (
        [
            d.name
            for d in Path("../../datasets").iterdir()
            if d.is_dir()
        ]
        if args.dataset.lower() == "all"
        else [args.dataset]
    )

    for dataset in datasets:

        main(
            dataset=dataset,
            method=args.method,
            representation=args.representation.lower(),
            train_size=args.train_size,
            seed=args.seed
        )

