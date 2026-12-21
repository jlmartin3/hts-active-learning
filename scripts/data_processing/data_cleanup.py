
"""
Dataset preprocessing script.

Preprocesses a single primary HTS assay from PubChem into one complete
dataset for downstream analysis.

Steps:
    1. Load one assay
    2. Remove rows without SMILES
    3. Extract activity labels and activity scores
    4. Sanitize molecules with RDKit
    5. Remove salts using the ChEMBL structure pipeline
    6. Convert structures to canonical isomeric SMILES
    7. Merge duplicate compounds using consensus activity
    8. Save the complete processed dataset and preprocessing log

The output is saved as:
    ../Datasets/<filename>/<filename>_full.csv
"""

import os
import argparse

from tqdm import tqdm

import pandas as pd
import numpy as np

from rdkit import Chem
from chembl_structure_pipeline import standardizer


# ---------------------------------------------------------------------
# Command-line arguments
# ---------------------------------------------------------------------

parser = argparse.ArgumentParser(
    description=__doc__,
    formatter_class=argparse.ArgumentDefaultsHelpFormatter
)

parser.add_argument(
    "--AID",
    required=True,
    help="PubChem AID number of the primary assay"
)

parser.add_argument(
    "--filename",
    default="output",
    help="Name to use when saving the processed dataset"
)

args = parser.parse_args()


# ---------------------------------------------------------------------
# Duplicate processing
# ---------------------------------------------------------------------

def process_duplicates(x):
    """
    Convert duplicate measurements into a consensus binary label.

    A compound is considered active if more than 50% of its
    measurements are active.
    """
    return 1 if x > 0.5 else 0


# ---------------------------------------------------------------------
# Main preprocessing function
# ---------------------------------------------------------------------

def main(AID, filename):

    print("[cleanup]: Beginning dataset cleanup run...")
    print(f"[cleanup]: Processing primary assay AID {AID}")
    print(f"[cleanup]: Dataset will be saved as {filename}")

    logs = []

    # -------------------------------------------------------------
    # Load assay
    # -------------------------------------------------------------

    input_path = f"../../raw_data/AID_{AID}_datatable.csv"

    df = pd.read_csv(input_path, low_memory=False)

    required_columns = [
        "PUBCHEM_SID",
        "PUBCHEM_CID",
        "PUBCHEM_EXT_DATASOURCE_SMILES",
        "PUBCHEM_ACTIVITY_OUTCOME",
        "PUBCHEM_ACTIVITY_SCORE"
    ]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Input file is missing required columns: {missing_columns}"
        )

    # Remove rows without SMILES.
    df = df.dropna(
        subset=["PUBCHEM_EXT_DATASOURCE_SMILES"]
    ).copy()

    # Remove non-string SMILES entries.
    df = df[
        df["PUBCHEM_EXT_DATASOURCE_SMILES"].apply(
            lambda x: isinstance(x, str)
        )
    ].copy()

    cid = pd.to_numeric(df["PUBCHEM_CID"], errors="coerce").astype("Int64").tolist()
    sid = pd.to_numeric(df["PUBCHEM_SID"], errors="coerce").astype("Int64").tolist()
    smiles = df["PUBCHEM_EXT_DATASOURCE_SMILES"].tolist()
    activity = df["PUBCHEM_ACTIVITY_OUTCOME"].tolist()
    scores = df["PUBCHEM_ACTIVITY_SCORE"].tolist()

    n_original = len(smiles)
    n_actives_original = activity.count("Active")

    print(f"[cleanup]: Compounds before preprocessing: {n_original}")
    print(f"[cleanup]: Actives before preprocessing: {n_actives_original}")

    # -------------------------------------------------------------
    # Convert SMILES to molecules and sanitize
    # -------------------------------------------------------------

    mols = [
        Chem.MolFromSmiles(s, sanitize=True)
        for s in tqdm(smiles, desc="Parsing SMILES", unit="mol")
    ]

    # Remove molecules that RDKit could not parse.
    valid_indices = [
        i for i, mol in enumerate(mols)
        if mol is not None
    ]

    mols = [mols[i] for i in valid_indices]
    cid = [cid[i] for i in valid_indices]
    sid = [sid[i] for i in valid_indices]
    activity = [activity[i] for i in valid_indices]
    scores = [scores[i] for i in valid_indices]

    n_invalid = n_original - len(mols)

    # -------------------------------------------------------------
    # Remove salts using ChEMBL structure pipeline
    # -------------------------------------------------------------

    standardized_mols = []
    valid_indices = []

    for i, mol in enumerate(tqdm(mols, desc="Standardizing molecules", unit="mol")):

        parent_mol = standardizer.get_parent_mol(mol)[0]

        if parent_mol is not None:
            standardized_mols.append(parent_mol)
            valid_indices.append(i)

    # Keep all associated data aligned.
    cid = [cid[i] for i in valid_indices]
    sid = [sid[i] for i in valid_indices]
    activity = [activity[i] for i in valid_indices]
    scores = [scores[i] for i in valid_indices]

    n_standardization_failed = len(mols) - len(standardized_mols)

    # -------------------------------------------------------------
    # Convert standardized molecules to canonical SMILES
    # -------------------------------------------------------------

    smiles = [
        Chem.MolToSmiles(
            mol,
            canonical=True,
            isomericSmiles=True
        )
        for mol in standardized_mols
    ]

    # -------------------------------------------------------------
    # Convert activity labels to binary
    # -------------------------------------------------------------

    activity = np.array([
        1 if label == "Active" else 0
        for label in activity
    ])

    scores = np.asarray(scores)

    # -------------------------------------------------------------
    # Merge duplicate compounds using consensus activity
    # -------------------------------------------------------------

    db = pd.DataFrame({
        "SID": sid,
        "CID": cid,
        "SMILES": smiles,
        "Primary": activity,
        "Score": scores
    })

    n_before_duplicates = len(db)

    # Aggregate measurements by canonical SMILES.
    db = db.groupby(
        "SMILES",
        as_index=False
    ).agg({
        "SID": "first",
        "CID": "first",
        "Primary": "mean",
        "Score": "mean"
    })

    # Apply consensus activity threshold.
    db["Primary"] = db["Primary"].apply(process_duplicates)

    n_duplicates_removed = n_before_duplicates - len(db)

    # -------------------------------------------------------------
    # Final structure validation
    # -------------------------------------------------------------

    db["Mols"] = [
        Chem.MolFromSmiles(s)
        for s in tqdm(db["SMILES"], desc="Validating structures", unit="mol")
    ]

    db.dropna(
        subset=["Mols"],
        inplace=True
    )

    db.drop(
        columns=["Mols"],
        inplace=True
    )

    db.reset_index(drop=True, inplace=True)

    # Preserve original dataset schema.
    # There is no confirmatory assay in this dataset.
    db["Confirmatory"] = np.nan

    # -------------------------------------------------------------
    # Dataset statistics and logs
    # -------------------------------------------------------------

    n_processed = len(db)
    n_actives_processed = int(db["Primary"].sum())

    logs.append(
        f"Dataset generated from primary assay AID {AID}."
    )

    logs.append(
        "Duplicate compounds were merged using consensus activity."
    )

    logs.append(
        "No confirmatory assay or train-validation split was used."
    )

    logs.append(
        f"Primary - Compounds before preprocessing: {n_original}"
    )

    logs.append(
        f"Primary - Actives before preprocessing: {n_actives_original}"
    )

    logs.append(
        f"Primary - Invalid SMILES removed: {n_invalid}"
    )

    logs.append(
        f"Primary - Standardization failures: {n_standardization_failed}"
    )

    logs.append(
        f"Primary - Duplicate compounds removed: {n_duplicates_removed}"
    )

    logs.append(
        f"Primary - Compounds after preprocessing: {n_processed}"
    )

    logs.append(
        f"Primary - Actives after preprocessing: {n_actives_processed}"
    )

    logs.append(
        f"Primary - Compounds removed during preprocessing: "
        f"{n_original - n_processed}"
    )

    logs.append(
        f"Primary - Actives removed during preprocessing: "
        f"{n_actives_original - n_actives_processed}"
    )

    # -------------------------------------------------------------
    # Run dataset integrity tests
    # -------------------------------------------------------------

    assert db["Primary"].notna().all(), (
        "[cleanup]: Primary labels should not contain missing values."
    )

    assert db["SMILES"].is_unique, (
        "[cleanup]: Duplicate SMILES remain in the dataset."
    )

    assert set(db["Primary"].unique()).issubset({0, 1}), (
        "[cleanup]: Primary labels must be binary."
    )

    assert db["SMILES"].apply(
        lambda s: Chem.MolFromSmiles(s) is not None
    ).all(), (
        "[cleanup]: Invalid SMILES remain in the dataset."
    )

    print("[cleanup]: Dataset integrity tests passed.")

    # -------------------------------------------------------------
    # Save processed dataset
    # -------------------------------------------------------------

    output_dir = f"../../datasets/{filename}"
    os.makedirs(output_dir, exist_ok=True)

    output_path = f"{output_dir}/{filename}_full.csv"

    db.to_csv(
        output_path,
        index=False
    )

    print(f"[cleanup]: Processed dataset saved at {output_path}")

    # -------------------------------------------------------------
    # Save preprocessing log
    # -------------------------------------------------------------

    log_dir = "../../logs"
    os.makedirs(log_dir, exist_ok=True)

    log_path = f"{log_dir}/{filename}.txt"

    with open(log_path, "w") as f:
        for line in logs:
            f.write(f"{line}\n")

    print(f"[cleanup]: Log saved at {log_path}")

    # -------------------------------------------------------------
    # Final summary
    # -------------------------------------------------------------

    print("\n[cleanup]: Preprocessing completed.")
    print(f"[cleanup]: Compounds: {n_processed}")
    print(f"[cleanup]: Primary actives: {n_actives_processed}")
    print(f"[cleanup]: Invalid SMILES removed: {n_invalid}")
    print(f"[cleanup]: Standardization failures: {n_standardization_failed}")
    print(f"[cleanup]: Duplicate compounds removed: {n_duplicates_removed}")


# ---------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------

if __name__ == "__main__":

    main(
        AID=args.AID,
        filename=args.filename
    )

