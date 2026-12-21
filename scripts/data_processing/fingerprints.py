
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Molecular representation generation.

Generates molecular representations for complete PubChem HTS datasets
before train/validation/test splitting.

Supported representations:
    - ECFP: Morgan fingerprints (radius 2, 2048 bits)
    - RDKIT: RDKit molecular descriptors

Input:
    ../datasets/<dataset>_full.csv

Output:
    ../datasets/<dataset>_full.pkl
"""

import os
import argparse 

import numpy as np
import pandas as pd

from tqdm import tqdm

import rdkit
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator


from typing import List, Tuple

from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------
# Command-line arguments
# ---------------------------------------------------------------------

parser = argparse.ArgumentParser(
    description=__doc__,
    formatter_class=argparse.ArgumentDefaultsHelpFormatter
)

parser.add_argument(
    '--dataset',
    default="all",
    help="Which dataset from ../datasets to process, or 'all'"
)

parser.add_argument(
    '--representation',
    default="ECFP",
    choices=["ECFP", "RDKIT", "ecfp", "rdkit"],
    help="Molecular representation to generate"
)

args = parser.parse_args()


# ---------------------------------------------------------------------
# RDKit descriptors
# ---------------------------------------------------------------------

def get_rdkit_descr(mols: List[rdkit.Chem.rdchem.Mol]
                    ) -> np.ndarray:
    
    """Calculates RDKIT mol. descriptors for a given set of molecules
           Args:
              mols:   (M,) mols to compute RDKIT descriptors  

             Returns:
              array (M, 208) of RDKIT descriptors 
    """ 
    
    # Get descriptor names
    descriptor_names = [desc[0] for desc in Descriptors._descList]
    
    # Initialize an array to store descriptor values
    results = np.empty((len(mols), len(descriptor_names)), dtype=np.float32)
    
    # Create a molecular descriptor calculator
    calc = MoleculeDescriptors.MolecularDescriptorCalculator(descriptor_names)
    
    # Loop through each molecule and compute descriptors
    for i, mol in enumerate(mols):
        # Calculate descriptors for the current molecule
        temp = calc.CalcDescriptors(mol)
        results[i] = temp
        
    # Clip extremely large or small values to a predefined range and substitute nan for 0
    np.nan_to_num(results, copy=False, nan=0.0, posinf=10e8, neginf=-10e8)

    return results



# ---------------------------------------------------------------------
# Morgan fingerprint generation
# ---------------------------------------------------------------------

def generate_ecfp(mols):

    """
    Generate Morgan fingerprints.

    Parameters:
        mols: List of RDKit molecule objects

    Returns:
        NumPy array of binary Morgan fingerprints.
        Shape: (number of molecules, 2048)
    """

    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2,
        fpSize=2048,
        includeChirality=False
    )

    fingerprints = []

    for mol in tqdm(
        mols,
        desc="Generating Morgan fingerprints",
        unit="mol"
    ):

        fp = generator.GetFingerprint(mol)

        arr = np.zeros((2048,), dtype=np.uint8)

        DataStructs.ConvertToNumpyArray(fp, arr)

        fingerprints.append(arr)

    return np.asarray(fingerprints, dtype=np.uint8)


# ---------------------------------------------------------------------
# Main representation generation function
# ---------------------------------------------------------------------

def main(dataset, representation):

    representation = representation.lower()

    # -------------------------------------------------------------
    # Select datasets
    # -------------------------------------------------------------

    if dataset != "all":
        dataset_names = [dataset]

    else:

        dataset_names = [
            x for x in os.listdir("../../datasets")
            if os.path.isdir("../../datasets/" + x)
        ]

    # -------------------------------------------------------------
    # Process datasets
    # -------------------------------------------------------------

    for name in dataset_names:

        print("\n----------------------")
        print(f"[Descriptor_calc]: Processing dataset: {name}")

        # ---------------------------------------------------------
        # Load complete dataset
        # ---------------------------------------------------------

        input_path = (
            "../../datasets/" + name + "/" + name + "_full.csv"
        )

        db = pd.read_csv(input_path)

        if "SMILES" not in db.columns:
            raise ValueError(
                f"[Descriptor_calc]: SMILES column missing in {name}"
            )

        smiles = db["SMILES"].tolist()

        print(
            f"[Descriptor_calc]: Compounds loaded: {len(smiles)}"
        )

        # ---------------------------------------------------------
        # Convert SMILES to RDKit molecules
        # ---------------------------------------------------------

        mols = [
            Chem.MolFromSmiles(s)
            for s in tqdm(
                smiles,
                desc="Parsing SMILES",
                unit="mol"
            )
        ]

        invalid_indices = [
            i for i, mol in enumerate(mols)
            if mol is None
        ]

        if invalid_indices:

            raise ValueError(
                f"[Descriptor_calc]: Found {len(invalid_indices)} "
                f"invalid SMILES in dataset {name}. "
                f"First invalid row indices: {invalid_indices[:10]}"
            )

        # ---------------------------------------------------------
        # Calculate molecular representation
        # ---------------------------------------------------------

        if representation == "rdkit":

            print(
                "[Descriptor_calc]: Calculating RDKit descriptors"
            )

            x = get_rdkit_descr(mols)

            # Scale descriptors.
            scaler = StandardScaler()

            print(
                "[Descriptor_calc]: Scaling descriptors"
            )

            x = scaler.fit_transform(x)

        else:

            print(
                "[Descriptor_calc]: Calculating Morgan fingerprints"
            )

            x = generate_ecfp(mols)

        # ---------------------------------------------------------
        # Validate representation
        # ---------------------------------------------------------

        if len(x) != len(db):

            raise ValueError(
                "[Descriptor_calc]: Representation count does not "
                "match dataset size."
            )

        if representation == "ecfp" and x.shape[1] != 2048:

            raise ValueError(
                "[Descriptor_calc]: Morgan fingerprints must "
                "contain exactly 2048 bits."
            )

        print(
            f"[Descriptor_calc]: Representation shape: {x.shape}"
        )

        # ---------------------------------------------------------
        # Save representation
        # ---------------------------------------------------------

        output_dir = "../../datasets/" + name
 
        os.makedirs(
            output_dir,
            exist_ok=True
        )

        output_path = (
            output_dir + "/" + name + "_full.pkl"
        )

        pd.DataFrame(x).to_pickle(output_path)

        print(
            f"[Descriptor_calc]: File saved at {output_path}"
        )

    print("\n[Descriptor_calc]: Representation generation completed.")


# ---------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------

if __name__ == "__main__":

    main(
        dataset=args.dataset,
        representation=args.representation
    )

        
        
        
        
        
        
        
        
        
