
import numpy as np
import rdkit
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Scoring.Scoring import CalcBEDROC
import pandas as pd
from rdkit.Chem import Descriptors
from rdkit.ML.Descriptors import MoleculeDescriptors
from typing import List, Tuple
from rdkit import Chem, DataStructs
from scipy.sparse import issparse, vstack
import os

# ##############################################################################

def run_logger(
        mols: List[rdkit.Chem.rdchem.Mol],
        idx: List[int],
        y_f: np.ndarray,
        y_c: np.ndarray,
        flags: np.ndarray,
        flags_alt: np.ndarray,
        score: np.ndarray,
        algorithm: str
        ) -> pd.DataFrame:
    """Logs raw predictions for a given algorithm

    Args:
        mols:       (M,) mol objects from primary data
        idx:        (V,) positions of primary actives with confirmatory
                    read´out
        y_f:        (V,) false positive labels (1=FP)
        y_c:        (V,) true positive labels (1=FP)
        flags:      (V,) FP predictions
        flags_alt:  (V,) TP predictions
        algorithm:  name of the algorithm for FP/TP detection
    
    Returns:
        Dataframe (V,5) containing SMILES, true labels and raw predictions
    """
    
    #get primary actives with confirmatory measurement
    mols_subset = [mols[x] for x in idx]

    #store results in db
    smiles = [Chem.MolToSmiles(x) for x in mols_subset]
    db = pd.DataFrame({
        "SMILES": smiles,
        "False positives": y_f,
        "True positives": y_c,
        "FP - " + algorithm: flags,
        "TP - " + algorithm: flags_alt,
        "Score - " + algorithm: score
        })
    
    s = pd.DataFrame({"SMILES": ["next replicate", "starting_now"],
    "False positives": [0.0,0.0],
    "True positives": [0.0,0.0],
    "FP - " + algorithm: [0.0,0.0],
    "TP - " + algorithm: [0.0,0.0],
    "Score - " + algorithm: [0.0,0.0]
    })
    
    db = pd.concat([db, s], axis=0, ignore_index=True)
    return db


def get_ECFP(
        mols: List[rdkit.Chem.rdchem.Mol],
        radius:int = 2,
        nbits:int = 1024
        ) -> np.ndarray:
    """Calculates ECFPs for given set of molecules
    
    Args:
        mols:   (M,) mols to compute ECFPs  
        radius: radius for fragment calculation
        nbits:  bits available for folding ECFP

    Returns:
        array (M,1024) of ECFPs 
    """
    #create empty array as container for ecfp
    array = np.empty((len(mols), nbits), dtype=np.float32)

    #get ecfps in list
    fps = [AllChem.GetMorganFingerprintAsBitVect(x, radius, nbits) for x in mols]
    
    #store each element in list into array via cython
    for i in range(len(array)):
        DataStructs.ConvertToNumpyArray(fps[i], array[i])
    return array

# -----------------------------------------------------------------------------#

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



#-----------------------------------------------------------------------------#    
def get_smiles_list(mols: List[rdkit.Chem.rdchem.Mol]
            ) -> List[str]:    
    
    """    
    Calculates SMILES for a given set of molecules.
    Args:
       mols:   (M,) mols to compute RDKIT descriptors  

   Returns:
       list (M,) of SMILES strings 
    
    """

    return [Chem.MolToSmiles(mol) for mol in mols]



#-----------------------------------------------------------------------------#
def get_scaffold_rate(
        mols: List[rdkit.Chem.rdchem.Mol]
        ) -> float:
    """Computes scaffold diversity for given set of molecules
    
    Args:
        mols:   (M,) mols to check for scaffold diversity

    Returns:
        percentage of unique Murcko scaffolds in the set, as the number of
        unique Murcko scaffolds divided by the number of molecules
    """
    
    #safety check (can happen with datasets with very low % of
    #primary actives in confirmatory dataset)
    if len(mols) > 0:

        #count mols, create empty Murcko scaffold list
        tot_mols = len(mols)
        scaffs = [0]*len(mols)

        #check SMILES for Murcko scaffold
        smiles = [Chem.MolToSmiles(x) for x in mols]
        for i in range(len(mols)):
            scaffs[i] = MurckoScaffold.MurckoScaffoldSmiles(smiles[i])
        
        #remove scaffold duplicates and compare to mol count
        scaffs = list(set(scaffs))
        n_scaffs = len(scaffs)
        rate = n_scaffs * 100 / tot_mols
    else:
        rate = 0.0

    return rate

# -----------------------------------------------------------------------------#

def get_labels(
        dataframe: pd.DataFrame,
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List]:
    """Fetches all necessary labels for AIC analysis
    
    Args:
        dataframe:  (M,3) table with merged primary and confirmatory assay 
                    information

    Returns:
        A tuple containing:
            1. (M,) Primary screen labels
            2. (V,) FP labels for primary actives with confirmatory readout
            3. (V,) TP labels for primary actives with confirmatory readout
            4. (V,) Position of primary actives with confirmatory readout inside
            primary screen data

    """

    #primary labels for training ML models
    y_p = np.array(dataframe["Primary"])

    #get slice with compounds with confirmatory measurement
    selected_rows = dataframe[~dataframe['Confirmatory'].isnull()]
    
    #further cut slice to select only compounds that were primary actives
    selected_rows = selected_rows.loc[selected_rows['Primary'] == 1]
    
    #confirmatory readout becomes TP vector (primary matches confirmatory)
    y_c = np.array(selected_rows["Confirmatory"])

    #FP vector as opposite of TP vector
    y_f = (y_c - 1) * -1

    #position of final compounds in primary screen data
    idx = np.array(selected_rows.index)
    
    return y_p, y_c, y_f, idx

# ---------------------------------------------------------------------
# Descriptor loading
# ---------------------------------------------------------------------

def load_representation(descriptors_dir, name, representation, split):

    representation_name = representation.lower()

    candidates = [
        descriptors_dir / name /
        f"{name}_{representation_name}_{split}.pkl",

        descriptors_dir / name /
        f"{name}_{split}.pkl"
    ]

    for path in candidates:

        if path.exists():
            print(f"Loading representation: {path}")
            return pd.read_pickle(path).to_numpy()

    raise FileNotFoundError(
        "Could not find a molecular representation. Checked:\n"
        + "\n".join(str(path) for path in candidates)
    )

# -----------------------------------------------------------------------------#


def take_rows(x, indices):

    if hasattr(x, "iloc"):
        return x.iloc[indices]

    return x[indices]


def append_rows(x, new_rows):

    if hasattr(x, "iloc"):
        return pd.concat(
            [x, new_rows],
            ignore_index=True
        )

    if issparse(x):
        return vstack([x, new_rows])

    return np.concatenate(
        [x, new_rows],
        axis=0
    )


def initial_split(x_train, y_train, seed, batch_size):

    y_train = np.asarray(y_train).ravel()

    if len(x_train) != len(y_train):
        raise ValueError(
            "Training representations and labels do not match."
        )

    indices = np.arange(len(y_train))

    initial_size = int(batch_size)

    if initial_size >= len(indices):
        raise ValueError(
            "Initial sample must be smaller than the dataset."
        )

    idx_sampled, idx_rest = train_test_split(
        indices,
        train_size=initial_size,
        random_state=seed
    )

    x_sampled = take_rows(x_train, idx_sampled)
    y_sampled = y_train[idx_sampled]

    return x_sampled, y_sampled, idx_rest


    
