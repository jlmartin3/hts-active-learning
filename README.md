# HTS Active Learning

![Python](https://img.shields.io/badge/python-3.8-blue)
![License](https://img.shields.io/badge/license-MIT-orange)

A research project investigating machine-learning-guided sampling strategies for high-throughput screening (HTS). The objective is to evaluate whether greedy active learning can improve the recovery of active compounds compared with random sampling.

## Background and Attribution

**This work is heavily based on [Joshua Hesse's DataValuationPlatform](https://github.com/JoshuaHesse/DataValuationPlatform).** His original platform provided the foundation for the active-learning implementation and portions of the data-processing workflow used in this project.

This repository has since been substantially adapted and narrowed in scope to focus specifically on active learning for high-throughput screening. It is not intended to reproduce the full functionality of the original DataValuationPlatform.

Please refer to the original repository for the broader data valuation framework and its additional methods.

## Research Objectives

High-throughput screening allows researchers to experimentally evaluate large collections of compounds, but testing every available compound can be costly and time-consuming.

Active learning offers an alternative: rather than selecting compounds entirely at random, a machine-learning model guides the selection of subsequent compounds for evaluation.

This project investigates:

- **Active compound recovery:** How efficiently can a sampling strategy identify active compounds from a screening dataset?
- **Greedy active learning:** Can model-guided compound selection improve recovery compared with random sampling?
- **Model comparison:** How do different machine-learning algorithms perform when used to guide compound selection?
- **Scaffold-based evaluation:** How do sampling strategies perform when training and test sets are separated by molecular scaffold?
- **Reproducibility:** Can these experiments be consistently reproduced using a documented computational environment?

## Methodology

The project compares two primary sampling strategies:

1. **Greedy active learning:** A model is trained using currently available labeled data and used to guide selection of the next batch of compounds.
2. **Random sampling:** Compounds are selected randomly, providing a baseline against which model-guided sampling can be evaluated.

Molecular fingerprints are used to represent compounds. The active-learning implementation supports multiple machine-learning classifiers, including:

- Bernoulli Naive Bayes
- Logistic Regression
- Multilayer Perceptron (MLP)
- Stochastic Gradient Descent (SGD) classifier
- Random Forest
- LightGBM
- XGBoost

Two experimental workflows are available:

- **Training-data-only workflow:** Performs active learning using the training dataset subset.
- **Scaffold-split workflow:** Uses a scaffold-based training/test partition, allowing evaluation of active compound recovery on a held-out test set.

The scaffold-split workflow provides a more challenging assessment of model generalization to structurally distinct compounds.

## Repository Structure

```text
hts-active-learning/
├── datasets/
│   └── rCAG_RNA/
│       ├── rCAG_RNA_full.csv
│       ├── rCAG_RNA_train.csv
│       └── rCAG_RNA_test.csv
├── logs/
│   └── rCAG_RNA.txt
├── raw_data/
│   └── AID_651821_datatable.csv
├── results/
│   └── rCAG_RNA/
│       ├── learning_curve.png
│       ├── test_learning_curve.png
│       ├── summary_results.csv
│       ├── test_summary_results.csv
│       └── ...
├── scripts/
│   ├── active_learning/
│   │   ├── active_learning_functions.py
│   │   ├── AL_train_data_only.py
│   │   ├── AL_with_data_split.py
│   │   ├── plot_results.py
│   │   ├── plotting_functions.py
│   │   └── utils.py
│   └── data_processing/
│       ├── data_cleanup.py
│       ├── data_split.py
│       └── fingerprints.py
├── environment.yml
├── setup_environment.sh
├── LICENSE
└── README.md
```

- **`raw_data/`** — Original PubChem screening data used as input.
- **`datasets/`** — Cleaned screening data, molecular fingerprints, and training/test partitions. Both CSV and pickle representations are generated.
- **`scripts/data_processing/`** — Data cleanup, molecular fingerprint generation, and dataset splitting.
- **`scripts/active_learning/`** — Active-learning algorithms, experimental pipelines, and plotting utilities.
- **`results/`** — Experimental outputs, including replicate-level results, summary statistics, runtime measurements, and generated figures.
- **`logs/`** — Dataset metadata and preprocessing logs.
- **`environment.yml` and `setup_environment.sh`** — Conda environment configuration and setup instructions.

## Installation

The project uses Conda to manage its Python environment.

### 1. Install Conda

If Conda is not already installed, install [Miniconda](https://docs.anaconda.com/miniconda/) or [Anaconda](https://www.anaconda.com/).

### 2. Create the environment

From the repository root:

```bash
conda env create -f environment.yml
```

Alternatively, use the provided setup script:

```bash
bash setup_environment.sh
```

### 3. Activate the environment

```bash
conda activate hts-active-learning
```

### 4. Verify the installation

```bash
python -c "import numpy, pandas, scipy, sklearn, rdkit, lightgbm, xgboost, matplotlib, chembl_structure_pipeline, tqdm; print('Environment successfully configured.')"
```

### Environment specifications

The environment is based on Python 3.8.20 and includes the following principal dependencies:

| Package | Version |
|---|---:|
| Python | 3.8.20 |
| NumPy | 1.24.4 |
| Pandas | 1.4.0 |
| SciPy | 1.8.1 |
| scikit-learn | 1.2.2 |
| RDKit | 2022.09.5 |
| Matplotlib | 3.6.0 |
| LightGBM | 3.3.5 |
| XGBoost | 2.1.4 |
| ChEMBL Structure Pipeline | 1.2.0 |
| tqdm | Conda-resolved |

LightGBM, XGBoost, and ChEMBL Structure Pipeline are installed through pip as specified in `environment.yml`. The remaining principal scientific dependencies are installed through Conda.

## Data

The current project uses PubChem high-throughput screening data associated with an RNA repeat screening campaign.

### Raw data

The `raw_data/` directory contains the original downloaded PubChem assay table:

- `AID_651821_datatable.csv`

### Processed data

The `datasets/rCAG_RNA/` directory contains the processed screening data and molecular representations generated during preprocessing.

The processing workflow produces the full dataset, molecular fingerprints, and scaffold-based training and test partitions. The processed datasets are stored in both CSV and Python pickle formats.

## Running the Workflow

The following commands reproduce the tested `rCAG_RNA` workflow. Activate the Conda environment before running the scripts.

### 1. Data cleanup

Navigate to the data-processing directory:

```bash
cd ~/projects/hts-active-learning/scripts/data_processing
```

Run the cleanup script:

```bash
python3 data_cleanup.py --AID 651821 --filename rCAG_RNA
```

This processes the raw PubChem assay data and generates the cleaned dataset.

### 2. Molecular fingerprint generation

Generate ECFP molecular fingerprints:

```bash
python3 fingerprints.py --dataset rCAG_RNA --representation ECFP
```

### 3. Scaffold-based data splitting

Generate the scaffold-based training and test partitions:

```bash
python3 data_split.py --dataset rCAG_RNA --method scaffold
```

The resulting processed data are stored under `datasets/rCAG_RNA/`.

### 4. Active learning with a scaffold split

Navigate to the active-learning directory:

```bash
cd ~/projects/hts-active-learning/scripts/active_learning
```

Run the scaffold-split active-learning pipeline:

```bash
python3 AL_with_data_split.py \
    --dataset rCAG_RNA \
    --steps 10 \
    --batch_size 1400 \
    --replicates 10
```

This workflow performs repeated active-learning experiments using the scaffold-based training and test partitions.

### 5. Plotting and evaluation

Generate plots and evaluate the results:

```bash
python3 plot_results.py \
    --dataset rCAG_RNA \
    --steps 10 \
    --batch_size 1400 \
    --width 16 \
    --height 10 \
    --total_compounds 294964 \
    --total_actives 3722 \
    --test_compounds 73602 \
    --test_actives 931
```

Results and generated figures are stored under `results/rCAG_RNA/`.

### Alternative: Training-data-only active learning

The repository also includes a second active-learning workflow:

```bash
python3 AL_train_data_only.py \
    --dataset rCAG_RNA \
    --steps 10 \
    --batch_size 1400 \
    --replicates 10
```

Unlike the scaffold-split workflow, this pipeline operates only on the training data subset. It produces a more limited set of results and handles its own plotting, so a separate call to `plot_results.py` is not required.

## Computational Requirements

Runtime depends on the dataset size, selected models, batch size, number of active-learning steps, and number of replicates.

As a reference, the scaffold-split workflow with 10 active-learning steps, a batch size of 1,400 compounds, and 10 replicates completed in approximately **3 hours** on a system with:

- 64 GB RAM
- 16 CPU cores

This is an observed runtime on one workstation, not a minimum hardware requirement or a benchmark across different systems.

## Results and Evaluation

The primary evaluation objective is to determine whether greedy model-guided sampling identifies active compounds more efficiently than random sampling under comparable experimental conditions.

The repository includes utilities for evaluating active compound recovery, analyzing experimental performance, and generating plots.

For meaningful comparisons, keep the dataset partition, model configuration, batch size, number of active-learning steps, and random seeds consistent across sampling strategies.

## Reproducibility

To reproduce the complete scaffold-split experiment:

1. Clone the repository.
2. Create the Conda environment using `environment.yml` or `setup_environment.sh`.
3. Activate the `hts-active-learning` environment.
4. Run the data cleanup script.
5. Generate molecular fingerprints.
6. Create the scaffold-based data partitions.
7. Run `AL_with_data_split.py`.
8. Generate plots using `plot_results.py`.

## License

This project is distributed under the MIT License. See [LICENSE](LICENSE) for details.

## Acknowledgments

This work is heavily based on **[Joshua Hesse's DataValuationPlatform](https://github.com/JoshuaHesse/DataValuationPlatform)**. The original project provided an important foundation for the active-learning and data-processing workflows adapted here.
