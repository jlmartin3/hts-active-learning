
##
![](main-figure.png)

# HTS Active Learning

A machine-learning framework for evaluating active-learning strategies in high-throughput screening (HTS), with an emphasis on compound selection efficiency and generalization to chemically distinct compounds.

## Overview

This project adapts and extends Joshua Hesse's [DataValuationPlatform](https://github.com/JoshuaHesse/DataValuationPlatform) for machine-learning-guided compound selection in high-throughput screening.

The project investigates how different machine-learning models and active-learning strategies perform when identifying active compounds from large chemical libraries. Particular emphasis is placed on evaluating model performance using scaffold-based train/test splits, allowing assessment of generalization to compounds with chemically distinct molecular scaffolds.

The current implementation includes:
- Multiple machine-learning models for active-learning experiments.
- Greedy active learning and random-sampling baselines.
- Scaffold-based train/test partitioning.
- Independent evaluation on a held-out test set.
- Performance and runtime analysis across repeated experiments.

## Background and Attribution

This work is heavily based on Joshua Hesse's [DataValuationPlatform](https://github.com/JoshuaHesse/DataValuationPlatform).

The original platform provides much of the underlying active-learning infrastructure and experimental framework. This repository adapts that work for HTS compound screening and extends the experimental evaluation through additional model comparisons, scaffold-based data partitioning, and independent holdout testing.

## Research Objectives

The primary objectives are to:

1. Evaluate the ability of active-learning strategies to recover active compounds efficiently from HTS datasets.
2. Compare the performance of different machine-learning models when used for iterative compound selection.
3. Evaluate generalization to chemically distinct compounds using scaffold-based train/test splits.
4. Compare active-learning performance against random sampling.
5. Characterize performance across repeated experiments using enrichment and predictive-performance metrics.

## Methodology

### Active Learning

The active-learning pipeline iteratively selects batches of compounds for model training. Models are retrained as additional compounds become available, allowing evaluation of how efficiently each strategy identifies active compounds.

The current implementation includes:
- Greedy active learning
- Random sampling

### Machine-Learning Models

The following models are currently implemented in the experimental pipeline:

- Bernoulli Naive Bayes
- Logistic Regression
- Multilayer Perceptron (MLP)
- Stochastic Gradient Descent (SGD) classifier
- Random Forest
- LightGBM
- XGBoost

### Scaffold-Based Evaluation

Unlike an evaluation based solely on random train/test partitioning, this project uses molecular scaffold splitting to separate compounds into training and test partitions.

This reduces the likelihood that structurally similar compounds appear in both partitions, providing a more demanding assessment of model generalization.

The active-learning experiments operate on the training partition. The held-out test partition is kept separate and used for independent model evaluation.

For the current rCAG_RNA experiment:

| Partition | Compounds | Active compounds |
|---|---:|---:|
| Training | 294,964 | 3,722 |
| Test | 73,602 | 931 |
| Total | 368,566 | 4,653 |

### Evaluation Metrics

The experimental pipeline records performance across repeated runs and includes:

- ROC-AUC
- PR-AUC
- Enrichment factor
- Learning curves
- Runtime measurements

These measurements support comparison of both compound-selection efficiency and predictive performance.

## Repository Structure

```text
hts-active-learning/
├── datasets/
│   └── rCAG_RNA/
│       ├── rCAG_RNA_full.csv
│       ├── rCAG_RNA_train.csv
│       └── rCAG_RNA_test.csv
├── logs/
│   ├── dataset_metadata.csv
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

Processed datasets are saved in CSV and pickle formats. The repository structure above omits the pickle files for brevity.

## Installation

The project uses Conda to manage its Python environment.

Create the environment using:

```bash
conda env create -f environment.yml
```

Alternatively, use the setup script:

```bash
bash setup_environment.sh
```

Activate the environment:

```bash
conda activate hts-active-learning
```

## Data Processing

The current example uses PubChem HTS data from assay AID 651821.

Run the preprocessing scripts from the data-processing directory:

```bash
cd scripts/data_processing

python3 data_cleanup.py --AID 651821 --filename rCAG_RNA

python3 fingerprints.py --dataset rCAG_RNA --representation ECFP

python3 data_split.py --dataset rCAG_RNA --method scaffold
```

The processing pipeline performs dataset cleanup, generates molecular fingerprints, and creates scaffold-based training and test partitions.

## Running Active Learning

### Scaffold-Split Experiments

Run the active-learning pipeline from the active-learning directory:

```bash
cd scripts/active_learning

python3 AL_with_data_split.py \
    --dataset rCAG_RNA \
    --steps 10 \
    --batch_size 1400 \
    --replicates 10
```

This workflow performs iterative active-learning experiments using the training partition while retaining the scaffold-separated test set for independent evaluation.

### Training-Data-Only Experiments

An alternative workflow operates exclusively on the training data:

```bash
python3 AL_train_data_only.py \
    --dataset rCAG_RNA \
    --steps 10 \
    --batch_size 1400 \
    --replicates 10
```

This provides a training-data-only experimental configuration without the separate holdout evaluation workflow.

## Results and Analysis

Experiment outputs are stored in:

```text
results/rCAG_RNA/
```

The results directory includes replicate-level measurements, summary statistics, runtime measurements, enrichment-factor plots, and ROC-AUC and PR-AUC evaluations.

For scaffold-split experiments, generate plots and evaluation summaries using:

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

Run this command from `scripts/active_learning`.

## Reproducibility

Experiments use repeated runs to characterize variability in active-learning performance. Dataset preprocessing, scaffold splitting, model configurations, and experimental parameters are recorded in the repository's scripts and logs.

The scaffold-split experiment described above uses 10 active-learning steps, a batch size of 1,400 compounds, and 10 replicates.

On the development workstation, this configuration required approximately three hours to complete. Runtime will vary depending on hardware and software configuration.


## Hardware and Software Environment

Experiments were conducted on a local workstation with the following configuration:

| Component | Specification |
|---|---|
| CPU | Intel Xeon W-2135 @ 3.70 GHz |
| CPU Cores / Threads | 6 cores / 12 threads |
| Memory | 64 GB RAM |
| GPU | NVIDIA GeForce RTX 3070 |
| GPU Memory | 8 GB VRAM |
| GPU Driver | NVIDIA 580.196.07 |
| CUDA Driver Compatibility | CUDA 13.0 |
| Operating System | Ubuntu 26.04.1 LTS |
| Linux Kernel | 7.0.0-48-generic |
| Python | 3.8.20 |
| Conda | 26.1.1 |

The scaffold-split active-learning experiments (10 iterations, batch size of 1,400 compounds, and 10 replicates) required approximately 3 hours on this workstation. Actual runtime will vary depending on hardware and software configuration.
 

## Acknowledgments

This project builds substantially on the work of Joshua Hesse and his [DataValuationPlatform](https://github.com/JoshuaHesse/DataValuationPlatform). The original platform provided the foundation for the active-learning infrastructure adapted and extended here.
