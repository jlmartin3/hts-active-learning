
"""
Functions for comparing greedy active learning with random sampling.
"""

import numpy as np

from utils import take_rows, append_rows

from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score
)
import lightgbm

def _take_rows(x, indices):
    """Select rows from NumPy arrays, pandas objects, or sparse matrices."""
    if hasattr(x, "iloc"):
        return x.iloc[indices]
    return x[indices]

def initial_split(x_train, y_train, seed, batch_size):
    """
    Create the initial labeled subset and remaining pool.


    """

    y_train = np.asarray(y_train).ravel()

    if len(x_train) != len(y_train):
        raise ValueError(
            "The number of molecular representations and labels must match."
        )

    indices = np.arange(len(y_train))


    initial_size = int(batch_size)


    if initial_size >= len(indices):
        raise ValueError("Initial sample must be smaller than the dataset.")

    idx_sampled, idx_rest = train_test_split(
        indices,
        train_size=initial_size,
        random_state=seed
    )

    x_sampled = _take_rows(x_train, idx_sampled)
    y_sampled = y_train[idx_sampled]

    return x_sampled, y_sampled, idx_rest


def greedy_actives_found(
    x_train,
    y_train,
    steps,
    batch_size,
    seed=0,
    model=None
):
    """
    Greedy active learning.

    At each round:
    1. Train a classifier on the currently sampled compounds.
    2. Score each remaining compound.
    3. Select the compounds with the highest scores.
    4. Add their known labels to the training set.

    Supports classifiers with predict_proba() or decision_function().
    """

    y_train = np.asarray(y_train).ravel()


    batch_size = int(batch_size)


    if steps < 0:
        raise ValueError("steps must be non-negative.")



    if model is None:
        model = lightgbm.LGBMClassifier(
            random_state=seed,
            verbosity=-1
        )

    # Create initial labeled subset.
    x_sampled, y_sampled, idx_rest = initial_split(
        x_train,
        y_train,
        seed,
        batch_size
    )

    # Track remaining compounds.
    x_rest = _take_rows(x_train, idx_rest)
    y_rest = y_train[idx_rest]


    # Store initial cumulative actives (round 0).
    actives_found = [int(np.sum(y_sampled))]

    for step in range(steps):

        if len(y_rest) == 0:
            break

        # Clone and fit model on currently selected compounds.
        model_clone = clone(model)
        model_clone.fit(x_sampled, y_sampled)

        # Calculate acquisition scores.
        if hasattr(model_clone, "predict_proba"):
            classes = model_clone.classes_
            active_columns = np.flatnonzero(classes == 1)

            if len(active_columns) != 1:
                raise ValueError(
                    "The model must be trained with both binary classes "
                    "(0 = inactive, 1 = active) to rank compounds by activity."
                )

            scores = model_clone.predict_proba(x_rest)[
                :, active_columns[0]
            ]

        elif hasattr(model_clone, "decision_function"):
            scores = model_clone.decision_function(x_rest)

        else:
            raise AttributeError(
                f"{type(model_clone).__name__} does not support "
                "predict_proba() or decision_function()."
            )

        # Select compounds with the highest scores.
        idx_sorted = np.argsort(scores)[::-1]

        n_select = min(batch_size, len(y_rest))
        idx_selected = idx_sorted[:n_select]

        # Add selected compounds and labels to the sample.
        x_selected = _take_rows(x_rest, idx_selected)
        y_selected = y_rest[idx_selected]

        if hasattr(x_sampled, "iloc"):
            import pandas as pd
            x_sampled = pd.concat(
                [x_sampled, x_selected],
                ignore_index=True
            )
        else:
            from scipy.sparse import issparse

            if issparse(x_sampled):
                from scipy.sparse import vstack
                x_sampled = vstack([x_sampled, x_selected])
            else:
                x_sampled = np.concatenate(
                    [x_sampled, x_selected],
                    axis=0
                )

        y_sampled = np.concatenate([y_sampled, y_selected])

        # Remove selected compounds from remaining pool.
        keep_mask = np.ones(len(y_rest), dtype=bool)
        keep_mask[idx_selected] = False

        x_rest = _take_rows(x_rest, np.flatnonzero(keep_mask))
        y_rest = y_rest[keep_mask]

        # Record cumulative actives found.
        actives_found.append(int(np.sum(y_sampled)))

    return actives_found

def random_actives_found(
    x_train,
    y_train,
    steps=5,
    batch_size=0,
    seed=0
):
    """
    Random sampling baseline.

    Uses the same initial sampling procedure and batch size as greedy
    active learning, but selects compounds randomly at each round.

    Returns
    -------
    list
        Cumulative number of actives found after each round,
        including the initial sample at step 0.
    """

    y_train = np.asarray(y_train).ravel()
    
    
    batch_size = int(batch_size)


    if steps < 0:
        raise ValueError("steps must be non-negative.")


    
    # Create the same initial labeled subset as greedy sampling.
    x_sampled, y_sampled, idx_rest = initial_split(
        x_train,
        y_train, 
        seed,
        batch_size
    )
    

    y_rest = y_train[idx_rest]

    # Local random generator makes replicates reproducible.
    rng = np.random.default_rng(seed)
    


    actives_found = [int(np.sum(y_sampled))]

    for step in range(steps):

        if len(y_rest) == 0:
            break

        # Select a random batch without replacement.
        n_select = min(batch_size, len(y_rest))

        idx_selected = rng.choice(
            len(y_rest),
            size=n_select,
            replace=False
        )

        y_selected = y_rest[idx_selected]

        # Add selected labels to the sampled set.
        y_sampled = np.concatenate([y_sampled, y_selected])

        # Remove selected compounds from the remaining pool.
        keep_mask = np.ones(len(y_rest), dtype=bool)
        keep_mask[idx_selected] = False

        y_rest = y_rest[keep_mask]

        actives_found.append(int(np.sum(y_sampled)))

    return actives_found



# ---------------------------------------------------------------------
# Test-set evaluation
# ---------------------------------------------------------------------
def evaluate_test_set(
    model,
    x_test,
    y_test,
    model_name
):

    y_test = np.asarray(y_test).ravel()

    if len(np.unique(y_test)) < 2:
        raise ValueError(
            "The test set must contain both active and inactive compounds."
        )

    if hasattr(model, "predict_proba"):

        classes = model.classes_
        active_columns = np.flatnonzero(classes == 1)

        if len(active_columns) != 1:
            raise ValueError(
                f"{model_name} was not trained with both classes."
            )

        scores = model.predict_proba(x_test)[:, active_columns[0]]
        predictions = (scores >= 0.5).astype(int)

    elif hasattr(model, "decision_function"):

        scores = model.decision_function(x_test)
        predictions = (scores >= 0).astype(int)

    else:
        raise AttributeError(
            f"{model_name} does not support probability or decision scores."
        )

    metrics = {
        "test_roc_auc": roc_auc_score(y_test, scores),
        "test_pr_auc": average_precision_score(y_test, scores),

        "test_precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "test_recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "test_f1": f1_score(
            y_test, predictions, zero_division=0
        )
    }

    return scores, metrics

# ---------------------------------------------------------------------
# Greedy active learning with test-set evaluation
# ---------------------------------------------------------------------
def greedy_active_learning(
    x_train,
    y_train,
    x_test,
    y_test,
    steps,
    batch_size,
    seed,
    model,
    model_name
):

    y_train = np.asarray(y_train).ravel()
    y_test = np.asarray(y_test).ravel()

    batch_size = int(batch_size)

    # -------------------------------------------------------------
    # Initialize training pool.
    # -------------------------------------------------------------

    #x_sampled, y_sampled, idx_rest = initial_split(
    #    x_train,
    #    y_train,
    #    seed,
    #    batch_size
    #)

    #x_rest = take_rows(x_train, idx_rest)
    #y_rest = y_train[idx_rest]
    # -------------------------------------------------------------
    # Initialize training pool.
    # Resample if the initial batch contains no active compounds.
    # -------------------------------------------------------------

    max_attempts = 100
    attempt = 0

    while True:
        x_sampled, y_sampled, idx_rest = initial_split(
            x_train,
            y_train,
            seed + attempt,
            batch_size
        )

        if np.sum(y_sampled) > 0:
            break

        attempt += 1

        if attempt >= max_attempts:
            raise RuntimeError(
                f"Could not find an initial sample containing an active "
                f"after {max_attempts} attempts."
            )

    print(
        f"Initial training sample: {np.sum(y_sampled)} active compounds "
        f"(attempt {attempt + 1})"
    )

    # Initialize remaining training pool BEFORE entering the loop.
    x_rest = take_rows(x_train, idx_rest)
    y_rest = y_train[idx_rest]

    # -------------------------------------------------------------
    # Initialize independent test screening pool.
    # -------------------------------------------------------------

    remaining_test_indices = np.arange(len(y_test))

    cumulative_test_actives = 0
    cumulative_test_screened = 0

    actives_found = []
    test_results = []

    assert len(np.unique(remaining_test_indices)) == len(
        remaining_test_indices
    )

    assert len(remaining_test_indices) == (
        len(y_test) - cumulative_test_screened
    )

    # -------------------------------------------------------------
    # Active-learning iterations.
    # -------------------------------------------------------------

    for step in range(steps + 1):

        if len(np.unique(y_sampled)) < 2:
            raise ValueError(
                f"{model_name}, seed={seed}, step={step}: "
                "the sampled training set contains only one class."
            )

        # Fit a fresh model on all training compounds screened so far.
        model_clone = clone(model)
        model_clone.fit(x_sampled, y_sampled)

        # Record cumulative training actives.
        training_actives = int(np.sum(y_sampled))

        actives_found.append(training_actives)

        # ---------------------------------------------------------
        # Evaluate predictive performance on the full test set.
        # ---------------------------------------------------------

        scores, metrics = evaluate_test_set(
            model_clone,
            x_test,
            y_test,
            model_name
        )

        # ---------------------------------------------------------
        # Screen the next batch of previously unscreened test compounds.
        # ---------------------------------------------------------

        n_select_test = min(
            batch_size,
            len(remaining_test_indices)
        )

        if n_select_test > 0:

            # Rank only compounds that have not been screened.
            remaining_scores = scores[remaining_test_indices]

            local_order = np.argsort(remaining_scores)[::-1]

            selected_test_indices = remaining_test_indices[
                local_order[:n_select_test]
            ]

            # Count newly discovered actives.
            newly_found_actives = int(
                np.sum(y_test[selected_test_indices] == 1)
            )

            cumulative_test_actives += newly_found_actives
            cumulative_test_screened += n_select_test

            # Remove screened compounds permanently.
            keep_mask = np.ones(
                len(remaining_test_indices),
                dtype=bool
            )

            keep_mask[local_order[:n_select_test]] = False

            remaining_test_indices = remaining_test_indices[keep_mask]

        # Record cumulative test recovery.
        test_precision_at_k = (
            cumulative_test_actives / cumulative_test_screened
        )

        test_recall_at_k = (
            cumulative_test_actives / np.sum(y_test)
        )

        test_results.append({
            "step": step,
            "model": model_name,
            "acquisition": "Greedy",

            "training_compounds": len(y_sampled),
            "training_actives": training_actives,

            "screening_budget": cumulative_test_screened,
            "new_test_actives_found": newly_found_actives,
            "test_actives_found": cumulative_test_actives,

            "test_precision_at_k": test_precision_at_k,
            "test_recall_at_k": test_recall_at_k,

            **metrics
        })

        # Final checkpoint: no further training acquisition.
        if step == steps or len(y_rest) == 0:
            break

        # ---------------------------------------------------------
        # Rank remaining training compounds.
        # ---------------------------------------------------------

        if hasattr(model_clone, "predict_proba"):

            classes = model_clone.classes_
            active_columns = np.flatnonzero(classes == 1)

            if len(active_columns) != 1:
                raise ValueError(
                    f"{model_name} requires both training classes "
                    "to rank compounds."
                )

            scores_train = model_clone.predict_proba(x_rest)[
                :, active_columns[0]
            ]

        elif hasattr(model_clone, "decision_function"):

            scores_train = model_clone.decision_function(x_rest)

        else:
            raise AttributeError(
                f"{model_name} cannot rank remaining compounds."
            )

        # Select the highest-scoring remaining training compounds.
        idx_sorted = np.argsort(scores_train)[::-1]

        n_select_train = min(batch_size, len(y_rest))
        idx_selected = idx_sorted[:n_select_train]

        x_selected = take_rows(x_rest, idx_selected)
        y_selected = y_rest[idx_selected]

        x_sampled = append_rows(x_sampled, x_selected)

        y_sampled = np.concatenate([
            y_sampled,
            y_selected
        ])

        # Remove selected training compounds from the pool.
        keep_mask = np.ones(len(y_rest), dtype=bool)
        keep_mask[idx_selected] = False

        remaining_indices = np.flatnonzero(keep_mask)

        x_rest = take_rows(x_rest, remaining_indices)
        y_rest = y_rest[keep_mask]

    return actives_found, test_results

# ---------------------------------------------------------------------
# Random sampling with test-set evaluation
# ---------------------------------------------------------------------
def random_active_learning(
    x_train,
    y_train,
    steps,
    batch_size,
    seed
):

    y_train = np.asarray(y_train).ravel()
    batch_size = int(batch_size)

    # Initial random training sample
    x_sampled, y_sampled, idx_rest = initial_split(
        x_train,
        y_train,
        seed,
        batch_size
    )

    y_rest = y_train[idx_rest]

    rng = np.random.default_rng(seed)

    actives_found = []

    for step in range(steps + 1):

        actives_found.append(
            int(np.sum(y_sampled))
        )

        if step == steps or len(y_rest) == 0:
            break

        # Randomly select next training batch
        n_select = min(batch_size, len(y_rest))

        idx_selected = rng.choice(
            len(y_rest),
            size=n_select,
            replace=False
        )

        y_selected = y_rest[idx_selected]

        y_sampled = np.concatenate([
            y_sampled,
            y_selected
        ])

        # Remove selected compounds
        keep_mask = np.ones(len(y_rest), dtype=bool)
        keep_mask[idx_selected] = False

        y_rest = y_rest[keep_mask]

    return actives_found
    
    
def random_test_sampling(
    y_test,
    steps,
    batch_size,
    seed
):

    y_test = np.asarray(y_test).ravel()
    batch_size = int(batch_size)

    rng = np.random.default_rng(seed)

    # Generate one random ordering of the test set.
    random_indices = rng.permutation(len(y_test))

    actives_found = []

    for step in range(steps + 1):

        top_k = min(
            batch_size * (step + 1),
            len(y_test)
        )

        selected_indices = random_indices[:top_k]

        count = int(
            np.sum(y_test[selected_indices])
        )

        actives_found.append(count)

    return actives_found




