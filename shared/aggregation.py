"""
shared/aggregation.py
---------------------
Federated Averaging (FedAvg) — McMahan et al. 2017.

  w_global = Σ (n_k / n_total) * w_k

Each participating node contributes weights proportional
to the size of its local training dataset.
"""

import copy
import numpy as np
from shared.model_utils import get_weights, set_weights


def federated_average(models_and_sizes: list):
    """
    Parameters
    ----------
    models_and_sizes : list of (MLPClassifier, int)
        Tuples of (fitted model, number of training samples).

    Returns
    -------
    global_model : MLPClassifier with averaged weights.
    """
    total = sum(n for _, n in models_and_sizes)

    global_model = copy.deepcopy(models_and_sizes[0][0])
    ref_coefs, ref_intercepts = get_weights(global_model)
    agg_c = [np.zeros_like(c) for c in ref_coefs]
    agg_i = [np.zeros_like(i) for i in ref_intercepts]

    names = ["Main", "SM-1 ", "SM-2 "]
    print(f"\n  FedAvg — aggregating {len(models_and_sizes)} nodes")
    print(f"  Formula: w_global = Σ (n_k / {total}) × w_k\n")

    for idx, (model, n) in enumerate(models_and_sizes):
        w = n / total
        coefs, intercepts = get_weights(model)
        for l in range(len(agg_c)):
            agg_c[l] += w * coefs[l]
            agg_i[l] += w * intercepts[l]
        label = names[idx] if idx < len(names) else f"Node-{idx}"
        print(f"  {label}  n={n}  weight={w:.3f}  ({w*100:.1f}%)")

    set_weights(global_model, agg_c, agg_i)
    print("\n  [OK]  Aggregation complete -> main_model_v2")
    return global_model
