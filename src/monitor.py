"""Step 7: has the new data changed compared with the training data?"""
import numpy as np
import pandas as pd

from src import config


def psi(old, new):
    """Population Stability Index. 0 = same, above 0.2 = big change."""
    if pd.api.types.is_numeric_dtype(old):
        edges = np.unique(np.nanquantile(old, np.linspace(0, 1, 11)))
        if len(edges) < 3:                      # e.g. a 0/1 column
            old, new = old.astype(str), new.astype(str)
        else:
            edges[0], edges[-1] = -np.inf, np.inf
            old, new = pd.cut(old, edges), pd.cut(new, edges)
    p = old.astype(str).value_counts(normalize=True)
    q = new.astype(str).value_counts(normalize=True)
    p, q = p.align(q, fill_value=0)
    p, q = p.clip(lower=1e-4), q.clip(lower=1e-4)
    return float(((q - p) * np.log(q / p)).sum())


def drift_report(reference, current):
    scores = {c: psi(reference[c], current[c]) for c in config.FEATURES}
    return {c: s for c, s in scores.items() if s > config.DRIFT_LIMIT}
