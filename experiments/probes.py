"""Apply the development-fitted classifiers to pooled allele embeddings."""

import numpy as np


def probe_probabilities(frame, models):
    result = np.empty(len(frame))
    for subset, indices in frame.groupby("subset", sort=False, observed=True).indices.items():
        model = models[subset]
        pipeline = model["pipeline"]
        if model["feature"] != "concat_ref_delta" or not np.array_equal(pipeline.classes_, [0, 1]):
            raise ValueError(f"Unexpected classifier for {subset}")
        ref = np.stack(frame.iloc[indices].emb_ref).astype(np.float32, copy=False)
        alt = np.stack(frame.iloc[indices].emb_alt).astype(np.float32, copy=False)
        if (
            ref.ndim != 2
            or ref.shape != alt.shape
            or not (np.isfinite(ref).all() and np.isfinite(alt).all())
        ):
            raise ValueError("Invalid allele embeddings")
        features = np.concatenate([ref, alt - ref], axis=1)
        result[indices] = pipeline.predict_proba(features)[:, 1]
    if not np.isfinite(result).all() or not ((result >= 0) & (result <= 1)).all():
        raise ValueError("Invalid classifier probabilities")
    return result
