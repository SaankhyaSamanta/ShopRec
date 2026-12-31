import numpy as np
from .models import top_k

def evaluate(model, history, truth, k=10, max_users=500):
    """truth: {user: {item: w}}. Returns mean Recall, NDCG and MAP at k."""
    out = []
    for u in list(truth)[:max_users]:
        h, rel = history.get(u, {}), set(truth[u])
        hits = [int(i in rel) for i in top_k(model.scores(h), h, k)]
        ideal = min(len(rel), k)
        dcg = sum(x / np.log2(r + 2) for r, x in enumerate(hits))
        idcg = sum(1 / np.log2(r + 2) for r in range(ideal))
        ap = sum(x * sum(hits[:r + 1]) / (r + 1) for r, x in enumerate(hits)) / ideal
        out.append((sum(hits) / len(rel), dcg / idcg, ap))
    r, n, m = np.mean(out, axis=0)
    return {f"recall@{k}": float(r), f"ndcg@{k}": float(n), f"map@{k}": float(m)}
