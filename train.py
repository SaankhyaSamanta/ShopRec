import itertools, json, os, pickle
import pandas as pd
from recsys import data
from recsys.models import *
from recsys.metrics import evaluate

def fit(ev, items):
    h = data.histories(ev)
    X, content = data.matrix(h, len(items)), Content(items)
    models = {"trending": Trending(ev, len(items)), "itemcf": ItemCF(X), "content": content,
              "als": ALS(X), "twotower": TwoTower(X, content)}
    return models, h

items, ev = data.load()
tr, val, test = data.split(ev)

# tune hybrid weights on validation
models, h = fit(tr, items)
val_truth = data.histories(val[val.user_id.isin(h)])
names = ["itemcf", "content", "als", "twotower", "trending"]
grid = [dict(zip(names, w)) for w in itertools.product([0, .5, 1], [0, .5], [0, .5, 1], [0, .5, 1], [0, .2]) if any(w)]
best = max(grid, key=lambda w: evaluate(Hybrid(models, w), h, val_truth, max_users=150)["ndcg@10"])

# report on test using all earlier events
models, h = fit(pd.concat([tr, val]), items)
models["hybrid"] = Hybrid(models, best)
truth = data.histories(test[test.user_id.isin(h)])
print(f"{len(items)} items, {len(h)} users, {len(truth)} test users")
report = {n: {**evaluate(m, h, truth, 10, 10**6), **evaluate(m, h, truth, 20, 10**6)} for n, m in models.items()}
print(pd.DataFrame(report).T.round(4).to_string())

# refit on everything for serving
models, h = fit(ev, items)
os.makedirs("artifacts", exist_ok=True)
with open("artifacts/model.pkl", "wb") as f:
    pickle.dump(dict(items=items, models=models, history=h, hybrid=Hybrid(models, best)), f)
with open("artifacts/metrics.json", "w") as f:
    json.dump(dict(weights=best, report=report), f, indent=2)
