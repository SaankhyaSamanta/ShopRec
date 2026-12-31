"""Feature pipeline for the UCI Online Retail dataset (real UK retailer transactions,
Dec 2010 to Dec 2011, CC BY 4.0). Downloaded once from a GitHub mirror."""
import os, urllib.request
import numpy as np, pandas as pd

URL = ("https://raw.githubusercontent.com/databricks/Spark-The-Definitive-Guide/"
       "master/data/retail-data/all/online-retail-dataset.csv")

WEIGHT = {"view": 1.0, "cart": 3.0, "purchase": 5.0}

def load(path="data", min_item_users=10, min_user_items=5):
    file = f"{path}/online_retail.csv"
    if not os.path.exists(file):
        os.makedirs(path, exist_ok=True)
        urllib.request.urlretrieve(URL, file)
    df = pd.read_csv(file, encoding="utf-8", encoding_errors="replace",
                     dtype={"InvoiceNo": str, "StockCode": str})
    df = df.dropna(subset=["CustomerID", "Description"])
    df = df[~df.InvoiceNo.str.startswith("C") & (df.Quantity > 0) & (df.UnitPrice > 0)
            & df.StockCode.str.match(r"\d{5}")]  # drop cancellations, postage, fees
    df["user_id"] = df.CustomerID.astype(int)
    df["ts"] = (pd.to_datetime(df.InvoiceDate, format="%m/%d/%Y %H:%M")
                - pd.Timestamp("2010-01-01")).dt.total_seconds()
    pairs = df.drop_duplicates(["user_id", "StockCode"])
    df = df[df.StockCode.isin(pairs.StockCode.value_counts().loc[lambda c: c >= min_item_users].index)]
    n = df.groupby("user_id").StockCode.nunique()
    df = df[df.user_id.isin(n[n >= min_user_items].index)]
    g = df.groupby("StockCode")
    items = pd.DataFrame({"name": g.Description.agg(lambda x: x.mode()[0].strip()),
                          "price": g.UnitPrice.median().round(2)}).reset_index()
    items = items.rename(columns={"StockCode": "item_id"}).assign(category="", brand="", description="")
    ev = df.assign(item=df.StockCode.map({v: i for i, v in enumerate(items.item_id)}), w=WEIGHT["purchase"])
    return items, ev[["user_id", "item", "ts", "w"]].sort_values("ts")

def split(ev, days=30):
    """Global time split: last 30 days test, the 30 before validation.
    Only first-time purchases count, so the task is predicting new products."""
    ev = ev.drop_duplicates(["user_id", "item"], keep="first")
    t1 = ev.ts.max() - days * 86400
    t0 = t1 - days * 86400
    return ev[ev.ts < t0], ev[(ev.ts >= t0) & (ev.ts < t1)], ev[ev.ts >= t1]

def histories(ev):
    h = {}
    for u, i, w in zip(ev.user_id, ev["item"], ev.w):
        d = h.setdefault(int(u), {})
        d[int(i)] = max(w, d.get(int(i), 0))
    return h

def matrix(h, n_items):
    X = np.zeros((len(h), n_items), dtype=np.float32)
    for row, d in enumerate(h.values()):
        X[row, list(d)] = list(d.values())
    return X
