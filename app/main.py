import json, pickle, threading, time
from functools import lru_cache
from typing import Literal
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel
from recsys.data import WEIGHT
from recsys.models import top_k, unit

with open("artifacts/model.pkl", "rb") as f:  # load only files you trained yourself
    A = pickle.load(f)
items, M, history, hybrid = A["items"], A["models"], A["history"], A["hybrid"]
records = items.to_dict("records")
version, lock = {}, threading.Lock()
app = FastAPI(title="ShopRec")

@app.middleware("http")
async def timing(request: Request, call_next):
    t = time.perf_counter()
    res = await call_next(request)
    res.headers["X-Response-Time-ms"] = f"{(time.perf_counter() - t) * 1000:.1f}"
    return res

def pack(ids):
    return [{"id": i, **{k: records[i][k] for k in ("name", "category", "brand", "price")}} for i in ids]

def check(item):
    if not 0 <= item < len(records): raise HTTPException(404, "Unknown product")

@lru_cache(maxsize=4096)
def personal(user, ver, k):
    h = dict(history.get(user, {}))
    return tuple(top_k((hybrid if h else M["trending"]).scores(h), h, k))

@app.get("/")
def home():
    return FileResponse("static/index.html")

@app.get("/api/users")
def users():
    return list(history)[:50]

@app.get("/api/recommend/{user}")
def recommend(user: int, k: int = Query(12, ge=1, le=50)):
    return pack(personal(user, version.get(user, 0), k))

@app.get("/api/trending")
def trending(k: int = Query(12, ge=1, le=50)):
    return pack(top_k(M["trending"].s, [], k))

@app.get("/api/similar/{item}")
def similar(item: int, k: int = Query(8, ge=1, le=50)):
    check(item)
    h = {item: 1.0}
    s = .5 * unit(M["content"].scores(h)) + .3 * unit(M["itemcf"].scores(h)) + .2 * unit(M["twotower"].V @ M["twotower"].V[item])
    return pack(top_k(s, h, k))

@app.get("/api/search")
def search(q: str = Query(min_length=1, max_length=100), user: int = -1, k: int = Query(12, ge=1, le=50)):
    rel = M["content"].query(q)
    match = [i for i in range(len(records)) if rel[i] > max(0.08, 0.35 * rel.max())]
    if not match: return []
    s = rel.copy()
    if user in history: s += 0.3 * unit(hybrid.scores(dict(history[user])))
    return pack(sorted(match, key=lambda i: -s[i])[:k])

class Event(BaseModel):
    user_id: int
    item_id: int  # catalogue index, the "id" returned by the API
    event: Literal["view", "cart", "purchase"]

@app.post("/api/events")
def add_event(e: Event):
    check(e.item_id)
    with lock:
        h = dict(history.get(e.user_id, {}))
        h[e.item_id] = max(WEIGHT[e.event], h.get(e.item_id, 0))
        history[e.user_id] = h
        version[e.user_id] = version.get(e.user_id, 0) + 1
    return {"ok": True}

@app.get("/api/metrics")
def metrics():
    with open("artifacts/metrics.json") as f:
        return json.load(f)
