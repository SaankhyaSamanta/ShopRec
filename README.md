# ShopRec: hybrid product recommender

    pip install -r requirements.txt
    python train.py                 # downloads data, trains, prints metrics, saves artifacts/
    uvicorn app.main:app            # open http://127.0.0.1:8000
    python benchmark.py             # latency, with the server running

Flow: UCI Online Retail -> weighted histories -> models -> hybrid -> FastAPI -> web UI.

Models: time-decayed trending, item-item CF, TF-IDF content, implicit ALS, two-tower.
Hybrid weights are chosen on validation NDCG@10; test metrics use a global time split (last 30 days).

Latency: item-item matrix and item vectors are precomputed; recommendations are LRU-cached
and invalidated per user on new events.

Limits: purchases only (no views or carts), one retailer with many wholesale buyers; dense matrices
suit thousands of items, so use sparse matrices and FAISS beyond that; live events are held
in memory, in one worker, and are lost on restart; no authentication.
