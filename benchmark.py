import time, urllib.request, numpy as np
for path in ["/api/recommend/17850", "/api/trending", "/api/similar/5", "/api/search?q=mug&user=17850"]:
    t = []
    for _ in range(200):
        s = time.perf_counter()
        urllib.request.urlopen("http://127.0.0.1:8000" + path).read()
        t.append((time.perf_counter() - s) * 1000)
    print(f"{path:32} p50={np.percentile(t,50):.1f}ms p95={np.percentile(t,95):.1f}ms")
