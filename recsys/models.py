"""Every model scores all items from a history {item_index: weight},
so new events affect recommendations without retraining."""
import numpy as np, torch
from torch import nn
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

def unit(x):
    x = x - x.min()
    return x / (x.max() + 1e-9)

class Trending:
    def __init__(self, ev, n, half_life_days=14):
        decay = 0.5 ** ((ev.ts.max() - ev.ts) / (half_life_days * 86400))
        self.s = np.bincount(ev["item"], weights=ev.w * decay, minlength=n)
    def scores(self, h):
        return self.s

class ItemCF:
    def __init__(self, X, shrink=10):
        B = (X > 0).astype(np.float32)
        co = B.T @ B
        norm = np.sqrt(np.diag(co))
        self.S = co / (np.outer(norm, norm) + shrink)
        np.fill_diagonal(self.S, 0)
    def scores(self, h):
        if not h: return np.zeros(len(self.S))
        return self.S[:, list(h)] @ np.array(list(h.values()))

class Content:
    def __init__(self, items):
        text = items["name"] + " " + items.category + " " + items.brand + " " + items.description
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.M = self.vec.fit_transform(text)
    def scores(self, h):
        if not h: return np.zeros(self.M.shape[0])
        profile = self.M[list(h)].T @ np.array(list(h.values()))
        return (self.M @ profile) / (np.linalg.norm(profile) + 1e-9)
    def query(self, q):
        return (self.M @ self.vec.transform([q]).T).toarray().ravel()

class ALS:
    """Implicit-feedback matrix factorisation; users are folded in at serving time."""
    def __init__(self, X, d=32, reg=0.1, alpha=10, iters=8):
        self.reg, self.alpha = reg, alpha
        rng = np.random.default_rng(0)
        U, V = rng.normal(0, .1, (len(X), d)), rng.normal(0, .1, (X.shape[1], d))
        for _ in range(iters):
            G = V.T @ V
            for u, row in enumerate(X): U[u] = self.solve(V, row, G)
            G = U.T @ U
            for i, col in enumerate(X.T): V[i] = self.solve(U, col, G)
        self.V, self.VtV = V, V.T @ V
    def solve(self, F, r, FtF):
        idx = np.nonzero(r)[0]
        G, c = F[idx], self.alpha * r[idx]
        A = FtF + (G.T * c) @ G + self.reg * np.eye(F.shape[1])
        return np.linalg.solve(A, G.T @ (1 + c))
    def scores(self, h):
        r = np.zeros(len(self.V))
        r[list(h)] = list(h.values())
        return self.V @ self.solve(self.V, r, self.VtV)

def mlp(i, d):
    return nn.Sequential(nn.Linear(i, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))

class TwoTower:
    """Item tower: id + text features. User tower: MLP over mean history item vector.
    In-batch sampled softmax with log-popularity correction."""
    def __init__(self, X, content, d=48, epochs=25, batch=256, temp=0.1):
        torch.manual_seed(0)
        k = min(32, content.M.shape[1] - 1)
        F = torch.tensor(TruncatedSVD(k, random_state=0).fit_transform(content.M), dtype=torch.float32)
        ids, item_net, user_net = nn.Embedding(len(F), d), mlp(k, d), mlp(d, d)
        params = [*ids.parameters(), *item_net.parameters(), *user_net.parameters()]
        opt = torch.optim.Adam(params, lr=3e-3, weight_decay=1e-6)
        H = torch.tensor(X)
        freq = (H > 0).float().sum(0) + 1
        logq = torch.log(freq / freq.sum())
        item_vecs = lambda: nn.functional.normalize(ids.weight + item_net(F), dim=1)
        for _ in range(epochs):
            for users in torch.randperm(len(H)).split(batch):
                h = H[users].clone()
                target = torch.multinomial((h > 0).float(), 1).squeeze(1)
                h[torch.arange(len(users)), target] = 0  # no target leakage
                h = h / (h.sum(1, keepdim=True) + 1e-9)
                V = item_vecs()
                u = nn.functional.normalize(user_net(h @ V), dim=1)
                logits = u @ V[target].T / temp - logq[target]
                same = (target[:, None] == target[None, :]) & ~torch.eye(len(users), dtype=torch.bool)
                loss = nn.functional.cross_entropy(logits.masked_fill(same, -1e9), torch.arange(len(users)))
                opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            self.V = item_vecs().numpy()
        self.user_net = user_net.eval()
    def scores(self, h):
        if not h: return np.zeros(len(self.V))
        w = np.array(list(h.values()), dtype=np.float32)
        x = torch.from_numpy((w / w.sum()) @ self.V[list(h)])
        with torch.no_grad():
            u = nn.functional.normalize(self.user_net(x), dim=0).numpy()
        return self.V @ u

class Hybrid:
    def __init__(self, models, weights):
        self.models, self.weights = models, weights
    def scores(self, h):
        return sum(w * unit(self.models[k].scores(h)) for k, w in self.weights.items() if w)

def top_k(scores, exclude, k):
    s = np.array(scores, dtype=float)
    s[list(exclude)] = -np.inf
    k = min(k, len(s) - len(exclude))
    idx = np.argpartition(-s, k - 1)[:k]
    return idx[np.argsort(-s[idx])].tolist()
