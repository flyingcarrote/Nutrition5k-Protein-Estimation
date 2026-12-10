"""P4 · regression heads trained on frozen features (pure numpy, runs on any CPU in seconds).

Two heads, both trained with AdamW + L1 loss on the 5 nutrients (proposal §6.4), early stopping on
validation protein MAE:

  MLPHead     x -> Linear(h) -> ReLU -> Dropout -> Linear(5)                  (M6 and the M6n control)
              outputs are z-scored nutrients (train mean/std), like P3's heads.

  DecompHead  M5, mass x density decomposition (proposal §6.3):
              shared trunk  x -> Linear(h) -> ReLU -> Dropout
              mass head     m      = mass_scale * softplus(a)                    (grams, > 0)
              density head  rho_k  = cap_k * sigmoid(b_k)   for calories, fat, carb, protein (per gram)
              output        mass = m,  y_k = m * rho_k
              loss          mean_k |y_k - t_k| / std_k  (5 nutrients, same as MLPHead)
                          + lam * mean_k |rho_k - rho*_k| / std(rho*_k)    (density auxiliary loss)
              The mass term in the first sum is the "mass auxiliary" loss of the proposal.

Gradients are written by hand; `gradcheck()` compares them with finite differences
(run `python -m src.models.heads` to check).

Why numpy and not PyTorch: the heads are tiny (one hidden layer on 2.4k dishes), so training takes a
few seconds on CPU, the code runs anywhere (Colab CPU, laptops without CUDA), and only feature
extraction (scripts/extract_p3_features.py) needs PyTorch + GPU.
"""
from __future__ import annotations

import numpy as np

NUTR = ("calories", "mass", "fat", "carb", "protein")
MASS, PROT = 1, 4
DENS_IDX = [0, 2, 3, 4]           # nutrients expressed as mass * density


def _softplus(x):
    return np.logaddexp(0, x)


def _sigmoid(x):
    return 0.5 * (1 + np.tanh(0.5 * x))


class _Adam:
    def __init__(self, params, lr, wd, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.wd, self.b1, self.b2, self.eps = params, lr, wd, b1, b2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, g, lr_scale=1.0):
        self.t += 1
        lr = self.lr * lr_scale
        for k in self.p:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g[k] ** 2
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            if k.startswith("W"):                       # decoupled weight decay on weights only
                self.p[k] -= lr * self.wd * self.p[k]
            self.p[k] -= lr * mh / (np.sqrt(vh) + self.eps)


class _Base:
    """Shared training loop. Subclasses implement _init, _forward(x, train) -> (pred_raw, cache), _backward."""

    def __init__(self, hidden=256, dropout=0.3, lr=1e-3, wd=1e-2, epochs=300, batch=64,
                 patience=30, seed=0, verbose=False):
        self.hidden, self.dropout, self.lr, self.wd = hidden, dropout, lr, wd
        self.epochs, self.batch, self.patience, self.seed, self.verbose = epochs, batch, patience, seed, verbose

    # ---- input standardisation (train statistics)
    def _fit_scaler(self, X):
        self.x_mu = X.mean(0)
        self.x_sd = X.std(0) + 1e-6

    def _sx(self, X):
        return ((X - self.x_mu) / self.x_sd).astype(np.float64)

    def fit(self, X, Y, Xv, Yv):
        """X: [N,d] features, Y: [N,5] raw targets (kcal / g). Early stopping on Xv/Yv protein MAE."""
        rng = np.random.default_rng(self.seed)
        self._fit_scaler(X)
        self.y_mu, self.y_sd = Y.mean(0), Y.std(0)
        Xs, Xvs = self._sx(X), self._sx(Xv)
        self._init(Xs.shape[1], Y, rng)
        opt = _Adam(self.params, self.lr, self.wd)
        n, best, bad, self.history = len(Xs), np.inf, 0, []
        steps_per_epoch = int(np.ceil(n / self.batch))
        total = self.epochs * steps_per_epoch
        step = 0
        for ep in range(self.epochs):
            order = rng.permutation(n)
            for i in range(0, n, self.batch):
                b = order[i:i + self.batch]
                pred, cache = self._forward(Xs[b], train=True, rng=rng)
                g = self._backward(pred, Y[b], cache)
                opt.step(g, lr_scale=0.5 * (1 + np.cos(np.pi * step / total)))   # cosine decay
                step += 1
            pv = self._forward(Xvs, train=False)[0]
            v = float(np.abs(pv[:, PROT] - Yv[:, PROT]).mean())
            self.history.append(v)
            if v < best - 1e-6:
                best, bad, self.best_epoch = v, 0, ep
                self.best = {k: p.copy() for k, p in self.params.items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.params.update(self.best)
        self.val_protein_mae = best
        if self.verbose:
            print(f"  best epoch {self.best_epoch}, val protein MAE {best:.2f} g")
        return self

    def predict(self, X):
        return np.clip(self._forward(self._sx(X), train=False)[0], 0, None)

    # ---- shared trunk
    def _trunk(self, x, train, rng):
        z = x @ self.params["W1"] + self.params["b1"]
        a = np.maximum(z, 0)
        mask = None
        if train and self.dropout > 0:
            mask = (rng.random(a.shape) >= self.dropout) / (1 - self.dropout)
            a = a * mask
        return z, a, mask

    def _trunk_back(self, x, z, mask, ga, g):
        if mask is not None:
            ga = ga * mask
        gz = ga * (z > 0)
        g["W1"] = x.T @ gz
        g["b1"] = gz.sum(0)

    def _init_trunk(self, d, rng):
        self.params = {"W1": rng.normal(0, np.sqrt(2 / d), (d, self.hidden)), "b1": np.zeros(self.hidden)}


class MLPHead(_Base):
    def _init(self, d, Y, rng):
        self._init_trunk(d, rng)
        self.params["W2"] = rng.normal(0, np.sqrt(1 / self.hidden), (self.hidden, 5)) * 0.1
        self.params["b2"] = np.zeros(5)

    def _forward(self, x, train=False, rng=None):
        z, a, mask = self._trunk(x, train, rng)
        o = a @ self.params["W2"] + self.params["b2"]           # z-scored output
        return o * self.y_sd + self.y_mu, (x, z, a, mask, o)

    def _backward(self, pred, Y, cache):
        x, z, a, mask, o = cache
        n = len(x)
        go = np.sign(pred - Y) / (n * 5)                         # d/d(pred_raw) of mean_k |e|/sd_k ...
        go = go * 1.0                                            # ... times sd_k (chain) / sd_k (loss) = 1
        g = {"W2": a.T @ go, "b2": go.sum(0)}
        self._trunk_back(x, z, mask, go @ self.params["W2"].T, g)
        return g

    def loss(self, x, Y):
        p = self._forward(x)[0]
        return float((np.abs(p - Y) / self.y_sd).mean())


class DecompHead(_Base):
    def __init__(self, lam=0.5, **kw):
        super().__init__(**kw)
        self.lam = lam

    def _init(self, d, Y, rng):
        self._init_trunk(d, rng)
        m = Y[:, MASS].clip(min=1)
        rho = Y[:, DENS_IDX] / m[:, None]
        self.caps = np.quantile(rho, 0.999, axis=0) * 1.25          # density upper bounds, per gram
        self.rho_sd = rho.std(0) + 1e-6
        self.mass_scale = float(np.median(m)) / np.log(2)            # softplus(0) * scale = median mass
        h = self.hidden
        self.params.update({"Wm": rng.normal(0, np.sqrt(1 / h), (h, 1)) * 0.1, "bm": np.zeros(1),
                            "Wr": rng.normal(0, np.sqrt(1 / h), (h, 4)) * 0.1,
                            "br": np.log(np.median(rho, 0) / (self.caps - np.median(rho, 0)))})  # start at median density

    def _parts(self, a):
        s = a @ self.params["Wm"] + self.params["bm"]
        r = a @ self.params["Wr"] + self.params["br"]
        m = self.mass_scale * _softplus(s)                            # [n,1]
        rho = self.caps * _sigmoid(r)                                 # [n,4]
        return s, r, m, rho

    def _forward(self, x, train=False, rng=None):
        z, a, mask = self._trunk(x, train, rng)
        s, r, m, rho = self._parts(a)
        pred = np.empty((len(x), 5))
        pred[:, MASS] = m[:, 0]
        pred[:, DENS_IDX] = m * rho
        return pred, (x, z, a, mask, s, r, m, rho)

    def _backward(self, pred, Y, cache):
        x, z, a, mask, s, r, m, rho = cache
        n = len(x)
        gy = np.sign(pred - Y) / (n * 5 * self.y_sd)                  # d loss / d pred_raw
        t_rho = Y[:, DENS_IDX] / Y[:, MASS:MASS + 1].clip(min=1)
        grho = self.lam * np.sign(rho - t_rho) / (n * 4 * self.rho_sd)
        gm = gy[:, MASS:MASS + 1] + (gy[:, DENS_IDX] * rho).sum(1, keepdims=True)
        grho = grho + gy[:, DENS_IDX] * m
        gs = gm * self.mass_scale * _sigmoid(s)
        sg = _sigmoid(r)
        gr = grho * self.caps * sg * (1 - sg)
        g = {"Wm": a.T @ gs, "bm": gs.sum(0), "Wr": a.T @ gr, "br": gr.sum(0)}
        self._trunk_back(x, z, mask, gs @ self.params["Wm"].T + gr @ self.params["Wr"].T, g)
        return g

    def loss(self, x, Y):
        pred, c = self._forward(x)
        rho = c[-1]
        t_rho = Y[:, DENS_IDX] / Y[:, MASS:MASS + 1].clip(min=1)
        return float((np.abs(pred - Y) / self.y_sd).mean() + self.lam * (np.abs(rho - t_rho) / self.rho_sd).mean())

    def decompose(self, X):
        """Predicted mass [g] and protein density [g/g] per dish (for the 'portion vs density error' plot)."""
        _, c = self._forward(self._sx(X))
        return c[6][:, 0], c[7][:, DENS_IDX.index(PROT)]


def gradcheck(seed=0):
    """Finite-difference check of both heads' hand-written gradients (dropout off)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(20, 7))
    mass = rng.uniform(50, 400, 20)
    dens = rng.uniform(0.02, 0.3, (20, 4))
    Y = np.empty((20, 5)); Y[:, MASS] = mass; Y[:, DENS_IDX] = mass[:, None] * dens
    for cls in (MLPHead, DecompHead):
        h = cls(hidden=6, dropout=0.0, seed=seed)
        h.y_mu, h.y_sd = Y.mean(0), Y.std(0)
        h._init(7, Y, rng)
        for k in h.params:                                            # move away from init so ReLUs are mixed
            h.params[k] = h.params[k] + rng.normal(0, 0.3, h.params[k].shape)
        pred, cache = h._forward(X)
        g = h._backward(pred, Y, cache)
        worst = 0.0
        for k, p in h.params.items():
            num = np.zeros_like(p)
            for idx in np.ndindex(p.shape):
                old = p[idx]
                p[idx] = old + 1e-6; lp = h.loss(X, Y)
                p[idx] = old - 1e-6; lm = h.loss(X, Y)
                p[idx] = old
                num[idx] = (lp - lm) / 2e-6
            worst = max(worst, float(np.abs(num - g[k]).max() / (np.abs(num).max() + 1e-12)))
        print(f"{cls.__name__}: max relative gradient error {worst:.2e}")
        assert worst < 1e-4, cls.__name__


if __name__ == "__main__":
    gradcheck()
