"""Small, dependency-free MLP. Matrices use [destination][source]."""
import math
import random

SHAPE = (2, 10, 8, 2)
BATCH = 32
BATCHES = 16
EPOCHS = 100
LR = 0.012


def dataset(n, seed):
    rng = random.Random(seed)
    result = []
    for i in range(n):
        r = 0.1 + 0.88 * rng.random()
        y = i % 2
        a = 4.7 * r + math.pi * y + rng.gauss(0, .13)
        result.append(([r * math.cos(a), r * math.sin(a)], y))
    return result


def zeros_like(m):
    return [[0.] * len(row) for row in m]


def flat(m):
    return [v for row in m for v in row]


class Network:
    def __init__(self, sparse=False, seed=42):
        self.rng = random.Random(seed)
        self.train = dataset(BATCHES * BATCH, seed)
        self.valid = dataset(160, seed + 1)
        self.sparse = sparse
        self.step = 0
        self.w, self.mask = [], []
        for l, (a, b) in enumerate(zip(SHAPE, SHAPE[1:])):
            scale = math.sqrt(6 / (a + b))
            # The final column of each matrix holds biases.
            w = [[self.rng.uniform(-scale, scale) for _ in range(a)] + [0.] for _ in range(b)]
            mask = [[1] * (a + 1) for _ in range(b)]
            if sparse and l == 1:
                for j in range(b):
                    for i in self.rng.sample(range(a), 4):
                        mask[j][i] = 0
                        w[j][i] = 0.
            self.w.append(w)
            self.mask.append(mask)
        self.m, self.v = [[zeros_like(m) for m in self.w] for _ in range(2)]

    def forward(self, x):
        acts = [x]
        for l, mat in enumerate(self.w):
            a = acts[-1]
            z = [row[-1] + sum(u * v for u, v in zip(row, a)) for row in mat]
            if l < len(self.w) - 1:
                acts.append([math.tanh(s) for s in z])
            else:
                p = 1 / (1 + math.exp(max(-700, min(700, z[0] - z[1]))))
                acts.append([1 - p, p])
        return acts

    def backward(self, batch):
        g = [zeros_like(m) for m in self.w]
        loss = 0.
        for x, y in batch:
            a = self.forward(x)
            loss -= math.log(max(a[-1][y], 1e-30))
            d = a[-1].copy()
            d[y] -= 1
            for l in reversed(range(len(g))):
                prev = a[l]
                for j, dj in enumerate(d):
                    for i, val in enumerate(prev + [1.]):
                        g[l][j][i] += dj * val / len(batch)
                if l:
                    d = [(1 - val * val) * sum(d[j] * row[i] for j, row in enumerate(self.w[l]))
                         for i, val in enumerate(prev)]
        return loss / len(batch), g

    def update(self, g):
        """Adam with masked gradients. Grow three dormant edges every 32 steps."""
        t = self.step
        events = []
        for l, mat in enumerate(self.w):
            for j, row in enumerate(mat):
                for i in range(len(row)):
                    if not self.mask[l][j][i]:
                        continue
                    grad = g[l][j][i]
                    m = self.m[l][j][i] = .9 * self.m[l][j][i] + .1 * grad
                    v = self.v[l][j][i] = .999 * self.v[l][j][i] + .001 * grad * grad
                    row[i] -= LR * (m / (1 - .9 ** t)) / (math.sqrt(v / (1 - .999 ** t)) + 1e-8)
        if self.sparse and t % 32 == 0:
            w, mask = self.w[1], self.mask[1]
            for j in self.rng.sample(range(len(w)), 3):
                off = min((i for i in range(SHAPE[1]) if mask[j][i]), key=lambda i: abs(w[j][i]))
                on = max((i for i in range(SHAPE[1]) if not mask[j][i]), key=lambda i: abs(g[1][j][i]))
                for i, active in ((off, 0), (on, 1)):
                    mask[j][i] = active
                    w[j][i] = self.m[1][j][i] = self.v[1][j][i] = 0.
                    events.append([1, i, j, active])
        return events

    def frame(self, advance=True):
        index = self.step % BATCHES
        if advance and index == 0:
            self.rng.shuffle(self.train)
        batch = self.train[index * BATCH:(index + 1) * BATCH]
        old = [[row[:] for row in mat] for mat in self.w]
        loss, g = self.backward(batch)
        grad = [[[value * mask for value, mask in zip(row, flags)] for row, flags in zip(mat, masks)]
                for mat, masks in zip(g, self.mask)]
        events = []
        if advance:
            self.step += 1
            events = self.update(g)
        delta = [[[v - prev for v, prev in zip(r, s)] for r, s in zip(a, b)] for a, b in zip(self.w, old)]
        correct = sum((self.forward(x)[-1][1] > .5) == y for x, y in self.valid)
        def pack(mats):
            return [[round(x, 9) for x in flat(m)] for m in mats]
        return dict(t=self.step, loss=loss, acc=correct / len(self.valid),
                    norm=math.sqrt(sum(v*v for m in grad for v in flat(m))),
                    w=pack(self.w), g=pack(grad), d=pack(delta), mask=[flat(m) for m in self.mask],
                    events=events, probe=self.forward(self.valid[0][0]))

    def info(self):
        return dict(shape=SHAPE, batch=BATCH, batches=BATCHES, epochs=EPOCHS, lr=LR,
                    sparse=self.sparse, points=self.valid)
