"""Numerical kernel from GRAIN gr_tool_v1 (Claude, source 19927e1e...37d03).

Private implementation. Use the checked shape interface, not the raw verdict.
"""

import time
from math import erf, sqrt
import numpy as np

VERSION = "gr_tool_v1"
MOST, LEVEL, LEVEL2, DRAWS = (
    8,
    0.005 / 8,
    0.005,
    1600,
)  # directions judged at most; lower end of kept for each of them; the same for a call that is checked between two surroundings; drawings of persons
LEAST_PERSONS, LEAST_PIECES, SMALL, HINT = (
    20,
    8,
    20,
    2.33,
)  # fewer persons with that many pieces: nothing is said;  kept needs 20 persons in the smaller part;  errors over the yardstick from which a direction that is NOT called is shown as a hint

# ---------------------------------------------------------------------------------------------------------------------------------- tables
# lowered yardstick / plain yardstick for normal placing noise of known size: rows = smaller share, columns = reliability of the placing .15 to 1 by .05 (th_yardsticks.two_noisy; three programs agree)
SHARE = np.array([0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5])
RELI = np.round(np.arange(0.15, 1.0001, 0.05), 2)
LOWER = np.array(
    [
        float(v)
        for v in """
.4908 .6244 .7349 .8200 .8810 .9226 .9498 .9672 .9779 .9842 .9879 .9904 .9926 .9944 .9960 .9975 .9988 1
.2945 .3915 .4859 .5759 .6596 .7348 .8000 .8540 .8969 .9295 .9532 .9694 .9798 .9859 .9902 .9938 .9970 1
.2053 .2774 .3509 .4251 .4994 .5726 .6437 .7111 .7733 .8287 .8761 .9149 .9448 .9661 .9795 .9876 .9941 1
.1705 .2318 .2952 .3605 .4273 .4950 .5631 .6304 .6959 .7580 .8152 .8658 .9085 .9422 .9664 .9813 .9912 1
.1522 .2075 .2652 .3252 .3871 .4508 .5158 .5814 .6468 .7107 .7716 .8280 .8781 .9201 .9526 .9745 .9883 1
.1413 .1931 .2473 .3038 .3626 .4234 .4860 .5498 .6143 .6783 .7407 .7999 .8540 .9014 .9399 .9676 .9853 1
.1348 .1843 .2363 .2906 .3472 .4060 .4668 .5292 .5925 .6561 .7188 .7791 .8355 .8860 .9286 .9609 .9824 1
.1311 .1793 .2298 .2827 .3380 .3954 .4548 .5159 .5782 .6410 .7034 .7640 .8213 .8735 .9188 .9546 .9795 1
.1295 .1770 .2268 .2789 .3332 .3896 .4480 .5081 .5694 .6313 .6929 .7531 .8105 .8635 .9103 .9486 .9766 1
.1296 .1769 .2264 .2781 .3319 .3876 .4452 .5044 .5647 .6256 .6861 .7454 .8023 .8553 .9029 .9429 .9737 1
.1311 .1787 .2283 .2798 .3333 .3886 .4456 .5039 .5631 .6227 .6820 .7400 .7958 .8483 .8961 .9374 .9708 1""".split()
    ]
).reshape(11, 18)
# lines of the dip (root of the number of persons x dip) and of the valley scan (the larger of its two sides: holds for EVERY single heap and every number of persons, proof th_): one in a thousand flat samples lies above
SIZES = (
    60,
    100,
    200,
    400,
    600,
    1000,
    2000,
    5000,
    20000,
    100000,
)  # the last two extended by hand, not drawn
DIP_LINE = (0.684, 0.684, 0.684, 0.713, 0.718, 0.744, 0.744, 0.746, 0.75, 0.75)
VALLEY_LINE = (26.4, 29.0, 29.1, 32.4, 32.4, 34.1, 35.4, 36.5, 38.7, 41.3)
DIP_LOOK = (
    0.612,
    0.612,
    0.621,
    0.649,
    0.662,
    0.665,
    0.665,
    0.674,
    0.674,
    0.674,
)  # one in two hundred: only for the look at a NEW crowd
# persons that ANY test needs to SHOW two equal groups against every single heap (power .8 at 5 percent, the line known); columns: distance 3 4 5 6 10 spreads of one group, two points; rows: reliability (coordinator, H100 and H102)
APART = np.array([3.0, 4.0, 5.0, 6.0, 10.0])
SHOW_R = np.array([0.33, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.925, 0.95, 0.975])
SHOW = np.array(
    [
        [2e9, 860000, 98000, 46000, 19000, 12600],
        [18e6, 64000, 10500, 5100, 2100, 1380],
        [1.6e6, 15600, 3200, 1600, 670, 430],
        [160000, 3900, 1000, 530, 220, 140],
        [54000, 1960, 560, 300, 125, 80],
        [19000, 990, 310, 170, 71, 45],
        [7200, 500, 170, 94, 40, 25],
        [2900, 260, 92, 52, 22, 13],
        [1840, 183, 67, 38, 16, 9],
        [1200, 130, 49, 28, 11, 6],
        [800, 95, 36, 20, 7.4, 4.1],
    ]
)


def plain(L):
    """the most that ONE heap keeps when persons are put in two parts, L = share of the larger part, in any way whatever"""
    return 1 - 1 / (9 * np.asarray(L, float))


def lowered(L, R):
    """the same when persons are placed by position + normal noise that is equal for all; R = reliability of the placing"""
    L, R = np.asarray(L, float), np.clip(np.asarray(R, float), 0.02, 1)
    p = np.clip(1 - L, SHARE[0], 0.5)
    i = np.clip(np.searchsorted(SHARE, p) - 1, 0, len(SHARE) - 2)
    a = (p - SHARE[i]) / (SHARE[i + 1] - SHARE[i])
    r = np.maximum(R, RELI[0])
    j = np.clip(np.searchsorted(RELI, r) - 1, 0, len(RELI) - 2)
    b = np.minimum((r - RELI[j]) / (RELI[j + 1] - RELI[j]), 1)
    t = (1 - a) * ((1 - b) * LOWER[i, j] + b * LOWER[i, j + 1]) + a * (
        (1 - b) * LOWER[i + 1, j] + b * LOWER[i + 1, j + 1]
    )
    return plain(L) * t * np.minimum(R / RELI[0], 1)


def limit(table, N):
    return float(np.interp(np.log(N), np.log(SIZES), table))


def sight(N, R):
    """the smallest distance (in spreads of one group) at which ANY test could show two equal groups with N persons and positions of reliability R; inf = only two points, None = not even these"""
    o = lambda r: np.log(np.asarray(r, float) / (1 - np.asarray(r, float)))
    need = np.array(
        [np.interp(o(min(max(R, 0.05), 0.99)), o(SHOW_R), np.log(c)) for c in SHOW.T]
    )
    if R < 0.33:
        need = (
            need + 6 * (np.log(0.33) - np.log(max(R, 0.05)))
        )  # below the table: every order of the difference shrinks at least so fast (H103)
    if np.log(N) < need[-1]:
        return None
    if np.log(N) < need[-2]:
        return float("inf")
    return (
        float(np.interp(-np.log(N), -need[:-1], APART)) if np.log(N) < need[0] else 3.0
    )


# ---------------------------------------------------------------------------------------------------------------------------------- the two looks at a histogram
def _hull(x, y):
    t = [0]
    for i in range(1, len(x)):
        while len(t) > 1 and (y[t[-1]] - y[t[-2]]) * (x[i] - x[t[-1]]) >= (
            y[i] - y[t[-1]]
        ) * (x[t[-1]] - x[t[-2]]):
            t.pop()
        t.append(i)
    return np.array(t)


def dip(x):
    """Hartigan's dip: how far the sample's distribution function lies from the nearest one with a single top (checked against its definition by linear programmes, at_dip.py)"""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    lo, hi = 0, n - 1
    D = 1.0 / n
    if n < 4 or x[0] == x[-1]:
        return D / 2
    while hi > lo:
        i = np.arange(lo, hi + 1)
        X = x[i]
        g = _hull(X, i / n) + lo
        l = lo + len(X) - 1 - _hull(-X[::-1], -(i[::-1] + 1) / n)[::-1]
        Gl = np.interp(x[l], x[g], g / n)
        Lg = np.interp(x[g], x[l], (l + 1) / n)
        dl, dg = (l + 1) / n - Gl, Lg - g / n
        if dg.max() >= dl.max():
            d = dg.max()
            a = g[int(dg.argmax())]
            b = l[l >= a][0]
        else:
            d = dl.max()
            b = l[int(dl.argmax())]
            a = g[g <= b][-1]
        if d <= D:
            break
        left, right = np.arange(lo, a + 1), np.arange(b, hi + 1)
        D = max(
            D,
            ((left + 1) / n - np.interp(x[left], x[g], g / n)).max(),
            (np.interp(x[right], x[l], (l + 1) / n) - right / n).max(),
        )
        if a == lo and b == hi:
            break
        lo, hi = a, b
    return D / 2


STEP = np.array([1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36, 48, 64, 85, 113, 150, 200, 266])


def valley(x):
    """over all stretches between two persons: the smaller of the two log likelihood ratios "left neighbour denser" and "right neighbour denser"; one heap has no stretch thinner than both"""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    s = STEP[STEP < n // 2]
    i = np.repeat(np.arange(n), len(s))
    j = i + np.tile(s, n)
    k = j < n
    i, j = i[k], j[k]
    L = x[j] - x[i]
    k = L > 1e-12
    i, j, L = i[k], j[k], L[k]
    b = (j - i - 1).astype(float)
    best = []
    if not len(i):
        return 0.0
    for side in (0, 1):
        m = np.zeros(len(i))
        for r in (0.25, 0.5, 1.0, 2.0):
            a = (
                i - np.searchsorted(x, x[i] - r * L, "left") + 1
                if side == 0
                else np.searchsorted(x, x[j] + r * L, "right") - j
            ).astype(float)
            t = a + b
            q = r / (1 + r)
            with np.errstate(divide="ignore", invalid="ignore"):
                v = 2 * (
                    a * np.log(a / (t * q))
                    + np.where(b > 0, b * np.log(b / (t * (1 - q))), 0.0)
                )
            m = np.maximum(m, np.where(a / r > b, v, 0.0))
        best.append(m)
    return float(np.minimum(*best).max())


# ---------------------------------------------------------------------------------------------------------------------------------- keys
def means(x, g, n):
    c = np.bincount(g, minlength=n).astype(float)
    m = np.zeros((n, x.shape[1]))
    np.add.at(m, g, x)
    return m / np.maximum(c, 1)[:, None], c


def codes(*keys):
    """one number for every combination of the keys"""
    out = np.unique(keys[0], return_inverse=True)[1].astype(np.int64)
    for k in keys[1:]:
        k = np.unique(k, return_inverse=True)[1]
        out = np.unique(out * (k.max() + 1) + k, return_inverse=True)[1]
    return out


def first_seen(X, person):
    """False for a text that this person has given before, to the last bit"""
    h = np.unique(
        np.ascontiguousarray(X)
        .view(np.dtype((np.void, X.dtype.itemsize * X.shape[1])))
        .ravel(),
        return_inverse=True,
    )[1]
    keep = np.zeros(len(X), bool)
    keep[np.unique(person.astype(np.int64) * len(X) + h, return_index=True)[1]] = True
    return keep


def blocks(person, scene):
    """scenes linked by persons who answered both -> the block of every scene; persons of different blocks cannot be compared"""
    up = np.arange(scene.max() + 1)

    def top(s):
        while up[s] != s:
            up[s] = up[up[s]]
            s = up[s]
        return s

    o = np.lexsort((scene, person))
    p, s = person[o], scene[o]
    k = (p[:-1] == p[1:]) & (s[:-1] != s[1:])
    for a, b in np.unique(np.stack([s[:-1][k], s[1:][k]]), axis=1).T:
        up[top(a)] = top(b)
    return np.unique([top(s) for s in range(len(up))], return_inverse=True)[1]


def two_way(X, person, scene):
    """scene effects from texts of the SAME persons in different scenes: right whoever chose which scene; middle of every block 0"""
    N, S = person.max() + 1, scene.max() + 1
    C = np.zeros((N, S))
    np.add.at(C, (person, scene), 1.0)
    n = C.sum(1)
    xp, xs = np.zeros((N, X.shape[1])), np.zeros((S, X.shape[1]))
    np.add.at(xp, person, X)
    np.add.at(xs, scene, X)
    return np.linalg.pinv(
        np.diag(C.sum(0)) - C.T @ (C / n[:, None]), hermitian=True, rcond=1e-9
    ) @ (xs - C.T @ (xp / n[:, None]))


def narrow(X, scene, most=256):
    """very wide states: their main directions (texts minus the mean of their scene), scatter added up in pieces of 8,192 texts"""
    if X.shape[1] <= most:
        return None
    n = scene.max() + 1
    at = np.zeros((n, X.shape[1]))
    [
        np.add.at(at, scene[a : a + 8192], X[a : a + 8192].astype(np.float64))
        for a in range(0, len(X), 8192)
    ]
    at /= np.maximum(np.bincount(scene, minlength=n), 1)[:, None]
    C = np.zeros((X.shape[1],) * 2)
    for a in range(0, len(X), 8192):
        q = X[a : a + 8192] - at[scene[a : a + 8192]]
        C += q.T @ q
    return np.linalg.eigh(C)[1][:, -most:]


# ---------------------------------------------------------------------------------------------------------------------------------- directions in which persons differ
def noise_edge(q, n, free, rng, draws=30):
    """nobody differs: the largest variance that means of n pieces show in q directions, when the scatter inside persons is itself estimated from `free` pieces (scatter drawn by Bartlett's triangle)"""
    top = 0.0
    for _ in range(draws):
        e = rng.standard_normal((len(n), q)) / np.sqrt(n)[:, None]
        A = np.tril(rng.standard_normal((q, q)), -1)
        A[np.arange(q), np.arange(q)] = np.sqrt(
            rng.chisquare(np.maximum(free - np.arange(q), 1))
        )
        B = np.linalg.solve(A, np.cov(e.T))
        top = max(
            top,
            np.linalg.eigvalsh((lambda M: (M + M.T) / 2)(np.linalg.solve(A, B.T)))[-1]
            * free,
        )
    return top


def lines_of(y, person, rng, draw=True):
    """main directions of single pieces -> the directions in which persons differ: map, middle, power (variance of the true positions in units of one piece's noise; every line has true variance 1), pieces a person"""
    N = person.max() + 1
    m, n = means(y, person, N)
    e = y - m[person]
    w, u = np.linalg.eigh(e.T @ e / (len(y) - N))
    H = u / np.sqrt(w)
    m = m @ H
    mid = m.mean(0)
    m = m - mid
    nh = 1 / np.mean(1 / n)
    q = m.shape[1]
    w, u = np.linalg.eigh(m.T @ m / (N - 1) - np.eye(q) / nh)
    edge = noise_edge(q, n, len(y) - N, rng) - 1 / nh
    k = np.flatnonzero(w > max(1 / nh, edge))[::-1]
    T = u[:, k] / np.sqrt(w[k])
    return H @ T, mid @ T, w[k], nh


def space(X, person, at, scene, unit, dims, rng):
    X = X - at[scene]
    G = X.mean(0)
    u = np.linalg.eigh((X - G).T @ (X - G))[1]
    P = u[:, -min(dims, X.shape[1]) :]
    y = X @ P
    if unit is not None:
        y, _ = means(y, unit, unit.max() + 1)
        person = person[np.unique(unit, return_index=True)[1]]
    T, mid, power, nh = lines_of(y, person, rng)
    return (
        y @ T - mid,
        person,
        dict(scene_mean=at, map=P @ T, mid=mid, power=power, texts=nh),
        y,
    )


# ---------------------------------------------------------------------------------------------------------------------------------- the search for two parts
def cut(s, least=0.05):
    """the cut that parts s best in two: (variance between the parts, place)"""
    q = np.sort(s)
    n = len(q)
    i = np.arange(1, n)
    c = np.cumsum(q)[:-1]
    v = i * (n - i) / n**2 * (c / i - (q.sum() - c) / (n - i)) ** 2
    a, b = max(int(np.ceil(least * n)), 1), int(np.floor((1 - least) * n))
    k = a + int(v[a - 1 : b].argmax())
    return v[k - 1], (q[k - 1] + q[k]) / 2


def search(T, rng, starts):
    """two groups along w -> the direction that parts these two groups best -> two groups along it -> ..; from the lines and from drawn directions"""
    d = T.shape[1]
    S = np.linalg.inv(T.T @ T / len(T) + 1e-9 * np.eye(d))
    got = []
    for w in np.r_[np.eye(d), rng.standard_normal((starts, d))]:
        w = w / np.linalg.norm(w)
        for _ in range(60):
            g = T @ w > cut(T @ w)[1]
            n = S @ (T[g].mean(0) - T[~g].mean(0))
            n /= np.linalg.norm(n)
            same = abs(n @ w) > 1 - 1e-10
            w = n
            if same:
                break
        v, c = cut(T @ w)
        if all(abs(w @ q[0]) < 0.95 for q in got):
            got.append((w, c, v / (T @ w).var()))
    return sorted(got, key=lambda q: -q[2])


def climbs(T, W, steps=80):
    """climb of S = skewness^2 - excess kurtosis of the TRUE positions (their variance is 1 here; normal noise adds nothing to third and fourth cumulants); W [lines, starts]"""
    n = len(T)
    S2 = T.T @ T / n
    W = W / np.linalg.norm(W, axis=0)

    def J(W):
        t = T @ W
        q = t * t
        m3 = (q * t).mean(0)
        return m3 * m3 - (q * q).mean(0) + 3 * q.mean(0) ** 2

    j, rate = J(W), np.full(W.shape[1], 0.5)
    for _ in range(steps):
        t = T @ W
        q = t * t
        g = (
            6 * (q * t).mean(0) * (T.T @ q) / n
            - 4 * T.T @ (q * t) / n
            + 12 * q.mean(0) * (S2 @ W)
        )
        g = g - (g * W).sum(0) * W
        g = g / np.maximum(np.linalg.norm(g, axis=0), 1e-12)
        V = W + rate * g
        V = V / np.linalg.norm(V, axis=0)
        jv = J(V)
        up = jv > j
        W, j, rate = (
            np.where(up, V, W),
            np.where(up, jv, j),
            np.where(up, np.minimum(rate * 1.6, 1.0), rate / 3),
        )
        if rate.max() < 1e-4:
            break
    return W, j


def free_search(T, rng, starts):
    Q, j = climbs(
        T, np.r_[np.eye(T.shape[1]), rng.standard_normal((starts, T.shape[1]))].T
    )
    got = []
    for i in np.argsort(-j):
        if all(abs(Q[:, i] @ q) < 0.95 for q in got):
            got.append(Q[:, i])
    return got


def candidates(T, rng, starts):
    """half of the directions by the measure without noise, half by what is seen"""
    seen = search(T, rng, starts)[:MOST]
    free = [
        (w, cut(T @ w)[1], "free") for w in free_search(T, rng, starts)[: MOST // 2]
    ]
    return [
        (w, c, "seen") for w, c, _ in seen if all(abs(w @ g[0]) < 0.95 for g in free)
    ][: MOST - len(free)] + free


# ---------------------------------------------------------------------------------------------------------------------------------- judging persons who had no part in the learning
def held_out(y, person, full, found, rng, folds, splits, starts, take, least, side):
    """every fifth of the persons is judged in a space, along a direction and with a cut that were all made without it.
    y = main directions of single pieces; full = places of all persons in the common space (only to say which direction is meant); take = pieces that place a person (the same for everybody) or None = five sixths of his pieces
    -> for every direction: rounds {name: rows (persons, in part one, two judging means, 1 / placing pieces)}, pairs {name: (mean product of two different pieces, mean piece)}, noise of one piece, agreement, look = mean of the same number of pieces, same = the fifth's law puts the person on the same side"""
    N = person.max() + 1
    n = np.bincount(person, minlength=N).astype(float)
    fold = rng.permutation(N) % folds
    order = np.argsort(rng.random(len(y)) + 10.0 * person)
    rank = np.empty(len(y), int)
    rank[order] = (
        np.arange(len(y)) - np.r_[0, np.cumsum(n.astype(int))[:-1]][person[order]]
    )
    even = np.ones(len(y), bool) if least is None else rank < least
    ns = np.maximum(np.bincount(person[even], minlength=N), 1)
    masks = {}
    for s in range(splits):
        if take is None:
            judge = (rank * splits / n[person]).astype(int) % splits == s
            put = ~judge
        else:
            turn = (rank + (s * n[person] / splits).astype(int)) % n[person].astype(int)
            put = turn < take
            judge = ~put
        masks[s] = (put, judge & (rank % 2 == 0), judge & (rank % 2 == 1), None)
    if side is not None:  # placed in the one surrounding, judged in the other
        r2 = np.empty(len(y), int)
        o = np.lexsort((rank, side, person))
        q = person[o] * 3 + side[o]
        first = np.r_[0, np.flatnonzero(np.diff(q)) + 1]
        r2[o] = np.arange(len(y)) - np.repeat(first, np.diff(np.r_[first, len(y)]))
        for s in (0, 1):
            masks[f"judged in {s}"] = (
                side == 1 - s,
                (side == s) & (r2 % 2 == 0),
                (side == s) & (r2 % 2 == 1),
                side == s,
            )
    out = [
        dict(
            rounds={k: [] for k in masks},
            pairs={
                k: (np.zeros(N), np.zeros(N))
                for k in ["all"] + [k for k in masks if isinstance(k, str)]
            },
            noise=np.zeros(N),
            again=1.0,
            look=np.zeros(N),
            same=np.zeros(N, bool),
            place=np.zeros((N, 2)),
            cuts=np.zeros((N, 6, 5)),
        )
        for _ in found
    ]
    for f in range(folds):
        off = fold == f
        there = ~off[person]
        q = np.cumsum(~off) - 1
        T, mid, power, _ = lines_of(y[there], q[person[there]], rng)
        if not len(power):
            [d.update(again=0.0) for d in out]
            continue
        z = y @ T - mid
        M = means(z, person, N)[0]
        c0 = M[~off].mean(0)
        Z = M[~off] - c0
        here = np.flatnonzero(~there)
        ph = person[here]
        i = np.flatnonzero(off)
        lists = {"line": list(np.eye(len(power)))}
        if any(h == "seen" for *_, h in found):
            lists["seen"] = [w for w, _, _ in search(Z, rng, starts)]
        if any(h == "free" for *_, h in found):
            lists["free"] = free_search(Z, rng, starts)
        for d, (w0, c_, how) in zip(out, found):
            t0 = full[~off] @ w0
            A = np.array(lists[how])
            S = Z @ A.T
            w = A[
                int(
                    np.argmax(
                        np.abs((S - S.mean(0)).T @ (t0 - t0.mean()))
                        / np.maximum(S.std(0), 1e-12)
                    )
                )
            ]
            k = cut(Z @ w)[1]
            tie = np.corrcoef(M @ w, full @ w0)[0, 1]
            sg = 1.0 if tie > 0 else -1.0
            t = (z[here] - c0) @ w * sg
            d["again"] = min(d["again"], abs(tie))
            d["look"][i] = (np.bincount(ph, t * even[here], N) / ns)[i]
            d["noise"][i] = w @ (w / power)
            g = (M[i] - c0) @ w > k
            d["same"][i] = (g if sg > 0 else ~g) == (full[i] @ w0 > c_)
            for name, (D, E) in d["pairs"].items():
                m = np.ones(len(here), bool) if name == "all" else masks[name][3][here]
                c = np.bincount(ph[m], minlength=N)
                s1, s2 = np.bincount(ph[m], t[m], N), np.bincount(ph[m], t[m] ** 2, N)
                D[i], E[i] = (
                    ((s1**2 - s2) / np.maximum(c * (c - 1), 1))[i],
                    (s1 / np.maximum(c, 1))[i],
                )
            if how == "line":
                h = [
                    np.bincount(ph, t * (rank[here] % 2 == b), N)[i]
                    / np.maximum(np.bincount(ph, rank[here] % 2 == b, N)[i], 1)
                    for b in (0, 1)
                ]
                d["place"][i] = np.stack(h, 1)
                for K in range(2, 6):
                    d["cuts"][i, K, : K - 1] = np.quantile(
                        Z @ w * sg, np.arange(1, K) / K
                    )
            for name, (put, j1, j2, _) in masks.items():
                v = [
                    (np.bincount(ph, t * m[here], N), np.bincount(ph, m[here], N))
                    for m in (put, j1, j2)
                ]
                need = 1 if isinstance(name, int) else 2
                j = i[(v[0][1][i] >= need) & (v[1][1][i] > 0) & (v[2][1][i] > 0)]
                A_, b1, b2 = (x[j] / c[j] for x, c in v)
                d["rounds"][name].append(
                    (j, A_ > k if sg > 0 else A_ >= -k, b1, b2, 1 / v[0][1][j], A_)
                )
    for d in out:  # rows in the order of the persons
        for k, v in d["rounds"].items():
            o = np.argsort(np.concatenate([r[0] for r in v])) if v else None
            d["rounds"][k] = (
                tuple(np.concatenate([r[c] for r in v])[o] for c in range(6))
                if v
                else None
            )
    return out


def kept_of(d, W, names, pairs="all"):
    """kept, share of the larger part, reliability of the placing, for every row of weights on the persons"""
    D, M = d["pairs"][pairs]
    N, S = len(D), len(names)
    Q = np.zeros((N, S, 9))
    bad = np.zeros(len(W), bool)
    if any(d["rounds"][s] is None for s in names):
        return np.zeros(len(W)), np.ones(len(W)), np.ones(len(W))
    for c, s in enumerate(names):
        i, g, b1, b2, one, _ = d["rounds"][s]
        g = g.astype(float)
        Q[i, c] = np.stack(
            [
                np.ones(len(i)),
                g,
                b1,
                b2,
                g * b1,
                g * b2,
                d["noise"][i] * one,
                D[i],
                M[i],
            ],
            1,
        )
    with np.errstate(all="ignore"):
        q = (W @ Q.reshape(N, -1)).reshape(len(W), S, 9)
        f, m1, m2, g1, g2, no, dd, mm = np.moveaxis(q[..., 1:] / q[..., :1], 2, 0)
        bad = ~((f >= 1e-9) & (f <= 1 - 1e-9)).all(1)
        num, den, B, L = (
            ((g1 - f * m1) * (g2 - f * m2) / (f * (1 - f))).sum(1),
            (dd - mm**2).sum(1),
            no.mean(1),
            np.maximum(f, 1 - f).mean(1),
        )
        k = np.where(den > 0, num / den, 0.0)
        true = np.maximum(den / S, 1e-9)
        R = true / (true + B)
    return np.where(bad, 0.0, k), np.where(bad, 1.0, L), np.where(bad, 1.0, R)


def enough(n, power):
    """persons with at least this many pieces are used: the number at which (margin of two pure groups over the lowered yardstick) x root of persons is largest, for the strongest line; looks at counts only"""
    best = (0, 0)
    for k in np.unique(np.quantile(n, np.linspace(0, 0.98, 60)).astype(int)):
        if k < 6:
            continue
        N, r = (n >= k).sum(), power * k * 5 / 6
        m = erf(sqrt(r / 2)) ** 2 - float(lowered(0.5, r / (1 + r)))
        best = max(best, (m * sqrt(N) if N >= 40 else 0, int(k)))
    return best[1] or 6


def outsiders(y, person, z, used, w, middle):
    """the persons left out for few pieces: mean product of two different pieces, from the middle between the two parts, as a share of the same number of the persons used -> share, persons, error"""

    def spread(t, p):
        n = np.bincount(p)
        a, b = np.bincount(p, t), np.bincount(p, t * t)
        k = n >= 2
        v = ((a**2 - b) / np.maximum(n * (n - 1), 1))[k]
        return (
            (float(v.mean()), len(v), float(v.var() / len(v)))
            if len(v)
            else (0.0, 0, 0.0)
        )

    a, n, va = spread(y @ w - middle @ w, person)
    b, _, vb = spread(z @ w - middle @ w, used)
    return a / b, n, float(np.sqrt(va + (a / b) ** 2 * vb) / abs(b))


# ---------------------------------------------------------------------------------------------------------------------------------- groups of WHAT: does the difference move inside one person?
WHAT = dict(
    moves="the two parts differ in something that also changes inside a person from day to day",
    still="the two parts differ in something that does not change inside a person here (a habit, a subject, a place, a writer, or a trait that these persons keep; the texts cannot tell which)",
    open="what the two parts differ in cannot be told: part of it changes inside a person, part does not",
    few="what the two parts differ in cannot be told: that needs two texts a day and three days or more from most persons",
)
SCALE = (
    "; that a writer with a bent scale made them out of one even line of persons is NOT excluded",
    "; a bent scale of the writer does not explain them",
)


def days(X, person, day, scene, dims=64, seed=1):
    """persons' means and the directions in which ONE person's days differ, in units of the scatter of texts inside a day; None = too few days or texts a day"""
    T = np.bincount(day)
    who = np.zeros(len(T), int)
    who[day] = person
    if np.median(T) < 2 or np.median(np.bincount(who)) < 3:
        return None
    rng = np.random.default_rng(seed)
    y = X - two_way(X, person, scene)[scene]
    y -= y.mean(0)
    u = np.linalg.eigh(y.T @ y)[1]
    N, J = person.max() + 1, len(T)
    dims = max(min(dims, X.shape[1], (len(X) - J) // 5), 2)
    y = y @ u[:, -dims:]
    o, T = means(y, day, J)
    e = y - o[day]
    w, u = np.linalg.eigh(e.T @ e / (len(y) - J))
    o = o @ (u / np.sqrt(np.maximum(w, 1e-12)))
    p, n = means(o, who, N)
    r = o - p[who]
    S = r.T @ r / (J - N)
    it = np.mean(1 / T)

    def noise():
        e = rng.standard_normal((J, dims)) / np.sqrt(T)[:, None]
        e -= means(e, who, N)[0][who]
        return np.linalg.eigvalsh(e.T @ e / (J - N))[-1]

    edge = max(noise() for _ in range(20))
    w, u = np.linalg.eigh(S)
    return dict(p=p, M=u[:, w > edge], S=S - it * np.eye(dims))


def of_what(d, members, halves=200, draws=300, seed=1):
    """share = part of the squared difference of the two parts that lies in directions in which ONE person's days differ (noise taken out by two halves of the persons); along = how much one person moves along the difference, in squared distances of the parts"""
    if d is None or min(members.sum(), (~members).sum()) < 4:
        return dict(share=None, along=None, sentence=WHAT["few"] + SCALE[0])
    rng = np.random.default_rng(seed)
    p, M = d["p"], d["M"]
    A, B = np.flatnonzero(members), np.flatnonzero(~members)
    bs = []

    def one(draw):
        a, b = rng.permutation(A), rng.permutation(B)
        h, k = len(a) // 2, len(b) // 2
        q = (lambda s: rng.choice(s, len(s))) if draw else (lambda s: s)
        u, v = (
            p[q(a[:h])].mean(0) - p[q(b[:k])].mean(0),
            p[q(a[h:])].mean(0) - p[q(b[k:])].mean(0),
        )
        return (u @ M) @ (v @ M), u @ v

    v = np.array([one(False) for _ in range(halves)]).mean(0)
    bs = np.array([one(True) for _ in range(draws)])
    D = p[members].mean(0) - p[~members].mean(0)
    u = D / (D @ D)
    share, along = float(v[0] / v[1]), float(u @ d["S"] @ u)
    return dict(
        share=round(share, 2),
        share_range=[
            round(float(q), 2) for q in np.quantile(bs[:, 0] / bs[:, 1], [0.025, 0.975])
        ],
        along=round(along, 3),
        moving_directions=int(M.shape[1]),
        sentence=WHAT["still" if share <= 0.35 else "open" if share < 0.8 else "moves"]
        + SCALE[int(along >= 0.2)],
    )


# ---------------------------------------------------------------------------------------------------------------------------------- lines and parts of a line
def _cdf(x):
    return 0.5 * (1 + np.vectorize(erf)(np.asarray(x, float) / sqrt(2)))


def _quantile(p):  # normal quantiles, by halving
    lo, hi = -9.0, 9.0
    for _ in range(60):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if _cdf(m) < p else (lo, m)
    return (lo + hi) / 2


def again(K, R):
    """one normal heap in K equal parts: chance that a second set of as many texts puts a person into the same part, R = reliability of one set"""
    x = np.linspace(-6, 6, 481)
    c = np.r_[-np.inf, [_quantile(k / K) for k in range(1, K)], np.inf]
    f = np.exp(-x * x / 2)
    f /= f.sum()
    R = min(max(R, 1e-6), 1 - 1e-9)
    q = np.diff(np.stack([_cdf((v - sqrt(R) * x) / sqrt(1 - R)) for v in c]), axis=0)
    return float((q**2).sum(0) @ f)


def on_line(d, splits, R):
    """the strongest line, persons held out: share of the lasting differences that the position keeps and that 2 to 5 equal parts keep; same part again"""
    D, M = d["pairs"]["all"]
    den = top = 0.0
    keep = {K: 0.0 for K in range(2, 6)}
    for s in [
        s
        for s in range(splits)
        if d["rounds"][s] is not None and len(d["rounds"][s][0])
    ]:
        i, _, b1, b2, _, A = d["rounds"][s]
        b1, b2, A = b1 - b1.mean(), b2 - b2.mean(), A - A.mean()
        den += D[i].mean() - M[i].mean() ** 2
        top += (A @ b1) * (A @ b2) / (A @ A) / len(i)
        A = d["rounds"][s][5]
        for K in keep:
            g = (A[:, None] > d["cuts"][i, K, : K - 1]).sum(1)
            keep[K] += sum(
                (g == a).mean() * b1[g == a].mean() * b2[g == a].mean()
                for a in range(K)
                if (g == a).any()
            )
    h = d["place"]
    same = {
        K: float(
            (lambda g: (g[:, 0] == g[:, 1]).mean())(
                (h[:, :, None] > d["cuts"][:, None, K, : K - 1]).sum(2)
            )
        )
        for K in keep
    }
    return dict(
        position_keeps=round(top / den, 3),
        parts_keep={K: round(v / den, 3) for K, v in keep.items()},
        same_part_again_with_half_of_the_pieces={
            K: round(v, 3) for K, v in same.items()
        },
        same_part_again={K: round(again(K, R), 3) for K in keep},
    )


# ---------------------------------------------------------------------------------------------------------------------------------- the whole
def analyse(
    X,
    person,
    scene=None,
    occasion=None,
    writer=None,
    part=None,
    dims=None,
    folds=5,
    splits=6,
    starts=40,
    seed=1,
):
    """-> (report, model).  report holds aggregates only; the model places new persons"""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    X = np.asarray(X)
    notes = []
    names, person = np.unique(person, return_inverse=True)
    keep = first_seen(X, person)
    texts = len(X)
    if not keep.all():
        notes.append(
            f"{(~keep).sum()} texts were copies of a text of the same person and were counted once"
        )
    keys = [np.asarray(k) for k in (scene, writer) if k is not None] or (
        [np.asarray(part)] if part is not None else []
    )
    label = (
        [tuple(v) for v in zip(*[k.tolist() for k in keys])] if keys else [()] * texts
    )
    known = {k: i for i, k in enumerate(sorted(set(label), key=str))}
    sc = np.array([known[k] for k in label])
    person, sc = person[keep], sc[keep]
    X = X[keep]
    if scene is None:
        notes.append(
            "no scene key was given: heaps may be topics or places, not persons"
        )
    unit = codes(person, np.asarray(occasion)[keep]) if occasion is not None else None
    piece = "day" if unit is not None else "text"
    owner = (
        person[np.unique(unit, return_index=True)[1]] if unit is not None else person
    )
    n = np.bincount(owner)
    if unit is None:
        notes.append(
            "no occasion key was given: every text counts as an independent look; if persons wrote several texts a day, heaps may be moods of a day"
        )
    sd = None
    if part is not None:
        side = np.unique(np.asarray(part), return_inverse=True)[1][keep]
        assert side.max() == 1, "part must have two values"
        if unit is None:
            sd = side
        else:
            v = np.bincount(unit, side) / np.bincount(unit)
            sd = np.where(v == 0, 0, np.where(v == 1, 1, 2))
            notes += (
                [
                    f"{(sd == 2).sum()} days hold texts of both surroundings and are left out of the check between them"
                ]
                if (sd == 2).any()
                else []
            )
    V = narrow(X, sc)
    X = (
        X.astype(np.float64)
        if V is None
        else np.concatenate(
            [X[a : a + 8192].astype(np.float64) @ V for a in range(0, len(X), 8192)]
        )
    )
    out = dict(
        tool=VERSION,
        verdict="",
        persons=len(n),
        persons_judged=0,
        texts=texts,
        piece=piece,
        pieces_a_person=[int(v) for v in np.quantile(n, [0, 0.5, 1])],
        directions=0,
        reliability=[],
        groups=[],
        called=0,
        could_show=None,
        lines=None,
        notes=notes,
    )
    end = lambda v: (
        out.update(verdict=v, seconds=round(time.time() - t0, 1)),
        out,
        dict(
            scenes=known,
            scene_mean=np.zeros((len(known), X.shape[1])),
            narrow=V,
            groups=[],
            power=[],
            version=VERSION,
        ),
    )[1:]
    if (n >= LEAST_PIECES).sum() < LEAST_PERSONS:
        return end(
            f"cannot be told: only {(n >= LEAST_PIECES).sum()} of {len(n)} persons have {LEAST_PIECES} or more {piece}s, {LEAST_PERSONS} are needed"
        )
    block = blocks(person, sc) if keys else np.zeros(1, int)
    nb = block.max() + 1
    at = two_way(X, person, sc) if keys else means(X, sc, 1)[0]
    if nb > 1:  # inside a block only: the persons of every block get the same middle
        pb = block[sc[np.unique(person, return_index=True)[1]]]
        m = means(X - at[sc], person, len(pb))[0]
        for b in range(nb):
            at[block == b] += m[pb == b].mean(0)
        notes.append(
            f"the scenes fall into {nb} blocks that no person links: persons are compared inside a block only; a difference between blocks cannot be seen from these texts"
        )
    used = np.ones(len(n), bool)
    take = least = None
    room = max(min(X.shape[1], (len(owner) - len(n)) // 2), 1)
    if (
        len(np.unique(n)) > 1
    ):  # unequal numbers: too few pieces = left out, the others are placed and looked at with the same number
        i = n[person] >= 6
        q = np.unique(person[i], return_inverse=True)[1]
        m0 = space(
            X[i],
            q,
            at,
            sc[i],
            np.unique(unit[i], return_inverse=True)[1] if unit is not None else None,
            min(64, room),
            rng,
        )[2]
        least = enough(n, m0["power"][0] if len(m0["power"]) else 0.1)
        used = n >= least
        take = max(min(int(np.floor(least * (splits - 1) / splits)), least - 2), 1)
        notes.append(
            f"{(~used).sum()} of {len(n)} persons with fewer than {least} {piece}s are NOT judged; everybody else was placed by {take} {piece}s"
        )
    elif n[0] < 2 * splits:
        take = max(
            min(int(np.floor(n[0] * (splits - 1) / splits)), int(n[0]) - 2), 1
        )  # few pieces: two are left for the judging
    k = n[used]
    dims = max(
        min(
            int(np.clip(len(k) ** 2 / (1 / k).sum() / 50, 64, 256))
            if dims is None
            else dims,
            room,
        ),
        1,
    )  # main directions: persons x pieces / 50 (harmonic mean of the pieces)
    i = used[person]
    q = np.unique(person[i], return_inverse=True)[1]
    u = np.unique(unit[i], return_inverse=True)[1] if unit is not None else None
    z, p, model, y = space(X[i], q, at, sc[i], u, dims, rng)
    N = p.max() + 1
    power, nn = model["power"], model["texts"]
    sd = sd[used[owner]] if sd is not None else None
    model.update(
        scenes=known, block=block, narrow=V, groups=[], used=used, version=VERSION
    )
    out.update(persons_judged=int(N), directions=len(power), main_directions=dims)
    if not len(power):
        return end(
            "cannot be told: no direction in which these persons differ reliably (reliability .5 or more, above the edge of the noise)"
        )
    R = power / (power + 1 / nn)
    out["reliability"] = [round(float(v), 3) for v in R]
    full = means(z, p, N)[0]
    model["full"] = full
    found = candidates(full, rng, starts)
    first = np.eye(len(power))[0]
    judged = held_out(
        y,
        p,
        full,
        found + [(first, 0.0, "line")],
        rng,
        folds,
        splits,
        starts,
        take,
        least,
        sd,
    )
    model["owner"] = p
    if (~used).any():
        ya = (X[~i] - at[sc[~i]]) @ model["map"] - model["mid"]
        pa = np.unique(person[~i], return_inverse=True)[1]
        if unit is not None:
            o = np.unique(unit[~i], return_inverse=True)[1]
            ya = means(ya, o, o.max() + 1)[0]
            pa = pa[np.unique(o, return_index=True)[1]]
    six = list(range(splits))
    held_back = 0
    one_day = None
    for (w, c, how), d in zip(found, judged):
        W = np.stack(
            [np.bincount(rng.integers(0, N, N), minlength=N) for _ in range(DRAWS)]
        ).astype(float)
        k, L, r = (float(v[0]) for v in kept_of(d, np.ones((1, N)), six))
        q = kept_of(d, W, six)
        B = float(lowered(L, r))
        free = q[0] - lowered(q[1], q[2])
        lo = np.quantile(free, LEVEL)
        over = (k - B) / max(float(free.std()), 1e-9)
        low_plain = float(np.quantile(q[0] - plain(q[1]), LEVEL))
        steady = d["again"] >= 0.8
        D, G = (
            (float(dip(d["look"]) * np.sqrt(N)), valley(d["look"]))
            if steady
            else (0.0, 0.0)
        )
        g = full @ w > c
        one, two = full[g].mean(0), full[~g].mean(0)
        small = int(min(g.sum(), N - g.sum()))
        by = dict(
            kept=bool(lo > 0 and steady and (1 - L) * N >= SMALL),
            dip=bool(D > limit(DIP_LINE, N)),
            valley=bool(G > limit(VALLEY_LINE, N)),
        )
        outs = (
            outsiders(ya, pa, z, p, w, (one + two) / 2)
            if (~used).any()
            else (None, 0, None)
        )
        hole = outs[1] >= 20 and outs[0] + 2.33 * outs[2] < 1
        held_back += any(by.values()) and hole
        call = any(by.values()) and not hole
        inner = np.concatenate([full[g] - one, full[~g] - two])
        e, uu = np.linalg.eigh(inner.T @ inner / (N - 2) - np.diag(1 / power) / nn)
        model["groups"].append(
            dict(
                direction=w,
                cut=c,
                one=one,
                two=two,
                share=float(g.mean()),
                inner=(uu * np.maximum(e, 0)) @ uu.T,
                called=call,
                members=g,
                same=float(d["same"].mean()),
            )
        )
        row = dict(
            called=call,
            by=[k_ for k_, v in by.items() if v],
            share_of_part_one=round(float(g.mean()), 3),
            smaller_part=small,
            kept=round(k, 3),
            one_heap_keeps_at_most=round(float(plain(L)), 3),
            lowered_for_the_noise_of_the_placing=round(B, 3),
            kept_lower_end=round(float(B + lo), 3),
            errors_over_the_yardstick=round(float(over), 1),
            over_the_plain_one=bool(low_plain > 0),
            reliability_of_the_placing=round(r, 3),
            dip=round(D, 3),
            dip_line=round(limit(DIP_LINE, N), 3),
            valley=round(G, 1),
            valley_line=round(limit(VALLEY_LINE, N), 1),
            same_direction_in_all_fifths=round(float(d["again"]), 2),
            same_side_in_the_fifths=round(float(d["same"].mean()), 3),
            new_persons_can_be_placed=bool(call and d["same"].mean() >= 0.9),
            left_out_stand_in_the_gap=bool(any(by.values()) and hole),
            hint=bool(
                not any(by.values())
                and not hole
                and steady
                and over >= HINT
                and (1 - L) * N >= SMALL
            ),
            sought=how,
        )
        if (
            sd is not None
        ):  # placed in the one surrounding, judged in the other: only the plain yardstick is safe here
            (Da, Ma), (Db, Mb) = (d["pairs"][f"judged in {s}"] for s in (0, 1))
            ok = (np.bincount(p[sd == 0], minlength=N) >= 4) & (
                np.bincount(p[sd == 1], minlength=N) >= 4
            )
            row["surroundings"] = dict(persons=int(ok.sum()), judged=[])
            if ok.sum() >= 40:
                va, vb = (
                    Da[ok].mean() - Ma[ok].mean() ** 2,
                    Db[ok].mean() - Mb[ok].mean() ** 2,
                )
                row["surroundings"]["true_positions_correlate"] = round(
                    float(np.cov(Ma[ok], Mb[ok])[0, 1] / np.sqrt(max(va * vb, 1e-12))),
                    2,
                )
                for s in (0, 1):
                    name = f"judged in {s}"
                    ks, Ls, rs = (
                        float(v[0])
                        for v in kept_of(d, ok[None].astype(float), [name], name)
                    )
                    q = kept_of(d, W * ok, [name], name)
                    row["surroundings"]["judged"].append(
                        dict(
                            judged_in=s,
                            kept=round(ks, 3),
                            one_heap_keeps_at_most=round(float(plain(Ls)), 3),
                            lower_end=round(
                                float(
                                    plain(Ls) + np.quantile(q[0] - plain(q[1]), LEVEL2)
                                ),
                                3,
                            ),
                            stands=bool(np.quantile(q[0] - plain(q[1]), LEVEL2) > 0),
                            reliability_of_the_placing=round(rs, 3),
                        )
                    )
        out["groups"].append(row)
    if held_back:
        notes.append(
            f"{outs[1]} persons with few {piece}s stand between two parts: the gap may be made by leaving them out, no call"
        )
    called = [j for j, g in enumerate(out["groups"]) if g["called"]]
    out["called"] = len(called)
    if called:
        day = (
            codes(q0 := person[i], np.asarray(occasion)[keep][i])
            if occasion is not None
            else None
        )
        one_day = (
            days(X[i], codes(q0), day, sc[i] if keys else np.zeros(i.sum(), int))
            if day is not None
            else None
        )
        for j in called:
            out["groups"][j]["of_what"] = of_what(
                one_day, model["groups"][j]["members"]
            )
            out["groups"][j]["new_persons_on_the_right_side"] = {
                k: round(right_side(model["groups"][j], power, k), 3)
                for k in (1, 2, 4, 8, 16, 24)
            }
    R1 = float(R[0])
    model["thirds"] = np.quantile(full[:, 0], [1 / 3, 2 / 3]) * sqrt(R1)
    out["lines"] = dict(
        typical_error=[round(float(sqrt(1 - v)), 2) for v in R],
        strongest_line=on_line(judged[-1], splits, R1),
    )
    far = lambda v: (
        None if v is None else ("two points only" if v == float("inf") else round(v, 1))
    )
    best, mine = sight(N, R1), sight(N / 15, R1)
    out["could_show"] = dict(any_test=far(best), this_tool=far(mine))
    order = sorted(
        range(len(found)),
        key=lambda j: (not out["groups"][j]["called"], -out["groups"][j]["dip"]),
    )
    out["groups"] = [out["groups"][j] for j in order]
    model["groups"] = [model["groups"][j] for j in order]
    out["verdict"] = (
        f"not one heap of mean {piece}s along {len(called)} direction{'s' if len(called) > 1 else ''}, among the {N} of {len(n)} persons who wrote enough"
        if called
        else f"cannot be told: with {N} persons and positions of reliability {R1:.2f} no test could show even two groups that are points"
        if best is None
        else "one heap is not excluded: give positions on lines, not groups"
    )
    out["seconds"] = round(time.time() - t0, 1)
    return out, model


def right_side(g, power, k):
    """share of new persons of the SAME crowd that k pieces put on the right side, if both groups are normal: the closed form of the rule in place()"""
    D = g["one"] - g["two"]
    d = sqrt(max(D @ np.linalg.solve(g["inner"] + np.diag(1 / power) / k, D), 1e-12))
    f = float(np.clip(g["share"], 1e-3, 1 - 1e-3))
    l = np.log(f / (1 - f))
    return float(f * _cdf(d / 2 + l / d) + (1 - f) * _cdf(d / 2 - l / d))


def place(model, X, person, scene=None, occasion=None, writer=None, part=None, seed=1):
    """new persons, nothing fitted to them but the means of scenes nobody met.  Rows in the order of np.unique(person).  part is needed only if the first crowd had no scene and no writer, but part"""
    X = np.asarray(X)
    names, p = np.unique(person, return_inverse=True)
    keep = first_seen(X, p)
    notes = [f"{(~keep).sum()} copies were counted once"] if not keep.all() else []
    X, p = X[keep], p[keep]
    X = (
        X.astype(np.float64)
        if model["narrow"] is None
        else X.astype(np.float64) @ model["narrow"]
    )
    keys = [np.asarray(k)[keep] for k in (scene, writer) if k is not None] or (
        [np.asarray(part)[keep]] if part is not None else []
    )
    known = model["scenes"]
    if not len(model["power"]):
        raise SystemExit("the first crowd gave no direction: nobody can be placed")
    if not keys:
        at = np.broadcast_to(model["scene_mean"].mean(0), X.shape)
        notes += (
            [
                "no scene key was given: the mean of all scenes was taken, the stated certainty is too high"
            ]
            if len(known) > 1
            else []
        )
    else:
        s = np.array([known.get(k, -1) for k in zip(*[k.tolist() for k in keys])])
        met = s >= 0
        at = np.zeros_like(X)
        at[met] = model["scene_mean"][s[met]]
        if not met.all():
            k = codes(*[v[~met] for v in keys])
            u = k.max() + 1
            link = np.isin(p, p[met])
            fit = link[~met]
            ok = (
                np.bincount(k[fit], minlength=u) >= 20
                if fit.any()
                else np.zeros(u, bool)
            )
            new = means(X[~met], k, u)[0]
            if ok.any():
                a = two_way(
                    np.concatenate([X[met] - at[met], X[~met]]),
                    np.r_[p[met], p[~met]],
                    np.r_[np.zeros(met.sum(), int), 1 + k],
                )
                new[ok] = (a - a[0])[1:][ok]
            at[~met] = new[k]
            notes.append(
                f"{u} scenes were never met by the first persons: {ok.sum()} linked through persons who also wrote in known scenes, {(~ok).sum()} by the mean of the new persons (the middle of the new persons is then taken for the middle of the first ones: the stated certainty is too high)"
            )
    y = (X - at) @ model["map"] - model["mid"]
    if keys and not met.all() and (~ok).any():
        i = np.flatnonzero(~met)[~ok[k]]
        y[i] += model[
            "mid"
        ]  # centred by themselves: middle 0 = middle of the first persons
    if occasion is not None:
        o = codes(p, np.asarray(occasion)[keep])
        y = means(y, o, o.max() + 1)[0]
        p = p[np.unique(o, return_index=True)[1]]
    else:
        notes.append(
            "no occasion key was given: if a person's texts are of one day, the stated certainty is too high"
        )
    N, J, power = len(names), len(model["groups"]), model["power"]
    t, n = means(y, p, N)
    rel = 1 / (1 + 1 / (power[None] * n[:, None]))
    prob, far = np.zeros((N, J)), np.zeros((N, J), bool)
    d = len(power)
    lim = d + 2.33 * np.sqrt(2 * d) + 2
    looks = []
    rng = np.random.default_rng(seed)
    axis = lambda g, k: (lambda V: (V, np.linalg.solve(V, g["one"] - g["two"])))(
        g["inner"] + np.diag(1 / power) / k
    )
    for j, g in enumerate(model["groups"]):
        for k in np.unique(n):
            i = n == k
            V, h = axis(g, k)
            prob[i, j] = 1 / (
                1
                + np.exp(
                    np.clip(
                        -(t[i] - (g["one"] + g["two"]) / 2) @ h
                        - np.log(g["share"] / (1 - g["share"])),
                        -50,
                        50,
                    )
                )
            )
            far[i, j] = (
                np.minimum(
                    *[
                        np.einsum(
                            "ij,ji->i", t[i] - g[q], np.linalg.solve(V, (t[i] - g[q]).T)
                        )
                        for q in ("one", "two")
                    ]
                )
                > lim
            )
        if g[
            "called"
        ]:  # does the NEW crowd show the two heaps as well?  same number of pieces for everybody
            k = int(np.quantile(n, 0.2))
            enough_ = n >= max(k, 1)
            order = np.argsort(rng.random(len(y)) + 10.0 * p)
            rank = np.empty(len(y), int)
            rank[order] = (
                np.arange(len(y)) - np.r_[0, np.cumsum(n.astype(int))[:-1]][p[order]]
            )
            e = (rank < k) & enough_[p]
            M = int(enough_.sum())
            if k < 16 or M < 100:
                looks.append(
                    "not known whether this crowd has the groups: the look needs 100 persons with 16 or more pieces"
                )
            else:
                v = np.sqrt(M) * dip(
                    means(y[e], np.unique(p[e], return_inverse=True)[1], M)[0]
                    @ axis(g, k)[1]
                )
                looks.append(
                    f"the new crowd shows two heaps along this direction as well (dip {v:.2f}, line {limit(DIP_LOOK, M):.2f})"
                    if v > limit(DIP_LOOK, M)
                    else f"not known whether this crowd has the groups (dip {v:.2f} is under its line {limit(DIP_LOOK, M):.2f})"
                )
            if g["same"] < 0.9:
                notes.append(
                    f"direction {j + 1}: the laws of the five fifths put only {g['same']:.0%} of the first persons on the same side: do not place persons by it"
                )
            if far[:, j].mean() > 0.1:
                notes.append(
                    f"ALARM, direction {j + 1}: {far[:, j].mean():.0%} of the new persons lie far from both groups: other texts, another writer, a wrong or missing key, or copies"
                )
    group = np.where(prob >= 0.9, 1, np.where(prob <= 0.1, 2, 0))
    pos = t * rel
    sd = np.sqrt(1 - rel)
    edge = np.r_[-np.inf, model["thirds"], np.inf]
    P3 = np.diff(
        np.stack([_cdf(np.clip((c - pos[:, 0]) / sd[:, 0], -9, 9)) for c in edge]),
        axis=0,
    )
    third = np.where(P3.max(0) >= 0.8, P3.argmax(0) + 1, 0)
    return dict(
        person=names,
        pieces=n.astype(int),
        position=pos,
        error=sd,
        probability=prob,
        group=group,
        far=far,
        third=third,
        called=np.array([g["called"] for g in model["groups"]], bool),
        new_crowd=looks,
        notes=notes,
    )
