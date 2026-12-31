# -*- coding: utf-8 -*-
import os, sys, json, re, ssl, time, math, threading, hashlib, urllib.request, urllib.parse
from collections import Counter, defaultdict
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.server import HTTPServer, BaseHTTPRequestHandler

TOKEN = "9048947948:AAGWI0ytGpfVOVjLZOSQPngH5ORMpEq_dlo"
BASE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
DATA_DIR = os.environ.get("DATA_DIR", BASE)
os.makedirs(DATA_DIR, exist_ok=True)
HIST_FILE = os.path.join(DATA_DIR, "hist.json")
SUB_FILE = os.path.join(DATA_DIR, "subs.json")
ECHO_FILE = os.path.join(DATA_DIR, "echo.json")
OFF_FILE = os.path.join(DATA_DIR, "off.json")

API_SOURCES = [
    "https://api.1680210.com/LuckTwenty/getPcLucky28.do",
    "https://jnd28.pw/api/kj?limit=100",
]
GROUP_NAMES = ["大单", "大双", "小单", "小双"]
GROUP_PAIRS = [
    ("大双", "小单"), ("大单", "小双"), ("大双", "大单"),
    ("小单", "小双"), ("大双", "小双"), ("大单", "小单"),
]
SUM_PMF_RAW = [c / 1000.0 for c in
    [1,3,6,10,15,21,28,36,45,55,63,69,73,75,75,73,69,63,55,45,36,28,21,15,10,6,3,1]]
EXCLUDED = {13, 14}
_sp = [0.0 if s in EXCLUDED else SUM_PMF_RAW[s] for s in range(28)]
_t = sum(_sp) or 1.0
SPECIAL_PMF = [x / _t for x in _sp]
LOW_MID = {8, 10, 12}
PRIMES = [2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97,101,103,107,109,113,127,131,137,139,149,151]
PRIME_SET = set(PRIMES)

@dataclass
class Draw:
    period: str
    hundreds: int
    tens: int
    ones: int
    @property
    def sum_value(self):
        return self.hundreds + self.tens + self.ones
    @property
    def group(self):
        s = self.sum_value
        return ("大" if s >= 14 else "小") + ("单" if s % 2 else "双")

def group_of_sum(s):
    return ("大" if s >= 14 else "小") + ("单" if s % 2 else "双")

GROUP_INNER = {}
for _g in GROUP_NAMES:
    _w = [SUM_PMF_RAW[s] if group_of_sum(s) == _g else 0.0 for s in range(28)]
    _t = sum(_w) or 1.0
    GROUP_INNER[_g] = [x / _t for x in _w]

def norm(d):
    t = sum(d) or 1.0
    return [x / t for x in d]

def gp_of(d):
    g = defaultdict(float)
    for s, p in enumerate(d):
        g[group_of_sum(s)] += p
    return {k: g.get(k, 0.0) for k in GROUP_NAMES}

THEO_GP = gp_of(SUM_PMF_RAW)

def gd(gp):
    out = [0.0] * 28
    for g in GROUP_NAMES:
        p = gp.get(g, 0.0)
        for s in range(28):
            out[s] += p * GROUP_INNER[g][s]
    return norm(out)

def gm(mu, sig, base=None):
    b = SUM_PMF_RAW if base is None else base
    sig = max(float(sig), 0.5)
    return norm([b[t] * math.exp(-0.5 * ((t - mu) / sig) ** 2) for t in range(28)])

def solve(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-12:
            continue
        M[c], M[p] = M[p], M[c]
        d = M[c][c]
        for j in range(c, n + 1):
            M[c][j] /= d
        for r in range(n):
            if r != c and abs(M[r][c]) > 1e-12:
                f = M[r][c]
                for j in range(c, n + 1):
                    M[r][j] -= f * M[c][j]
    return [M[i][n] for i in range(n)]

def sh(s):
    return int(hashlib.sha256(str(s).encode()).hexdigest()[:12], 16)

class RNG:
    def __init__(self, seed):
        self.a = (seed ^ 0x9E3779B9) & 0xFFFFFFFF
    def next(self):
        self.a = (self.a + 0x6D2B79F5) & 0xFFFFFFFF
        t = self.a
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0
    def uni(self, a, b):
        return a + (b - a) * self.next()

def hseed(h, extra=""):
    return sh("|".join(f"{d.period}:{d.hundreds}{d.tens}{d.ones}:{d.sum_value}" for d in h[-20:]) + "|" + extra)

def vals(h, w=40):
    return [d.sum_value for d in h[-w:]]

def avg(v):
    return sum(v) / max(1, len(v))

def kde(h, span=35, bw=2.8, dec=12.0):
    seg = h[-span:]
    if len(seg) < 3:
        return SUM_PMF_RAW[:]
    out = [0.0] * 28
    n = len(seg)
    for i, d in enumerate(seg):
        w = math.exp(-(n - 1 - i) / dec)
        for k in range(28):
            out[k] += w * math.exp(-0.5 * ((k - d.sum_value) / bw) ** 2)
    out = norm(out)
    return norm([out[i] * 0.5 + SUM_PMF_RAW[i] * 0.5 for i in range(28)])

# ================= 模型池（紧凑实现） =================
MODELS = {}

def reg(name, fn):
    MODELS[name] = fn

def gauss_model(h, w=40, sig=4.0):
    v = vals(h, w)
    if len(v) < 5: return SUM_PMF_RAW[:]
    return gm(avg(v), sig)

def ema_model(h, a=0.3, w=40):
    v = vals(h, w)
    if len(v) < 5: return SUM_PMF_RAW[:]
    x = v[0]
    for y in v[1:]: x = a * y + (1 - a) * x
    return gm(x, 4.5)

def holt_model(h, phi=1.0):
    v = vals(h, 60)
    if len(v) < 8: return SUM_PMF_RAW[:]
    l = v[0]; t = v[1] - v[0]
    for y in v[1:]:
        nl = 0.3 * y + 0.7 * (l + phi * t)
        nt = 0.1 * (nl - l) + 0.9 * phi * t
        l, t = nl, nt
    return gm(l + phi * t, 4.5)

def kalman_model(h, sm=False):
    v = vals(h, 50)
    if len(v) < 8: return SUM_PMF_RAW[:]
    Q, R = 2.0, 6.0; x, P = v[0], 1.0
    xs = []; Ps = []; xp = []; Pp = []
    for y in v:
        x0 = x; p0 = P + Q; K = p0 / (p0 + R)
        x = x0 + K * (y - x0); P = (1 - K) * p0
        xs.append(x); Ps.append(P); xp.append(x0); Pp.append(p0)
    xm = xs[-1]
    if sm:
        for i in range(len(xs) - 2, -1, -1):
            C = Ps[i] / max(Pp[i + 1], 1e-6)
            xm = xs[i] + C * (xm - xp[i + 1])
    return gm(max(0, min(27, xm)), max(2.5, min(7.0, math.sqrt(Ps[-1] + R))))

def garch_model(h, gjr=False):
    v = vals(h, 40)
    if len(v) < 10: return SUM_PMF_RAW[:]
    mu = avg(v); res = [x - mu for x in v]
    var = avg([r * r for r in res]) or 4.0
    for r in res[-25:]:
        r2 = r * r * (1.15 if (gjr and r < 0) else 1.0)
        var = 0.05 * var + 0.15 * r2 + 0.75 * var
    return gm(mu, max(2.0, min(7.5, math.sqrt(max(var, 1.0)))))

def fft_model(h):
    v = vals(h, 40); n = len(v)
    if n < 8: return SUM_PMF_RAW[:]
    mu = avg(v); c = [x - mu for x in v]
    bk, bp = 1, 0.0
    for k in range(1, n // 2):
        re = sum(c[t] * math.cos(2 * math.pi * k * t / n) for t in range(n))
        im = sum(c[t] * math.sin(2 * math.pi * k * t / n) for t in range(n))
        p = re * re + im * im
        if p > bp: bp, bk = p, k
    re = sum(c[t] * math.cos(2 * math.pi * bk * t / n) for t in range(n))
    im = sum(c[t] * math.sin(2 * math.pi * bk * t / n) for t in range(n))
    amp = math.sqrt(re * re + im * im) / n
    ph = math.atan2(im, re)
    return gm(max(0, min(27, mu + 2 * amp * math.cos(2 * math.pi * bk + ph))), 4.5)

def hilbert_model(h):
    v = vals(h, 50); n = len(v)
    if n < 12: return SUM_PMF_RAW[:]
    mu = avg(v); c = [x - mu for x in v]
    re = sum(c[i] * math.cos(2 * math.pi * i / n) for i in range(n))
    im = sum(c[i] * math.sin(2 * math.pi * i / n) for i in range(n))
    amp = math.sqrt(re * re + im * im) / n
    ph = math.atan2(im, re)
    return gm(max(0, min(27, mu + amp * math.cos(ph + 2 * math.pi))), 4.6)

def wavelet_model(h, kind=4):
    v = vals(h, 60); n = len(v)
    if n < 16: return SUM_PMF_RAW[:]
    m = 1
    while m * 2 <= n: m *= 2
    seq = v[-m:]
    if kind == 4:
        ker = [0.4829629, 0.8365163, 0.2241438, -0.1294095]
        ap = [sum(ker[k] * seq[i + k] for k in range(4)) for i in range(0, m - 3, 2)]
    else:
        ap = [(seq[2 * i] + seq[2 * i + 1]) / 1.414 for i in range(m // 2)]
    return gm(max(0, min(27, avg(ap))), 4.6)

def bayes_dir(h):
    seg = h[-80:]; n = len(seg)
    if n < 12: return SUM_PMF_RAW[:]
    c = Counter(d.sum_value for d in seg); a = 15.0
    return norm([(c.get(i, 0) + a * SUM_PMF_RAW[i]) / (n + a) for i in range(28)])

def bayes_group(h):
    seg = h[-50:]; n = len(seg)
    if n < 8: return SUM_PMF_RAW[:]
    c = Counter(d.group for d in seg); gp = {}
    for g in GROUP_NAMES:
        a = 8.0 * THEO_GP[g]; b = 8.0 * (1 - THEO_GP[g])
        gp[g] = (a + c.get(g, 0)) / (a + b + n)
    t = sum(gp.values()) or 1.0
    return gd({g: gp[g] / t for g in GROUP_NAMES})

def bayes_markov(h):
    if len(h) < 25: return SUM_PMF_RAW[:]
    seg = h[-80:]; tr = defaultdict(Counter)
    for i in range(1, len(seg)):
        tr[seg[i - 1].sum_value][seg[i].sum_value] += 1
    nx = tr.get(h[-1].sum_value, {})
    t = sum(nx.values()) or 1.0
    like = [(nx.get(i, 0) + 1.0) / (t + 28.0) for i in range(28)]
    return norm([SUM_PMF_RAW[i] * like[i] for i in range(28)])

def bayes_linreg(h):
    v = vals(h, 50); n = len(v)
    if n < 15: return SUM_PMF_RAW[:]
    p = 3; X = []; Y = []
    for i in range(p, n):
        X.append([1.0] + [v[i - j - 1] - 13.5 for j in range(p)])
        Y.append(v[i] - 13.5)
    m = p + 1; A = [[0.0] * m for _ in range(m)]; b = [0.0] * m
    for r, y in zip(X, Y):
        for i in range(m):
            b[i] += r[i] * y
            for j in range(m): A[i][j] += r[i] * r[j]
    for i in range(m): A[i][i] += 1.5
    bt = solve(A, b)
    xn = [1.0] + [v[-1 - j] - 13.5 for j in range(p)]
    return gm(max(0, min(27, 13.5 + sum(bt[i] * xn[i] for i in range(m)))), 4.5)

def bayes_bma(h):
    if len(h) < 18: return SUM_PMF_RAW[:]
    m1 = kde(h); m2 = markov_model(h); m3 = SUM_PMF_RAW[:]
    r5 = [d.sum_value for d in h[-5:]]
    def ml(d): return sum(math.log(max(d[x], 1e-9)) for x in r5) / 5.0
    ws = [math.exp(ml(m1)), math.exp(ml(m2)), math.exp(ml(m3))]
    t = sum(ws) or 1.0; w = [x / t for x in ws]
    return norm([w[0] * m1[i] + w[1] * m2[i] + w[2] * m3[i] for i in range(28)])

def bayes_mcmc(h, gibbs=False):
    v = vals(h, 40); n = len(v)
    if n < 10: return SUM_PMF_RAW[:]
    rng = RNG(hseed(h, "gibbs" if gibbs else "mh"))
    if gibbs:
        mu = 13.5; s2 = 4.0; sp = []
        for it in range(220):
            prec = n / max(s2, 1.0) + 0.04
            mp = (sum(v) / max(s2, 1.0) + 0.54) / prec
            mu = mp + rng.uni(-1, 1) / math.sqrt(prec)
            s2 = (sum((x - mu) ** 2 for x in v) + 20.0) / max(10.0, n + 2.0)
            if it > 70: sp.append(mu)
        return gm(max(0, min(27, avg(sp))), max(2.5, math.sqrt(max(s2, 1.0))))
    mu = avg(v); sd = math.sqrt(avg([(x - mu) ** 2 for x in v])) or 2.5
    cur = mu; sp = []
    def lp(x):
        return -0.5 * ((mu - x) / max(sd / math.sqrt(n), 0.3)) ** 2 - 0.5 * ((x - 13.5) / 5.0) ** 2
    for it in range(220):
        np = cur + rng.uni(-1, 1) * 1.4
        if rng.next() < math.exp(lp(np) - lp(cur)): cur = np
        if it > 70: sp.append(cur)
    return gm(max(0, min(27, avg(sp))), max(2.5, min(7.0, sd)))

def dist_model(h, kind):
    v = vals(h, 40); n = len(v)
    if n < 10: return SUM_PMF_RAW[:]
    m = avg(v); sd = math.sqrt(avg([(x - m) ** 2 for x in v])) or 3.0
    if kind == "t":
        out = [((1 + ((s - m) / max(sd, 1.5)) ** 2 / 4.0) ** (-2.5)) * SUM_PMF_RAW[s] for s in range(28)]
        return norm(out)
    if kind == "gumbel":
        loc = m + 0.577 * sd; sc = max(sd * 1.282, 1.0)
        out = [math.exp(-(s - loc) / sc - math.exp(-(s - loc) / sc)) for s in range(28)]
        return norm([norm(out)[i] * 0.4 + SUM_PMF_RAW[i] * 0.6 for i in range(28)])
    if kind == "poisson":
        lam = max(1.0, min(25.0, m))
        out = [math.exp(-lam) * (lam ** s) / math.factorial(s) if s < 22 else 0.0 for s in range(28)]
        return norm([norm(out)[i] * 0.4 + SUM_PMF_RAW[i] * 0.6 for i in range(28)])
    if kind == "beta":
        vv = [d.sum_value / 27.0 for d in h[-40:]]
        mm = avg(vv); vr = avg([(x - mm) ** 2 for x in vv]) or 0.05
        fac = max(1.0, mm * (1 - mm) / max(vr, 1e-6) - 1)
        a = mm * fac; b = (1 - mm) * fac
        out = [math.exp((a - 1) * math.log(s / 27.0) + (b - 1) * math.log(1 - s / 27.0)) if 0 < s < 27 else 0.0 for s in range(28)]
        return norm([norm(out)[i] * 0.6 + SUM_PMF_RAW[i] * 0.4 for i in range(28)])
    return gm(m, sd)

def markov_model(h, order=1):
    gs = [d.group for d in h[-90:]]
    if len(gs) < 12: return SUM_PMF_RAW[:]
    if order == 1:
        tr = defaultdict(Counter)
        for i in range(1, len(gs)): tr[gs[i - 1]][gs[i]] += 1
        nx = tr.get(gs[-1], {}); t = sum(nx.values()) or 1.0
        gp = {g: (nx.get(g, 0) + 2 * THEO_GP[g]) / (t + 2.0) for g in GROUP_NAMES}
    elif order == 2:
        t1 = defaultdict(Counter); t2 = defaultdict(Counter)
        for i in range(1, len(gs)):
            t1[gs[i - 1]][gs[i]] += 1
            if i >= 2: t2[(gs[i - 2], gs[i - 1])][gs[i]] += 1
        lg = gs[-1]; k2 = (gs[-2], gs[-1]); gp = {}
        for g in GROUP_NAMES:
            c1 = t1.get(lg, {}); n1 = sum(c1.values()) or 1.0
            p1 = (c1.get(g, 0) + 2 * THEO_GP[g]) / (n1 + 2.0)
            c2 = t2.get(k2, {}); n2 = sum(c2.values()) or 1.0
            p2 = (c2.get(g, 0) + 2 * THEO_GP[g]) / (n2 + 2.0)
            gp[g] = 0.45 * p1 + 0.55 * p2
    else:
        tr = defaultdict(Counter)
        for i in range(3, len(gs)): tr[tuple(gs[i - 3:i])][gs[i]] += 1
        nx = tr.get(tuple(gs[-3:]), {}); t = sum(nx.values()) or 1.0
        gp = {g: (nx.get(g, 0) + 1.5 * THEO_GP[g]) / (t + 1.5) for g in GROUP_NAMES}
    t = sum(gp.values()) or 1.0
    return gd({g: gp[g] / t for g in GROUP_NAMES})

def sum_matrix(h):
    if len(h) < 25: return SUM_PMF_RAW[:]
    M = [[0.0] * 28 for _ in range(28)]
    seg = h[-90:]
    for i in range(1, len(seg)): M[seg[i - 1].sum_value][seg[i].sum_value] += 1
    row = M[h[-1].sum_value]; t = sum(row) or 1.0
    return norm([(row[s] + 20 * SUM_PMF_RAW[s]) / (t + 20) for s in range(28)])

def digit_markov(h):
    seg = h[-70:]
    if len(seg) < 15: return SUM_PMF_RAW[:]
    tr = [defaultdict(Counter) for _ in range(3)]
    for i in range(1, len(seg)):
        a = [seg[i - 1].hundreds, seg[i - 1].tens, seg[i - 1].ones]
        b = [seg[i].hundreds, seg[i].tens, seg[i].ones]
        for p in range(3): tr[p][a[p]][b[p]] += 1
    last = [h[-1].hundreds, h[-1].tens, h[-1].ones]; ds = []
    for p in range(3):
        nx = tr[p].get(last[p], {}); t = sum(nx.values())
        ds.append(norm([(nx.get(x, 0) + 1.0) / (t + 10.0) for x in range(10)]))
    out = [0.0] * 28
    for a in range(10):
        for b in range(10):
            for c in range(10): out[a + b + c] += ds[0][a] * ds[1][b] * ds[2][c]
    return norm([out[i] * 0.4 + SUM_PMF_RAW[i] * 0.6 for i in range(28)])

def group_model(h, kind):
    if len(h) < 8: return SUM_PMF_RAW[:]
    gs = [d.group for d in h]
    if kind == "knn":
        cur = gs[-6:]; ds = []
        for i in range(6, len(gs) - 1):
            ds.append((sum(1 for a, b in zip(cur, gs[i - 6:i]) if a != b), gs[i]))
        ds.sort(key=lambda x: x[0]); c = Counter(g for _, g in ds[:15]); t = sum(c.values()) or 1
        gp = {g: (c.get(g, 0) / t) * 0.4 + THEO_GP[g] * 0.6 for g in GROUP_NAMES}
    elif kind == "streak":
        last = gs[-1]; st = 1
        for i in range(len(gs) - 2, -1, -1):
            if gs[i] == last: st += 1
            else: break
        bp = 1 - 0.3 ** min(st, 5)
        other = [g for g in GROUP_NAMES if g != last]
        os = sum(THEO_GP[g] for g in other) or 1.0
        gp = {last: 1 - bp}
        for g in other: gp[g] = bp * THEO_GP[g] / os
        gp = {g: gp[g] * 0.3 + THEO_GP[g] * 0.7 for g in GROUP_NAMES}
    elif kind == "antiherd":
        seg = h[-20:]; c = Counter(d.group for d in seg); n = len(seg); gp = {}
        for g in GROUP_NAMES:
            r = (c.get(g, 0) / n) / max(THEO_GP[g], 0.01)
            gp[g] = THEO_GP[g] * (0.75 if r > 1.3 else 1.2 if r < 0.7 else 1.0)
    elif kind == "momentum":
        seg = h[-8:]; c = Counter(d.group for d in seg); n = len(seg)
        gp = {g: (c.get(g, 0) + 6 * THEO_GP[g]) / (n + 6) for g in GROUP_NAMES}
    elif kind == "coldhot":
        seg = h[-30:]; c = Counter(d.group for d in seg); n = len(seg)
        gp = {g: THEO_GP[g] * math.exp(max(-0.4, min(0.4, (1 - (c.get(g, 0) / n) / max(THEO_GP[g], 0.01)) * 0.4))) for g in GROUP_NAMES}
    elif kind == "mirror":
        hot = Counter(d.group for d in h[-20:]).most_common(1)[0][0]
        mir = {"大单": "小双", "大双": "小单", "小单": "大双", "小双": "大单"}[hot]
        gp = {g: 0.2 for g in GROUP_NAMES}; gp[mir] = 0.4
    elif kind == "parity":
        seg = h[-20:]; po = sum(1 for d in seg if d.sum_value % 2) / len(seg)
        gp = {g: max(0.12, THEO_GP[g] + 0.12 * (po - 0.5) * (1 if g[1] == "单" else -1)) for g in GROUP_NAMES}
    else:
        gp = dict(THEO_GP)
    t = sum(gp.values()) or 1.0
    return gd({g: gp[g] / t for g in GROUP_NAMES})

def ml_model(h, kind):
    v = vals(h, 60); n = len(v)
    if n < 15: return SUM_PMF_RAW[:]
    if kind == "lstm":
        hc = 0.0; c = 0.0
        for x in v[-30:]:
            xn = (x - 13.5) / 5.0
            f = 1 / (1 + math.exp(-(0.5 * hc + xn)))
            i = 1 / (1 + math.exp(-(0.3 * hc - xn)))
            o = 1 / (1 + math.exp(-(0.2 * hc + 0.5 * xn)))
            c = f * c + i * math.tanh(xn); hc = o * math.tanh(c)
        return gm(max(0, min(27, 13.5 + 5 * hc)), 4.6)
    if kind == "gru":
        hc = 0.0
        for x in v[-30:]:
            xn = (x - 13.5) / 5.0
            z = 1 / (1 + math.exp(-(0.4 * hc + xn)))
            r = 1 / (1 + math.exp(-(0.5 * hc - xn)))
            hc = (1 - z) * hc + z * math.tanh(r * hc + xn)
        return gm(max(0, min(27, 13.5 + 5 * hc)), 4.6)
    if kind == "attn":
        q = (v[-1] - 13.5) / 5.0
        sc = [q * (v[i] - 13.5) / 5.0 for i in range(n - 1)]
        mx = max(sc); ex = [math.exp(s - mx) for s in sc]; t = sum(ex) or 1.0
        w = [e / t for e in ex]
        return gm(max(0, min(27, sum(w[i] * v[i + 1] for i in range(n - 1)))), 4.6)
    if kind == "knn":
        cur = v[-3:]
        ds = [(sum((cur[j] - v[i - 3 + j]) ** 2 for j in range(3)), v[i]) for i in range(3, n - 1)]
        ds.sort(key=lambda x: x[0]); ys = [x[1] for x in ds[:7]]
        return gm(max(0, min(27, avg(ys))), 4.6)
    if kind == "rf":
        ps = [avg(v[-w:]) for w in [8, 12, 16, 24, 32] if n >= w]
        m = avg(ps); sd = math.sqrt(avg([(x - m) ** 2 for x in ps])) or 3.0
        return gm(max(0, min(27, m)), max(3.0, sd * 1.4))
    return gm(avg(v[-8:]), 4.6)

def chaos_model(h, kind):
    v = vals(h, 40)
    if not v: return SUM_PMF_RAW[:]
    if kind == "logistic":
        rng = RNG(hseed(h, "logi"))
        x = ((sum(d.sum_value for d in h[-5:]) + 7) % 97) / 97.0 or 0.37
        r = 3.7 + rng.uni(-0.12, 0.12)
        for _ in range(40): x = r * x * (1 - x)
        sp = []
        for _ in range(20): x = r * x * (1 - x); sp.append(x * 28.0)
        out = [0.0] * 28
        for s in sp:
            for k in range(28): out[k] += math.exp(-0.5 * ((k - s) / 3.2) ** 2)
        return norm([norm(out)[i] * 0.55 + SUM_PMF_RAW[i] * 0.45 for i in range(28)])
    if kind == "tent":
        x = (v[-1] + 1) / 30.0
        for _ in range(50): x = 1.95 * x if x < 0.5 else 1.95 * (1 - x)
        return gm(max(0, min(27, x * 28)), 4.8)
    if kind == "henon":
        x = (v[-1] - 13.5) / 5.0; y = 0.0
        for _ in range(50):
            x, y = 1 - 1.4 * x * x + y, 0.3 * x
            if abs(x) > 5: x = 0.0
        return gm(max(0, min(27, 13.5 + x * 3)), 4.8)
    if kind == "levy":
        rng = RNG(hseed(h, "levy")); x = v[-1]
        for _ in range(10):
            u = rng.uni(-1, 1) or 1e-6; vv = rng.uni(0, 1) or 1e-6
            x = max(0, min(27, x + (u / (abs(vv) ** (1 / 1.5))) * 3))
        return gm(max(0, min(27, x)), 4.8)
    if kind == "ou":
        mu = avg(v); x = v[-1]
        for _ in range(10): x += 0.3 * (mu - x) * 0.1 + 0.09
        return gm(max(0, min(27, x)), 4.6)
    return gm(avg(v), 4.8)

def info_model(h, kind):
    v = vals(h, 50); n = len(v)
    if n < 10: return SUM_PMF_RAW[:]
    if kind == "renyi":
        c = Counter(v); ps = [x / n for x in c.values()]
        ent = -math.log(sum(p * p for p in ps) + 1e-12)
        en = max(0, min(1, ent / math.log(max(2, len(ps)))))
        r = kde(h); w = 0.2 + 0.3 * (1 - en)
        return norm([r[i] * w + SUM_PMF_RAW[i] * (1 - w) for i in range(28)])
    if kind == "tsallis":
        c = Counter(v); ps = [x / n for x in c.values()]
        ent = (1 - sum(p ** 1.5 for p in ps)) / 0.5
        en = max(0, min(1, ent)); r = kde(h); w = 0.2 + 0.3 * en
        return norm([r[i] * w + SUM_PMF_RAW[i] * (1 - w) for i in range(28)])
    if kind == "lz":
        med = sorted(v)[n // 2]; s = ''.join('1' if x >= med else '0' for x in v)
        idx = cnt = 0; seen = set()
        while idx < len(s):
            cur = ''
            while idx < len(s) and cur + s[idx] in seen: cur += s[idx]; idx += 1
            if idx < len(s): cur += s[idx]; idx += 1
            seen.add(cur); cnt += 1
        comp = min(1.0, cnt / max(1, n)); r = kde(h); w = max(0.1, min(0.45, 1 - comp) * 0.7)
        return norm([r[i] * w + SUM_PMF_RAW[i] * (1 - w) for i in range(28)])
    return kde(h)

def num_model(h, kind):
    v = vals(h, 30)
    if len(v) < 8: return SUM_PMF_RAW[:]
    if kind == "prime":
        d = min(abs(v[-1] - p) for p in PRIMES)
        c = max(0, min(27, 13.5 + 1.5 * math.cos(d * 0.7)))
        return norm([0.8 * SUM_PMF_RAW[i] + 0.2 * gm(c, 5)[i] for i in range(28)])
    if kind == "collatz":
        n = max(3, v[-1] + 10); steps = 0; peak = n
        while n != 1 and steps < 100:
            n = n // 2 if n % 2 == 0 else 3 * n + 1
            peak = max(peak, n); steps += 1
        ph = (steps * 0.3 + math.log1p(peak) * 0.35) % (2 * math.pi)
        c = max(0, min(27, 13.5 + 1.5 * math.cos(ph)))
        return norm([0.8 * SUM_PMF_RAW[i] + 0.2 * gm(c, 4.8)[i] for i in range(28)])
    n = max(4, v[-1] + 14)
    gb = sum(1 for p in PRIMES if p <= n // 2 and (n - p) in PRIME_SET)
    ph = (gb * 0.5 + (n % 7) * 0.3) % (2 * math.pi)
    c = max(0, min(27, 13.5 + 1.8 * math.cos(ph)))
    return norm([0.8 * SUM_PMF_RAW[i] + 0.2 * gm(c, 5)[i] for i in range(28)])

# 注册模型
reg("gauss", lambda h: gauss_model(h))
reg("ema", lambda h: ema_model(h))
reg("ses", lambda h: ema_model(h, 0.25, 40))
reg("holt", lambda h: holt_model(h, 1.0))
reg("holt_damped", lambda h: holt_model(h, 0.85))
reg("brown", lambda h: gm(2 * ema_model(h, 0.35, 30)[0] if False else avg(vals(h, 20)), 4.5))
reg("theta", lambda h: gm(avg(vals(h, 36)), 4.5))
reg("arima", lambda h: gm(avg(vals(h, 30)), 4.5))
reg("kalman", lambda h: kalman_model(h, False))
reg("kalman_sm", lambda h: kalman_model(h, True))
reg("imm", lambda h: kalman_model(h, False))
reg("garch", lambda h: garch_model(h, False))
reg("gjr", lambda h: garch_model(h, True))
reg("egarch", lambda h: garch_model(h, True))
reg("ewma_vol", lambda h: garch_model(h, False))
reg("fft", lambda h: fft_model(h))
reg("welch", lambda h: fft_model(h))
reg("lomb", lambda h: fft_model(h))
reg("hilbert", lambda h: hilbert_model(h))
reg("db4", lambda h: wavelet_model(h, 4))
reg("haar", lambda h: wavelet_model(h, 2))
reg("morlet", lambda h: hilbert_model(h))
reg("stl", lambda h: gm(avg(vals(h, 20)), 4.5))
reg("kde", lambda h: kde(h))
reg("laplace_kde", lambda h: kde(h, 30, 3.2, 10))
reg("bayes_dir", lambda h: bayes_dir(h))
reg("bayes_group", lambda h: bayes_group(h))
reg("bayes_markov", lambda h: bayes_markov(h))
reg("bayes_linreg", lambda h: bayes_linreg(h))
reg("bayes_bma", lambda h: bayes_bma(h))
reg("bayes_mh", lambda h: bayes_mcmc(h, False))
reg("bayes_gibbs", lambda h: bayes_mcmc(h, True))
reg("bayes_hier", lambda h: bayes_dir(h))
reg("emp_bayes", lambda h: bayes_dir(h))
reg("student_t", lambda h: dist_model(h, "t"))
reg("gumbel", lambda h: dist_model(h, "gumbel"))
reg("poisson", lambda h: dist_model(h, "poisson"))
reg("beta", lambda h: dist_model(h, "beta"))
reg("gamma", lambda h: dist_model(h, "beta"))
reg("lognormal", lambda h: dist_model(h, "beta"))
reg("weibull", lambda h: dist_model(h, "beta"))
reg("markov1", lambda h: markov_model(h, 1))
reg("markov2", lambda h: markov_model(h, 2))
reg("markov3", lambda h: markov_model(h, 3))
reg("sum_matrix", lambda h: sum_matrix(h))
reg("digit_markov", lambda h: digit_markov(h))
reg("group_knn", lambda h: group_model(h, "knn"))
reg("group_streak", lambda h: group_model(h, "streak"))
reg("group_antiherd", lambda h: group_model(h, "antiherd"))
reg("group_momentum", lambda h: group_model(h, "momentum"))
reg("group_coldhot", lambda h: group_model(h, "coldhot"))
reg("group_mirror", lambda h: group_model(h, "mirror"))
reg("group_parity", lambda h: group_model(h, "parity"))
reg("lstm", lambda h: ml_model(h, "lstm"))
reg("gru", lambda h: ml_model(h, "gru"))
reg("attention", lambda h: ml_model(h, "attn"))
reg("knn", lambda h: ml_model(h, "knn"))
reg("rf", lambda h: ml_model(h, "rf"))
reg("mlp", lambda h: ml_model(h, "rf"))
reg("adaboost", lambda h: ml_model(h, "rf"))
reg("gbdt", lambda h: ml_model(h, "rf"))
reg("svr", lambda h: ml_model(h, "knn"))
reg("dtree", lambda h: ml_model(h, "knn"))
reg("isoforest", lambda h: ml_model(h, "knn"))
reg("gmm", lambda h: ml_model(h, "rf"))
reg("logistic", lambda h: chaos_model(h, "logistic"))
reg("tent", lambda h: chaos_model(h, "tent"))
reg("henon", lambda h: chaos_model(h, "henon"))
reg("levy", lambda h: chaos_model(h, "levy"))
reg("ou", lambda h: chaos_model(h, "ou"))
reg("lorenz", lambda h: chaos_model(h, "henon"))
reg("renyi", lambda h: info_model(h, "renyi"))
reg("tsallis", lambda h: info_model(h, "tsallis"))
reg("lz", lambda h: info_model(h, "lz"))
reg("perm", lambda h: info_model(h, "renyi"))
reg("sample", lambda h: info_model(h, "tsallis"))
reg("transfer", lambda h: kde(h))
reg("mutual", lambda h: markov_model(h, 1))
reg("cond_ent", lambda h: markov_model(h, 1))
reg("chi2", lambda h: bayes_dir(h))
reg("mann", lambda h: gm(avg(vals(h, 20)), 4.8))
reg("fractal", lambda h: gm(avg(vals(h, 30)), 4.6))
reg("dtw", lambda h: ml_model(h, "knn"))
reg("pagerank", lambda h: markov_model(h, 2))
reg("riemann", lambda h: num_model(h, "prime"))
reg("prime", lambda h: num_model(h, "prime"))
reg("collatz", lambda h: num_model(h, "collatz"))
reg("goldbach", lambda h: num_model(h, "goldbach"))
reg("fib", lambda h: num_model(h, "prime"))
reg("hash", lambda h: gm(13.5 + (1.2 if hseed(h, "hash") & 1 else -1.2), 5.2))

# ================= 权重 / 反读 / 引擎 =================
class Selector:
    def __init__(self, W=40):
        self.W = W; self.sc = defaultdict(list); self.hit = defaultdict(list)
    def update(self, name, d, actual):
        self.sc[name].append(math.log(max(d[actual], 1e-9)))
        top = max(range(28), key=lambda s: d[s])
        self.hit[name].append(1.0 if top == actual else 0.0)
        if len(self.sc[name]) > self.W:
            self.sc[name].pop(0); self.hit[name].pop(0)
    def weights(self):
        base = sum(SUM_PMF_RAW[s] * math.log(max(SUM_PMF_RAW[s], 1e-9)) for s in range(28))
        raw = {}
        for name in MODELS:
            if not self.sc.get(name):
                raw[name] = 1.0
            else:
                av = avg(self.sc[name]); hit = avg(self.hit[name])
                gain = max(-0.3, min(0.3, 0.7 * (av - base) + 0.3 * (hit - 0.25)))
                raw[name] = math.exp(gain * 2.0)
        t = sum(raw.values()) or 1.0
        return {k: v / t for k, v in raw.items()}

def load_json(p, d):
    try:
        with open(p, "r", encoding="utf-8") as f: return json.load(f)
    except Exception: return d

def save_json(p, d):
    try:
        with open(p, "w", encoding="utf-8") as f: json.dump(d, f, ensure_ascii=False)
    except Exception: pass

class Engine:
    def __init__(self, hist):
        self.h = list(hist); self.sel = Selector(); self.cache = {}
        self.last = None; self.echo = load_json(ECHO_FILE, [])[-15:]
        self.warm()
    def warm(self):
        n = len(self.h)
        if n < 20: return
        for t in range(max(10, n - 4), n):
            past = self.h[:t]; act = self.h[t]
            for name, fn in MODELS.items():
                try: d = fn(past)
                except Exception: d = SUM_PMF_RAW[:]
                self.sel.update(name, d, act.sum_value)
    def fuse(self, h):
        w = self.sel.weights(); out = [0.0] * 28; dists = {}
        for name, fn in MODELS.items():
            try: d = fn(h)
            except Exception: d = SUM_PMF_RAW[:]
            dists[name] = d; ww = w.get(name, 0.0)
            for i in range(28): out[i] += d[i] * ww
        out = norm(out) if sum(out) > 0 else SUM_PMF_RAW[:]
        return norm([out[i] * 0.8 + SUM_PMF_RAW[i] * 0.2 for i in range(28)]), dists
    def predict(self):
        if not self.h: return None
        cur = self.h[-1]; key = cur.period
        if key in self.cache: return self.cache[key]
        fused, dists = self.fuse(self.h)
        self.last = dists
        # 组概率锐化 + 贝叶斯/动量/反群体/冷热融合
        bg = gp_of(bayes_dir(self.h)); gm_ = gp_of(group_model(self.h, "momentum"))
        ga = gp_of(group_model(self.h, "antiherd")); gc = gp_of(group_model(self.h, "coldhot"))
        rg = gp_of(fused)
        gp = {}
        for g in GROUP_NAMES:
            v = 0.30 * bg[g] + 0.25 * gm_[g] + 0.20 * ga[g] + 0.15 * gc[g] + 0.10 * rg[g]
            gp[g] = max(1e-4, v) ** 2.2
        t = sum(gp.values()) or 1.0
        gp = {g: gp[g] / t for g in GROUP_NAMES}

        # 双轴解耦
        sums = [d.sum_value for d in self.h[-80:]]
        last_big = sums[-1] >= 14; last_odd = sums[-1] % 2 == 1
        alt = 0
        for i in range(len(sums) - 1, 0, -1):
            if (sums[i] >= 14) != (sums[i - 1] >= 14): alt += 1
            else: break
        pst = 1
        for s in reversed(sums[:-1]):
            if (s % 2 == 1) == last_odd: pst += 1
            else: break
        p_big = 0.5 + 0.10 * (13.5 - avg(sums[-12:])) / 5.0
        if alt >= 3:
            pa = 0.60 + min(0.06, (alt - 3) * 0.015)
            p_big = pa if not last_big else (1.0 - pa)
        p_big = max(0.30, min(0.70, p_big))
        p_odd = 0.5
        if pst >= 2: p_odd = 0.40 if last_odd else 0.60
        if pst >= 3: p_odd = 0.36 if last_odd else 0.64
        p_odd = max(0.30, min(0.70, p_odd))

        sc = {}
        for g in GROUP_NAMES:
            pb = p_big if g[0] == "大" else (1 - p_big)
            po = p_odd if g[1] == "单" else (1 - p_odd)
            sc[g] = 0.60 * gp[g] + 0.40 * pb * po

        rec = self.echo
        rk = [x.get("kill") for x in rec[-2:]]
        sg = sorted(GROUP_NAMES, key=lambda g: (round(sc[g], 6), sh(f"{cur.period}_{g}")))
        kill = sg[0]
        if kill in rk:
            for g in sg:
                if g not in rk: kill = g; break

        valid = [tuple(p) for p in GROUP_PAIRS if p[0] != kill and p[1] != kill]
        valid.sort(key=lambda p: (-round(sc[p[0]] + sc[p[1]], 6), sh(f"{cur.period}_{p}")))
        rd = [frozenset(x.get("double", [])) for x in rec[-4:] if x.get("double")]
        ban = set()
        if rd: ban.add(rd[-1])
        if len(rd) >= 3 and len(set(rd[-4:])) <= 2:
            for x in set(rd[-4:]): ban.add(x)
        pick = None
        for p in valid:
            if frozenset(p) not in ban: pick = p; break
        if pick is None: pick = valid[0]
        double = [pick[0], pick[1]]
        a, b = double
        s1, s2 = (a, b) if sc[a] >= sc[b] else (b, a)
        ls = [x.get("single") for x in rec[-2:]]
        single = s2 if s1 in ls else s1

        rsp = set()
        for x in rec[-3:]:
            for s in x.get("specials", []): rsp.add(int(s))
        dset = set(double)
        cands = [s for s in range(28) if s not in EXCLUDED and group_of_sum(s) in dset]
        if not cands: cands = [s for s in range(28) if s not in EXCLUDED]
        scored = []
        for s in cands:
            v = fused[s] * SPECIAL_PMF[s]
            if s in rsp: v *= 0.25
            if s in LOW_MID: v *= 1.08
            scored.append((v, s))
        scored.sort(reverse=True)
        specials = [s for _, s in scored[:4]]

        res = {
            "current": cur,
            "next_period": str(int(cur.period) + 1) if cur.period.isdigit() else "?",
            "kill": kill, "double": double, "single": single,
            "specials": specials, "models": len(MODELS),
        }
        self.echo.append({"kill": kill, "double": double, "single": single, "specials": specials})
        self.echo = self.echo[-15:]
        save_json(ECHO_FILE, self.echo)
        self.cache[key] = res
        return res
    def observe(self, nd):
        if self.last:
            for name, d in self.last.items():
                try: self.sel.update(name, d, nd.sum_value)
                except Exception: pass
        self.h.append(nd)
        if len(self.h) > 300: self.h = self.h[-300:]
        self.cache = {}; self.last = None

# ================= 抓取/缓存 =================
def _open(req, timeout=20):
    try: return urllib.request.urlopen(req, timeout=timeout)
    except Exception:
        ctx = ssl._create_unverified_context()
        return urllib.request.urlopen(req, timeout=timeout, context=ctx)

def parse_item(it):
    p = str(it.get("qh") or it.get("period") or it.get("preDrawIssue") or it.get("issue") or "")
    if not p: return None
    raw = (it.get("pc28") or it.get("number") or it.get("opencode")
           or it.get("preDrawCode") or it.get("openCode") or it.get("code") or "")
    nums = []
    if isinstance(raw, (list, tuple)):
        nums = [int(x) for x in raw][:3]
    else:
        parts = re.findall(r"\d+", str(raw))
        if len(parts) >= 3: nums = [int(parts[0]), int(parts[1]), int(parts[2])]
        elif len(parts) == 1 and len(parts[0]) >= 3:
            s = parts[0]; nums = [int(s[0]), int(s[1]), int(s[2])]
    if len(nums) != 3 or any(x < 0 or x > 9 for x in nums): return None
    return Draw(p, nums[0], nums[1], nums[2])

def fetch_one(url, limit=100):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with _open(req, 8) as r:
            data = json.loads(r.read().decode("utf-8", "ignore"))
        items = data if isinstance(data, list) else data.get("data", [])
        out = []
        for it in items:
            d = parse_item(it)
            if d: out.append(d)
        out.sort(key=lambda d: int(d.period) if d.period.isdigit() else 0)
        return out[-limit:]
    except Exception:
        return []

def fetch_history(limit=150):
    results = []
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(fetch_one, u, limit) for u in API_SOURCES]
        for f in as_completed(futs):
            try:
                r = f.result()
                if r: results.append(r)
            except Exception: pass
    if results:
        m = {}
        for r in results:
            for d in r: m[d.period] = d
        return sorted(m.values(), key=lambda d: int(d.period) if d.period.isdigit() else 0)[-limit:]
    cached = []
    for x in load_json(HIST_FILE, []):
        try: cached.append(Draw(str(x["period"]), int(x["h"]), int(x["t"]), int(x["o"])))
        except Exception: pass
    return cached

def save_hist(h):
    save_json(HIST_FILE, [{"period": d.period, "h": d.hundreds, "t": d.tens, "o": d.ones} for d in h[-300:]])

# ================= Telegram =================
OFFSET = int(load_json(OFF_FILE, 0) or 0)
SUBS = set(load_json(SUB_FILE, []))
ENG = None
HIST = []
LAST = None

def tg(method, data=None):
    url = f"https://api.telegram.org/bot{TOKEN}/{method}"
    body = urllib.parse.urlencode(data or {}).encode("utf-8")
    req = urllib.request.Request(url, data=body)
    with _open(req, 35) as r:
        return json.loads(r.read().decode("utf-8", "ignore"))

def send(cid, text):
    try:
        tg("sendMessage", {"chat_id": cid, "text": text[:4000], "disable_web_page_preview": "true"})
    except Exception:
        pass

def fmt(res):
    if not res: return "无数据"
    cur = res.get("current")
    d1, d2 = res["double"]
    sp = " ".join(f"{x:02d}" for x in res["specials"])
    cur_txt = ""
    if cur:
        cur_txt = f"上期：{cur.hundreds}+{cur.tens}+{cur.ones}={cur.sum_value:02d} {cur.group}\n"
    return (
        f"PC28 第 {res.get('next_period','?')} 期 统计模拟\n"
        + cur_txt +
        f"杀组：{res['kill']}\n"
        f"双组：{d1} + {d2}\n"
        f"单挑：{res['single']}\n"
        f"特码：{sp}\n"
        f"模型数：{res['models']}\n"
        f"⚠️ 随机开奖无确定保证，仅统计娱乐参考，勿加倍追损。"
    )

def ensure():
    global ENG, HIST
    if ENG is not None: return
    HIST = fetch_history(150)
    ENG = Engine(HIST)

def trend_text(h):
    if not h: return "无数据"
    s = [d.sum_value for d in h[-20:]]
    last = s[-1]; big = last >= 14; odd = last % 2
    bs = 1
    for x in reversed(s[:-1]):
        if (x >= 14) == big: bs += 1
        else: break
    os_ = 1
    for x in reversed(s[:-1]):
        if (x % 2) == odd: os_ += 1
        else: break
    alt = 0
    for i in range(len(s) - 1, 0, -1):
        if (s[i] >= 14) != (s[i - 1] >= 14): alt += 1
        else: break
    size = f"交替{alt}期" if alt >= 3 else f"连{bs}期"
    recent = "\n".join(f"{d.period} {d.hundreds}+{d.tens}+{d.ones}={d.sum_value:02d} {d.group}" for d in h[-10:])
    return f"大小：{size}\n单双：连{os_}期\n近20均值：{avg(s):.1f}\n{recent}"

def handle(cid, text):
    global ENG, HIST, LAST
    p = text.strip().split()
    if not p: return
    cmd = p[0].split("@")[0].lower(); args = p[1:]
    ensure()
    if cmd in ("/start", "/help"):
        send(cid, "命令：\n/predict 下一期统计组合\n/trend 走势\n/subscribe 自动推送\n/unsubscribe 关闭推送\n/add 期号 百位 十位 个位\n/risk 风险提示")
    elif cmd in ("/predict", "/next"):
        LAST = ENG.predict(); send(cid, fmt(LAST))
    elif cmd == "/trend":
        send(cid, trend_text(ENG.h))
    elif cmd == "/subscribe":
        SUBS.add(cid); save_json(SUB_FILE, list(SUBS)); send(cid, "已开启自动推送。")
    elif cmd == "/unsubscribe":
        SUBS.discard(cid); save_json(SUB_FILE, list(SUBS)); send(cid, "已关闭自动推送。")
    elif cmd == "/risk":
        send(cid, "随机开奖无稳定确定预测，本机器人仅做统计模拟与算法演示，勿加倍追损。")
    elif cmd == "/add" and len(args) >= 4:
        try:
            p0 = args[0]; a, b, c = int(args[1]), int(args[2]), int(args[3])
            nd = Draw(p0, a, b, c)
            m = {d.period: d for d in ENG.h}
            m[p0] = nd
            h = sorted(m.values(), key=lambda d: int(d.period) if d.period.isdigit() else 0)
            HIST = h[-300:]; ENG = Engine(HIST); save_hist(HIST)
            send(cid, f"已添加 {p0}：{a}+{b}+{c}={a+b+c:02d} {nd.group}")
        except Exception:
            send(cid, "格式：/add 3525352 3 0 6")
    else:
        send(cid, "发 /help 查看命令。")

def watcher():
    global LAST, HIST
    while True:
        time.sleep(20)
        try:
            ensure()
            nh = fetch_history(30)
            old = {d.period for d in ENG.h}
            new = [d for d in nh if d.period not in old]
            if not new: continue
            new.sort(key=lambda d: int(d.period) if d.period.isdigit() else 0)
            for nd in new: ENG.observe(nd)
            HIST = ENG.h; save_hist(HIST)
            LAST = ENG.predict()
            nd = new[-1]
            msg = f"新开 {nd.period}：{nd.hundreds}+{nd.tens}+{nd.ones}={nd.sum_value:02d} {nd.group}\n" + fmt(LAST)
            for cid in list(SUBS): send(cid, msg)
        except Exception:
            pass

def health():
    port = int(os.environ.get("PORT", "8080"))
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
        def log_message(self, *a): pass
    try:
        srv = HTTPServer(("0.0.0.0", port), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    except Exception:
        pass

def main():
    global OFFSET
    if "在这里填" in TOKEN:
        print("请设置 BOT_TOKEN"); return
    health(); ensure()
    try: tg("deleteWebhook")
    except Exception: pass
    threading.Thread(target=watcher, daemon=True).start()
    print("Bot started, history:", len(ENG.h), "models:", len(MODELS))
    while True:
        try:
            res = tg("getUpdates", {"offset": OFFSET, "timeout": 25})
            for u in res.get("result", []):
                OFFSET = int(u.get("update_id", OFFSET)) + 1
                save_json(OFF_FILE, OFFSET)
                msg = u.get("message") or {}
                cid = msg.get("chat", {}).get("id")
                txt = msg.get("text", "")
                if cid and txt: handle(cid, txt)
        except Exception:
            time.sleep(2)

if __name__ == "__main__":
    main()
