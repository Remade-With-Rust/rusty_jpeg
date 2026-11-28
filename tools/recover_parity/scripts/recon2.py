# Rebuild Freehold Material's mig-jpeg-damaged set (make_corpus.py, seed 20261125) after
# the originals were deleted mid-session: base sources from material3-tools\jpeg.txt,
# the 37 "extra" sources un-flipped from surviving damaged copies using the replayed RNG.
import os, random, sys, collections, copy
ROOT = r"F:\cargo-targets\rj-recover-corpus"
D = os.path.join(ROOT, "mig-jpeg-damaged")
base = [l.strip() for l in open(r"C:\freehold-build\material3-tools\jpeg.txt") if l.strip()]
base = [p for p in base if os.path.exists(p)]
rng = random.Random(20261125)
sample = rng.sample(base, 60)
surv = collections.defaultdict(dict)
for f in os.listdir(D):
    i, k = f[:-4].split("-")
    surv[int(i)][k] = open(os.path.join(D, f), "rb").read()

def flips(r, L):
    out = []
    for k in range(6):
        pos = r.randrange(2, L) if k >= 2 else r.randrange(2, min(L, 600))
        bit = r.randrange(8)
        out.append((pos, bit))
    return out

def recover(i, L, r):
    """Given RNG state r (consumed) and length L, rebuild source bytes from survivors or None."""
    fl = flips(r, L)
    cands = []
    for k, (pos, bit) in enumerate(fl):
        v = surv[i].get(f"flip{k}")
        if v is not None:
            if len(v) != L: return None, fl
            bb = bytearray(v); bb[pos] ^= 1 << bit; cands.append(bytes(bb))
    if not cands: return None, fl
    if any(c != cands[0] for c in cands): return None, fl
    src = cands[0]
    for k, v in surv[i].items():
        if k.startswith("cut") and src[: L * int(k[3:]) // 100] != v: return None, fl
    return src, fl

sources = []
for i, p in enumerate(sample):
    b = open(p, "rb").read()
    assert len(b) >= 64
    fl = flips(rng, len(b))
    for k, (pos, bit) in enumerate(fl):
        v = surv[i].get(f"flip{k}")
        if v is not None:
            bb = bytearray(b); bb[pos] ^= 1 << bit
            assert bytes(bb) == v, (i, k)
    sources.append((p, b))
print("base flips verified")
i = 60
while i < 97:
    Ls = {len(v) for k, v in surv[i].items() if k.startswith("flip")}
    if len(Ls) == 1:
        L = Ls.pop(); r = copy.deepcopy(rng)
        src, fl = recover(i, L, r)
        assert src is not None, i
        rng = r; sources.append((f"extra{i}", src)); i += 1; continue
    # no flip survivor: brute-force L, accept when the next index recovers consistently
    found = []
    lo = 64
    cuts = {int(k[3:]): len(v) for k, v in surv[i].items() if k.startswith("cut")}
    for L in range(lo, 20_000_000):
        if any(L * p // 100 != n for p, n in cuts.items()): continue
        r = copy.deepcopy(rng); flips(r, L)
        Ln = {len(v) for k, v in surv[i + 1].items() if k.startswith("flip")}
        r2 = copy.deepcopy(r)
        src, _ = recover(i + 1, Ln.pop(), r2) if Ln else (None, None)
        if src is not None:
            found.append(L)
            if len(found) > 3: break
        if L % 1_000_000 == 0: print("..", L, found, flush=True)
    print("idx", i, "candidate lengths", found[:5], "(source unrecoverable; state taken from the first)")
    flips(rng, found[0]); sources.append((f"extra{i}:L={found[0]}", None)); i += 1
import pickle
pickle.dump(sources, open(os.path.join(ROOT, "sources.pkl"), "wb"))
# regenerate the set and check against every survivor
out = os.path.join(ROOT, "material-damaged"); os.makedirs(out, exist_ok=True)
rng = random.Random(20261125); rng.sample(base, 60)
made = same = 0
for i, (p, b) in enumerate(sources):
    if b is None:
        flips(rng, int(p.split("L=")[1])); continue
    for pct in (10, 25, 40, 55, 70, 85, 95, 99):
        d = f"{i:03d}-cut{pct}"; v = b[: len(b) * pct // 100]
        open(os.path.join(out, d + ".jpg"), "wb").write(v); made += 1
        if d.split("-")[1] in surv[i]: assert surv[i][d.split("-")[1]] == v; same += 1
    for k in range(6):
        bb = bytearray(b)
        pos = rng.randrange(2, len(bb)) if k >= 2 else rng.randrange(2, min(len(bb), 600))
        bb[pos] ^= 1 << rng.randrange(8)
        d = f"{i:03d}-flip{k}"
        open(os.path.join(out, d + ".jpg"), "wb").write(bb); made += 1
        if f"flip{k}" in surv[i]: assert surv[i][f"flip{k}"] == bytes(bb); same += 1
srcdir = os.path.join(ROOT, "material-sources"); os.makedirs(srcdir, exist_ok=True)
for i, (p, b) in enumerate(sources):
    if b is not None: open(os.path.join(srcdir, f"{i:03d}.jpg"), "wb").write(b)
print("made", made, "verified-identical-to-survivors", same, "survivors", sum(len(v) for v in surv.values()))
