# Reconstruction of Freehold Grid's mig-jpeg-grid damage kinds (the originals were
# deleted mid-session): EOI removed, cut right after the first SOS header, 16 bytes
# into the first scan, cut right after the last SOS header, 64 stray bytes before the
# first SOS, two restart markers swapped. Sources: the Material damaged set's sources.
import os, random, sys
ROOT = r"F:\cargo-targets\rj-recover-corpus"
S = os.path.join(ROOT, "material-sources"); O = os.path.join(ROOT, "grid-damaged")
os.makedirs(O, exist_ok=True)
rng = random.Random(489)
def segments(b):
    """(marker, start, header_end) for each marker segment up to entropy data."""
    out = []; i = 2
    while i + 4 <= len(b):
        if b[i] != 0xFF: i += 1; continue
        m = b[i + 1]
        if m in (0xFF, 0x00) or 0xD0 <= m <= 0xD7: i += 1; continue
        if m == 0xD9: out.append((m, i, i + 2)); break
        L = b[i + 2] << 8 | b[i + 3]; end = i + 2 + L
        out.append((m, i, end))
        if m == 0xDA:
            j = end
            while j + 1 < len(b) and not (b[j] == 0xFF and b[j + 1] not in (0x00,) and not 0xD0 <= b[j + 1] <= 0xD7): j += 1
            i = j; continue
        i = end
    return out
n = 0
for f in sorted(os.listdir(S)):
    b = open(os.path.join(S, f), "rb").read(); stem = f[:-4]
    seg = segments(b); sos = [s for s in seg if s[0] == 0xDA]
    if not sos: continue
    def w(kind, data):
        global n; open(os.path.join(O, f"{stem}-{kind}.jpg"), "wb").write(data); n += 1
    if b.endswith(b"\xff\xd9"): w("noeoi", b[:-2])
    w("sos0", b[: sos[0][2]])
    w("sos16", b[: sos[0][2] + 16])
    w("lastsos", b[: sos[-1][2]])
    w("garbage", b[: sos[0][1]] + bytes(rng.randrange(256) & 0xFE for _ in range(64)) + b[sos[0][1]:])
    rst = [i for i in range(sos[0][2], len(b) - 1) if b[i] == 0xFF and 0xD0 <= b[i + 1] <= 0xD7]
    if len(rst) >= 2:
        bb = bytearray(b); a, c = rst[0], rst[1]; bb[a + 1], bb[c + 1] = bb[c + 1], bb[a + 1]; w("rstswap", bytes(bb))
print("grid files", n)
