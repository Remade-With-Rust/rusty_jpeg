# Per-8x8-block mean absolute error (first channel) of RP_DUMP outputs against the source.
import os, sys
D = r"F:\cargo-targets\rj-recover-corpus\dump"


def rd(p):
    b = open(p, "rb").read()
    parts = b.split(b"\n", 3)
    w, h = map(int, parts[1].split())
    ch = 3 if parts[0] == b"P6" else 1
    return w, h, ch, parts[3]


for stem in sys.argv[1:]:
    w, h, ch, s = rd(os.path.join(D, stem + ".src.pnm"))
    for tag in ["new", "carry", "zune"]:
        p = os.path.join(D, f"{stem}.{tag}.pnm")
        if not os.path.exists(p):
            continue
        _, _, _, px = rd(p)
        rows = []
        for by in range(h // 8):
            row = []
            for bx in range(w // 8):
                e = sum(abs(px[((by * 8 + y) * w + bx * 8 + x) * ch] - s[((by * 8 + y) * w + bx * 8 + x) * ch])
                        for y in range(8) for x in range(8))
                row.append(e // 64)
            rows.append(row)
        print(stem, tag, rows if len(rows) <= 8 else rows[-4:])
