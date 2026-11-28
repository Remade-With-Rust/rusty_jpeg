# Tables for the PR from par-<set>.tsv (recover_parity run inside WSL, with libjpeg-turbo
# 2.1.5 djpeg outputs as the PNM directory) and lj-<set>.tsv (djpeg exit code + warnings).
import csv, os, re, sys, collections, statistics
R = r"F:\cargo-targets\rj-recover-corpus"
LJMAP = [
    ("Premature end of JPEG file", "Truncated"),
    ("premature end of data segment", "SegmentEndedEarly"),
    ("bad Huffman code", "BadHuffmanCode"),
    ("extraneous bytes before marker", "ExtraneousBytes"),
    ("instead of RST", "RestartMarkerMismatch"),
    ("Invalid SOS parameters for sequential JPEG", "InvalidScanParameters"),
    ("bad arithmetic code", "BadArithmeticCode"),
]
OURS_ONLY = {"InvalidCoefficient", "UnknownMarker", "MissingScan", "DefaultHuffmanTable"}


def load(set_):
    rows = list(csv.DictReader(open(os.path.join(R, f"par-{set_}.tsv")), delimiter="\t"))
    lj = {}
    for line in open(os.path.join(R, f"lj-{set_}.tsv")):
        s, rc, err = (line.rstrip("\n").split("\t") + ["", ""])[:3]
        kinds = set()
        for msg in err.split("|"):
            for pat, k in LJMAP:
                if pat in msg:
                    kinds.add(k)
        lj[s] = (int(rc), kinds, err)
    return rows, lj


def klass(set_, name):
    k = name.split("-", 1)[1].rsplit(".", 1)[0]
    return re.sub(r"\d+$", "", k) if set_ == "mat" else k


def db(v):
    if v in ("-", "shape", ""):
        return None
    return 99.0 if v == "inf" else float(v)


def ok(st):
    return st.startswith("OK")


out = []
for set_ in ("mat", "grid"):
    rows, lj = load(set_)
    out.append(f"\n## {set_}: opens per damage kind (recover mode)\n")
    out.append("| kind | files | 0.5.0 | this branch | strict (branch) | zune-jpeg 0.5.15 | libjpeg-turbo 2.1.5 | zune opens, branch refuses |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    by = collections.defaultdict(list)
    for r in rows:
        by[klass(set_, r["file"])].append(r)
    tot = collections.Counter()
    for k in sorted(by):
        rs = by[k]
        stem = lambda r: r["file"].rsplit(".", 1)[0]
        c = dict(files=len(rs), base=sum(ok(r["base"]) for r in rs), new=sum(ok(r["new"]) for r in rs),
                 strict=sum(ok(r["strict"]) for r in rs), zune=sum(r["zune"] == "OK" for r in rs),
                 lj=sum(lj[stem(r)][0] != 1 for r in rs),
                 gap=sum(r["zune"] == "OK" and not ok(r["new"]) for r in rs))
        tot.update(c)
        out.append(f"| {k} | {c['files']} | {c['base']} | {c['new']} | {c['strict']} | {c['zune']} | {c['lj']} | {c['gap']} |")
    out.append(f"| **all** | {tot['files']} | {tot['base']} | {tot['new']} | {tot['strict']} | {tot['zune']} | {tot['lj']} | {tot['gap']} |")

    # warning agreement where both open
    out.append(f"\n## {set_}: warning agreement with libjpeg-turbo (files both open)\n")
    agree = total = 0
    conf = collections.Counter()
    for r in rows:
        s = r["file"].rsplit(".", 1)[0]
        rc, kinds, err = lj[s]
        if rc == 1 or not ok(r["new"]):
            continue
        ours = set(w for w in r["new_warn"].split(",") if w)
        total += 1
        cmp_ours = ours - OURS_ONLY
        if cmp_ours == kinds:
            agree += 1
        for k in kinds - cmp_ours:
            conf[("libjpeg only", k)] += 1
        for k in cmp_ours - kinds:
            conf[("ours only", k)] += 1
        for k in ours & OURS_ONLY:
            conf[("ours only (no libjpeg equivalent)", k)] += 1
    out.append(f"exact agreement on libjpeg-turbo's warning kinds: **{agree} / {total}**\n")
    out.append("| side | kind | files |")
    out.append("|---|---|---:|")
    for (side, k), n in sorted(conf.items()):
        out.append(f"| {side} | {k} | {n} |")

    # concealment
    out.append(f"\n## {set_}: PSNR against the undamaged source (8-bit samples), files every decoder opens\n")
    cols = [("new_db", "branch, Grey (= 0.5.0 fill)"), ("carry_db", "branch, CarryDc"), ("zune_db", "zune-jpeg"), ("lj_db", "libjpeg-turbo")]
    groups = collections.defaultdict(list)
    for r in rows:
        vals = [db(r[c]) for c, _ in cols]
        if None in vals:
            continue
        g = "cut" if "cut" in r["file"] or "sos" in r["file"] else "flip/other"
        if set_ == "grid":
            g = klass(set_, r["file"])
        if all(v >= 99 for v in vals):
            continue  # undamaged output everywhere: no concealment involved
        groups[g].append(vals)
    out.append("| files | n | " + " | ".join(n for _, n in cols) + " | CarryDc > Grey by 1 dB | CarryDc < Grey by 1 dB | CarryDc >= zune - 1 dB |")
    out.append("|---|---:|" + "---:|" * len(cols) + "---:|---:|---:|")
    for g, vs in sorted(groups.items()):
        means = [statistics.mean(v[i] for v in vs) for i in range(len(cols))]
        better = sum(v[1] > v[0] + 1 for v in vs)
        worse = sum(v[1] < v[0] - 1 for v in vs)
        nearz = sum(v[1] >= v[2] - 1 for v in vs)
        out.append(f"| {g} | {len(vs)} | " + " | ".join(f"{m:.2f}" for m in means) + f" | {better} | {worse} | {nearz} |")
    # Grey vs libjpeg pixel parity proxy: equal PSNR
    eq = sum(1 for r in rows if db(r["new_db"]) is not None and db(r["lj_db"]) is not None and abs(db(r["new_db"]) - db(r["lj_db"])) < 0.01)
    both = sum(1 for r in rows if db(r["new_db"]) is not None and db(r["lj_db"]) is not None)
    out.append(f"\nGrey fill PSNR equal to libjpeg-turbo's (within 0.01 dB): {eq} / {both}")
print("\n".join(out))
