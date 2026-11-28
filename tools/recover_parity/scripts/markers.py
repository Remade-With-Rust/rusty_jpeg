import sys
for p in sys.argv[1:]:
    b = open(p, "rb").read(); i = 2; out = []
    while i + 1 < len(b):
        if b[i] == 0xFF and b[i+1] not in (0, 0xFF):
            m = b[i+1]
            if 0xD0 <= m <= 0xD7 or m in (0xD8, 0xD9, 0x01):
                out.append(f"{m:02X}@{i}"); i += 2; continue
            L = b[i+2] << 8 | b[i+3] if i + 3 < len(b) else -1
            extra = ""
            if m == 0xDA: extra = "[" + b[i+4:i+2+L].hex() + "]"
            if m in (0xC0,0xC1,0xC2,0xC3,0xC5,0xC9): extra = "[" + b[i+4:i+2+L].hex() + "]"
            out.append(f"{m:02X}@{i}L{L}{extra}")
            i += 2 + (L if m != 0xDA else L)
            if m != 0xDA and L > 0: continue
            continue
        i += 1
    import os; print(os.path.basename(p), len(b), " ".join(out[:40]), "..." if len(out) > 40 else "")
