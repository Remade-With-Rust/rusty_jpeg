# Clean-file gate corpus: libjpeg-turbo (via Pillow) encodes of a few real pictures in
# many configurations, standing in for the cjpeg variants (WSL was unavailable).
import os, sys
from PIL import Image
R = r"F:\cargo-targets\rj-recover-corpus"
out = os.path.join(R, "variants"); os.makedirs(out, exist_ok=True)
srcs = sorted(os.path.join(R, "src", "filmcraft", "big", f) for f in os.listdir(os.path.join(R, "src", "filmcraft", "big")))[:5]
srcs += [os.path.join(R, "src", "photocraft", "pictures-generated", "by-upstream", f)
         for f in sorted(os.listdir(os.path.join(R, "src", "photocraft", "pictures-generated", "by-upstream")))[:200:40]]
n = 0
for si, sp in enumerate(srcs):
    im = Image.open(sp); im.load(); im = im.convert("RGB")
    if im.width > 1600: im = im.resize((im.width // 2, im.height // 2))
    odd = im.crop((0, 0, max(1, im.width - 7), max(1, im.height - 3)))
    for q in (5, 25, 50, 75, 90, 100):
        for sub, sn in ((0, "444"), (1, "422"), (2, "420")):
            for mode in ("base", "prog", "opt", "rst"):
                kw = dict(quality=q, subsampling=sub)
                if mode == "prog": kw["progressive"] = True
                if mode == "opt": kw["optimize"] = True
                if mode == "rst": kw["restart_marker_blocks"] = 7
                img = odd if (q + sub) % 2 else im
                try:
                    img.save(os.path.join(out, f"v{si:02d}-q{q}-{sn}-{mode}.jpg"), "JPEG", **kw); n += 1
                except TypeError as e:
                    print("skip", mode, e); break
        im.convert("L").save(os.path.join(out, f"v{si:02d}-q{q}-grey.jpg"), "JPEG", quality=q); n += 1
        im.convert("L").save(os.path.join(out, f"v{si:02d}-q{q}-grey-prog.jpg"), "JPEG", quality=q, progressive=True); n += 1
        im.convert("CMYK").save(os.path.join(out, f"v{si:02d}-q{q}-cmyk.jpg"), "JPEG", quality=q); n += 1
print("variants", n)
with open(os.path.join(R, "list-clean.tsv"), "w", newline="\n") as o:
    for root, _, fs in os.walk(os.path.join(R, "src")):
        for f in sorted(fs):
            if f.lower().endswith((".jpg", ".jpeg")): o.write(f"clean\t{os.path.join(root, f)}\t\n")
    for f in sorted(os.listdir(out)): o.write(f"variant\t{os.path.join(out, f)}\t\n")
    for root, _, fs in os.walk(r"F:\coding\rusty_jpeg_work\wt-recover\tests\fixtures"):
        for f in sorted(fs):
            if f.lower().endswith((".jpg", ".jpeg")): o.write(f"repo\t{os.path.join(root, f)}\t\n")
