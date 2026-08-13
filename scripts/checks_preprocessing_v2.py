# Regression tests for the V2 preprocessing geometry.
#
# These exist because of DEF-1: in V1 the model was evaluated on a 512 centre crop while
# every attribution used a 224 centre crop, and nothing in the repository would have caught
# it. Every test below is a guard against that class of mistake recurring.
#
# The alignment test is the important one. "The overlay looks right" is not evidence, so
# alignment is proved by shifting the mask and showing that agreement with the image edges
# is maximal at zero shift.
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/checks_preprocessing_v2.py

import ast
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from scipy.ndimage import sobel

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_v2 import load_splits
from model import create_model
from preprocess_v2 import CROP, MEAN, STD, crop_left, denormalize, load_image, load_mask, resized_size

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs/v2"
FIG = ROOT / "outputs/figures/v2_preprocessing"

# Files that belong to the V2 pipeline. None of them may reach V1 preprocessing.
# This checker is deliberately excluded: it imports V1 on purpose, to prove that the two
# geometries genuinely differ and that the guard below is therefore meaningful.
V2_FILES = ["scripts/preprocess_v2.py", "scripts/data_v2.py", "scripts/train_v2.py",
            "scripts/validate_v2.py", "scripts/shortcut_probe_v2.py", "scripts/checks_v2.py"]

# Cityscapes ids 0-6 are void (unlabeled, ego vehicle, rectification border, out of roi,
# static, dynamic, ground). 7+ are the semantic classes.
VOID_MAX_ID = 6

ok = True
report = {}


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    return bool(cond)


def cityscapes_mask(img_path):
    return (ROOT / "gtFine_trainvaltest/gtFine" / img_path.parent.parent.name /
            img_path.parent.name /
            (img_path.stem.replace("_leftImg8bit", "") + "_gtFine_labelIds.png"))


def gta_mask(img_path):
    return ROOT / "labels" / img_path.name


splits = load_splits()
real = [p for p, l in splits["test"] if l == 0]
synth = [p for p, l in splits["test"] if l == 1]

# ---------------------------------------------------------------- 1
print("1. native -> resized -> crop geometry, computed from the images themselves")
geom = {}
for tag, paths, exp in [("Cityscapes", real, (2048, 1024, 448, 224, 112)),
                        ("GTA5", synth, (1914, 1052, 407, 224, 92))]:
    sizes = {Image.open(p).size for p in paths}
    check(f"{tag}: all {len(paths)} test images share one native size", len(sizes) == 1,
          str(sizes))
    w, h = sizes.pop()
    nw, nh = resized_size(w, h)
    left = crop_left(nw)
    geom[tag] = {"native": [w, h], "resized": [nw, nh], "crop_left": left,
                 "crop_box": [left, 0, left + CROP, CROP],
                 "width_coverage": CROP / nw, "downsample": h / CROP}
    check(f"{tag}: native {w}x{h}", (w, h) == exp[:2])
    check(f"{tag}: resized {nw}x{nh}", (nw, nh) == exp[2:4])
    check(f"{tag}: centre crop_left = {left}", left == exp[4])
    check(f"{tag}: crop box inside the resized image", 0 <= left and left + CROP <= nw)
    check(f"{tag}: crop uses the full height", nh == CROP)
    print(f"         -> covers {CROP/nw*100:.0f}% of width, 100% of height, "
          f"downsample {h/CROP:.2f}x")
report["geometry"] = geom

# ---------------------------------------------------------------- 2
print("\n2. final tensor, determinism, normalization")
for tag, p in [("real", real[0]), ("synth", synth[0])]:
    t = load_image(p)
    check(f"{tag}: shape (3,224,224)", tuple(t.shape) == (3, CROP, CROP), str(tuple(t.shape)))
    check(f"{tag}: dtype float32", t.dtype == torch.float32, str(t.dtype))
    check(f"{tag}: finite", bool(torch.isfinite(t).all()))
    check(f"{tag}: deterministic over 3 calls",
          all(torch.equal(t, load_image(p)) for _ in range(3)))
    # de-normalising must land back in [0,1]; this catches a wrong MEAN/STD pairing
    d = denormalize(t)
    check(f"{tag}: denormalize -> [0,1]", float(d.min()) >= 0 and float(d.max()) <= 1,
          f"[{float(d.min()):.3f}, {float(d.max()):.3f}]")
    # and the normalization must be the ImageNet one, applied per channel
    raw = TF.to_tensor(Image.fromarray((d.permute(1, 2, 0).numpy() * 255).astype(np.uint8)))
    expect = TF.normalize(raw, list(MEAN), list(STD))
    check(f"{tag}: values match ImageNet normalization of the de-normalised image",
          float((t - expect).abs().max()) < 2e-2, f"max diff {float((t-expect).abs().max()):.4f}")
check("MEAN/STD unchanged from V1", MEAN == (0.485, 0.456, 0.406) and STD == (0.229, 0.224, 0.225))

# ---------------------------------------------------------------- 3
print("\n3. mask geometry: same crop box, nearest neighbour, no invented labels")
VALID = set(range(0, 34))
for tag, paths, maskfn in [("Cityscapes", real[:5], cityscapes_mask),
                           ("GTA5", synth[:5], gta_mask)]:
    for p in paths[:2]:
        mp = maskfn(p)
        m = np.array(load_mask(mp))
        raw_ids = set(np.unique(np.array(Image.open(mp))).tolist())
        check(f"{tag} {p.name[:26]}: mask 224x224", m.shape == (CROP, CROP), str(m.shape))
        check(f"{tag} {p.name[:26]}: only ids present in the source mask",
              set(np.unique(m).tolist()) <= raw_ids)
        check(f"{tag} {p.name[:26]}: all ids valid (0-33)",
              set(np.unique(m).tolist()) <= VALID,
              f"ids={sorted(np.unique(m).tolist())[:12]}")
        # independent recomputation of the geometry
        w, h = Image.open(mp).size
        nw, _ = resized_size(w, h)
        l = crop_left(nw)
        ref = np.array(Image.open(mp).resize((nw, CROP), Image.NEAREST)
                       .crop((l, 0, l + CROP, CROP)))
        check(f"{tag} {p.name[:26]}: geometry identical to independent recomputation",
              np.array_equal(m, ref))
    # image and mask must agree on the crop box
    p = paths[0]
    check(f"{tag}: image and mask resize to the same width",
          resized_size(*Image.open(p).size)[0] == resized_size(*Image.open(maskfn(p)).size)[0])

# ---------------------------------------------------------------- 4
print("\n4. RGB / mask alignment — proved by shifting, not by eye")
# A correctly aligned mask puts its class boundaries on the image's edges. Shifting the mask
# should make that agreement worse. If the peak is not at shift 0, geometry is wrong.
def edge_map(t):
    g = denormalize(t).permute(1, 2, 0).numpy()
    g = 0.299 * g[..., 0] + 0.587 * g[..., 1] + 0.114 * g[..., 2]
    return np.hypot(sobel(g, 0), sobel(g, 1))


def boundary(m):
    b = np.zeros_like(m, dtype=bool)
    b[:-1, :] |= m[:-1, :] != m[1:, :]
    b[:, :-1] |= m[:, :-1] != m[:, 1:]
    return b


SHIFTS = [-12, -8, -4, -2, 0, 2, 4, 8, 12]
PAD = max(abs(s) for s in SHIFTS)


def annotated(mask_path):
    """A mask is usable only if it actually contains semantic classes.

    Cityscapes withholds test-split annotations: those gtFine files are 100% void.
    Measured over 40 masks per split: train 10.4% void / 12.3 classes,
    val 13.8% / 13.1, test 100.0% / 0.0. Discovered when the alignment test failed on
    berlin_000210_000019 (a test-split image) - the failure was the dataset, not the code.
    """
    a = np.array(Image.open(mask_path))
    return float((a <= VOID_MAX_ID).mean()) < 0.5


align = {}
for tag, pool, maskfn in [("Cityscapes", real, cityscapes_mask),
                          ("GTA5", synth, gta_mask)]:
    paths = [p for p in pool if annotated(maskfn(p))][:6]
    check(f"{tag}: found {len(paths)} annotated images to test alignment on", len(paths) == 6)
    peaks_x, peaks_y, curves = [], [], []
    for p in paths:
        e = edge_map(load_image(p))
        m = np.array(load_mask(maskfn(p)))

        def agree(shift, axis):
            # np.roll wraps, which manufactures a false boundary band at the seam.
            # Blank the padded border so the comparison is over real content only.
            b = boundary(np.roll(m, shift, axis=axis))
            b[:PAD] = b[-PAD:] = False
            b[:, :PAD] = b[:, -PAD:] = False
            return float(e[b].mean()) if b.any() else 0.0

        sx = [agree(s, 1) for s in SHIFTS]
        sy = [agree(s, 0) for s in SHIFTS]
        peaks_x.append(SHIFTS[int(np.argmax(sx))])
        peaks_y.append(SHIFTS[int(np.argmax(sy))])
        curves.append(sx)
    align[tag] = {"images": [p.name for p in paths],
                  "peak_shift_x": peaks_x, "peak_shift_y": peaks_y,
                  "mean_curve_x": np.mean(curves, axis=0).tolist(), "shifts": SHIFTS}
    check(f"{tag}: horizontal edge agreement peaks at shift 0 for all {len(paths)} images",
          all(v == 0 for v in peaks_x), f"peaks={peaks_x}")
    check(f"{tag}: vertical edge agreement peaks at shift 0 for all {len(paths)} images",
          all(v == 0 for v in peaks_y), f"peaks={peaks_y}")
report["alignment"] = align

# Permanent guard so the semantic phase cannot silently use unlabelled images.
print("\n4b. Cityscapes annotation availability by official split")
avail = {}
for split in ["train", "val", "test"]:
    ms = sorted((ROOT / f"gtFine_trainvaltest/gtFine/{split}").rglob("*_labelIds.png"))[:40]
    frac = float(np.mean([annotated(m) for m in ms]))
    avail[split] = frac
    print(f"  {split:5s}: {frac*100:5.1f}% of sampled masks carry semantic classes")
check("train split is annotated", avail["train"] > 0.95)
check("val split is annotated", avail["val"] > 0.95)
check("test split is NOT annotated (dataset withholds it) - semantic sample must exclude it",
      avail["test"] == 0.0)
report["cityscapes_annotation_available"] = avail

# ---------------------------------------------------------------- 5
print("\n5. guard: no V2 file may reach V1 preprocessing")
for f in V2_FILES:
    src = (ROOT / f).read_text()
    tree = ast.parse(src)
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and "utils.preprocessing" in node.module:
            bad.append(node.module)
        if isinstance(node, ast.Import):
            bad += [a.name for a in node.names if "utils.preprocessing" in a.name]
    check(f"{f}: does not import utils.preprocessing", not bad, str(bad))
# and the two modules must actually differ, or the guard would be meaningless
sys.path.insert(0, str(ROOT))
import utils.preprocessing as v1
p = real[0]
check("V1 and V2 geometry genuinely differ (guard is meaningful)",
      not torch.equal(v1.load_image(str(p)), load_image(p)),
      f"max abs diff {float((v1.load_image(str(p))-load_image(p)).abs().max()):.3f}")

# ---------------------------------------------------------------- 6
print("\n6. the tensor that actually reaches the V2 classifier")
ck = torch.load(OUT / "best_model_v2.pt", map_location="cpu", weights_only=False)
model = create_model(backbone="resnet18", pretrained=False, hidden_dim=512, dropout_rate=0.3)
model.load_state_dict(ck["model_state_dict"])
model.eval()

seen = {}
h = model.backbone.conv1.register_forward_pre_hook(
    lambda m, inp: seen.update({"x": inp[0].detach().clone()}))
import csv
rows = list(csv.DictReader(open(OUT / "per_sample_test.csv")))
sel = [rows[0], rows[1], rows[100], rows[101]]
xs = torch.stack([load_image(r["path"]) for r in sel])
with torch.no_grad():
    got = model(xs).squeeze(1)
h.remove()

check("tensor entering conv1 has shape (N,3,224,224)",
      tuple(seen["x"].shape) == (4, 3, CROP, CROP), str(tuple(seen["x"].shape)))
check("tensor entering conv1 is exactly what load_image produced",
      torch.equal(seen["x"], xs))
check("no NaN/Inf reaches the model", bool(torch.isfinite(seen["x"]).all()))
mx = max(abs(float(r["logit"]) - float(g)) for r, g in zip(sel, got))
check("V2 preprocessing reproduces the stored per-sample logits", mx < 1e-2,
      f"max abs diff {mx:.2e}")
report["tensor_check"] = {"max_logit_diff_vs_stored": mx,
                          "shape": list(seen["x"].shape)}

# ---------------------------------------------------------------- 7
print("\n7. visual alignment figure (for inspection, not as evidence)")
FIG.mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(3, 4, figsize=(14, 9))
for col, (tag, paths, maskfn) in enumerate(
        [("Cityscapes (real)", align["Cityscapes"]["images"][:3], cityscapes_mask),
         ("GTA5 (synthetic)", align["GTA5"]["images"][:3], gta_mask)]):
    paths = [p for p in (real if col == 0 else synth) if p.name in paths]
    for r_i, p in enumerate(paths):
        rgb = denormalize(load_image(p)).permute(1, 2, 0).numpy()
        m = np.array(load_mask(maskfn(p)))
        a = axes[r_i][col * 2]; b = axes[r_i][col * 2 + 1]
        a.imshow(rgb); a.set_title(f"{tag}\n{p.name[:24]}", fontsize=7)
        b.imshow(rgb)
        b.imshow(np.ma.masked_where(~boundary(m), boundary(m)), cmap="autumn", alpha=0.9)
        b.set_title("mask class boundaries on image", fontsize=7)
        for ax in (a, b):
            ax.set_xticks([]); ax.set_yticks([])
plt.suptitle("V2 preprocessing: image and label-mask alignment (224x224, resize short side then centre crop)",
             fontsize=10)
plt.tight_layout()
plt.savefig(FIG / "preprocessing_alignment.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  saved -> {FIG/'preprocessing_alignment.png'}")

report["all_passed"] = bool(ok)
json.dump(report, open(OUT / "preprocessing_checks_v2.json", "w"), indent=2)
print(f"  saved -> {OUT/'preprocessing_checks_v2.json'}")

print("\n" + ("ALL PREPROCESSING CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
sys.exit(0 if ok else 1)
