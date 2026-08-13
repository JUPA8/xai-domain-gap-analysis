# Pre-training checks for the corrected pipeline.
#
# These run before train_v2.py and must all pass. Each one targets a defect that was
# actually found in the v1 run (CLASSIFIER_AUDIT.md), so they are regression tests,
# not decoration.
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/checks_v2.py

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_v2 import DomainData, load_splits
from model import create_model
from preprocess_v2 import CROP, MEAN, STD, crop_left, load_image, load_mask, resized_size

ROOT = Path(__file__).resolve().parent.parent
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))


print("1. preprocessing geometry")
for name, (w, h), exp_w in [("Cityscapes", (2048, 1024), 448), ("GTA5", (1914, 1052), 407)]:
    nw, nh = resized_size(w, h)
    check(f"{name} resize {w}x{h} -> {nw}x{nh}", (nw, nh) == (exp_w, CROP))
    check(f"{name} centre crop inside bounds", 0 <= crop_left(nw) <= nw - CROP,
          f"left={crop_left(nw)}")

splits = load_splits()
cs_img = [p for p, l in splits["train"] if l == 0][0]
gta_img = [p for p, l in splits["train"] if l == 1][0]
for tag, p in [("real", cs_img), ("synth", gta_img)]:
    t = load_image(p)
    check(f"{tag} tensor shape", tuple(t.shape) == (3, CROP, CROP), str(tuple(t.shape)))
    check(f"{tag} deterministic in eval mode", torch.equal(t, load_image(p)))

print("\n2. image / mask alignment (semantic analysis depends on this)")
mp = ROOT / "gtFine_trainvaltest/gtFine/train" / cs_img.parent.name / (
    cs_img.stem.replace("_leftImg8bit", "") + "_gtFine_labelIds.png")
mask = np.array(load_mask(mp))
check("mask shape matches image", mask.shape == (CROP, CROP), str(mask.shape))
check("mask holds only valid Cityscapes label ids", set(np.unique(mask)) <= set(range(-1, 34)),
      f"ids={sorted(np.unique(mask).tolist())}")
raw_ids = set(np.unique(np.array(Image.open(mp))).tolist())
check("nearest resampling invented no new ids", set(np.unique(mask).tolist()) <= raw_ids)
# The mask must use exactly the geometry load_image uses, or attributions land on the
# wrong classes. Compare against an independently computed crop box.
w, h = Image.open(mp).size
nw, _ = resized_size(w, h)
ref = np.array(Image.open(mp).resize((nw, CROP), Image.NEAREST).crop(
    (crop_left(nw), 0, crop_left(nw) + CROP, CROP)))
check("mask geometry identical to image geometry", np.array_equal(mask, ref))

print("\n3. split integrity")
names = {s: [p.name for p, _ in v] for s, v in splits.items()}
alln = names["train"] + names["val"] + names["test"]
check("no duplicates within or across splits", len(alln) == len(set(alln)),
      f"{len(alln)} entries, {len(set(alln))} unique")
check("sizes 1600/200/200", [len(v) for v in splits.values()] == [1600, 200, 200])
for s, v in splits.items():
    n1 = sum(l for _, l in v)
    check(f"{s} balanced 50/50", n1 * 2 == len(v), f"synth={n1}/{len(v)}")
check("every path resolves to an existing local file",
      all(p.exists() for v in splits.values() for p, _ in v))

print("\n4. label convention (0 = Cityscapes real, 1 = GTA5 synthetic)")
bad = [(p, l) for v in splits.values() for p, l in v
       if (l == 1) != (p.parent.name == "images")]
check("label matches the directory the file came from", not bad, f"{len(bad)} mismatches")

print("\n5. model output dimensions")
model = create_model(backbone="resnet18", pretrained=False, hidden_dim=512, dropout_rate=0.3)
model.eval()
with torch.no_grad():
    out = model(torch.zeros(4, 3, CROP, CROP))
check("forward gives one logit per image", tuple(out.shape) == (4, 1), str(tuple(out.shape)))
check("squeeze(1) is safe for a batch of 1",
      tuple(model(torch.zeros(1, 3, CROP, CROP)).squeeze(1).shape) == (1,))

print("\n6. learning-rate schedule actually applied (this is DEF-2)")
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

p = [torch.nn.Parameter(torch.zeros(1))], [torch.nn.Parameter(torch.zeros(1))]
opt = AdamW([{"params": p[0], "lr": 1e-5}, {"params": p[1], "lr": 1e-4}], weight_decay=1e-4)
sched = CosineAnnealingLR(opt, T_max=30, eta_min=1e-6)
lrs = []
for _ in range(30):
    lrs.append(opt.param_groups[1]["lr"])
    sched.step()
check("epoch-1 head LR is the configured 1e-4", abs(lrs[0] - 1e-4) < 1e-12, f"{lrs[0]:.3e}")
check("LR never collapses to zero", min(lrs) > 1e-6 * 0.99, f"min={min(lrs):.3e}")
check("LR decreases monotonically", all(a >= b for a, b in zip(lrs, lrs[1:])))
# Cosine hits eta_min at t = T_max, which is one step past the last epoch, so the
# last epoch legitimately runs slightly above eta_min. What matters is that the LR
# is fully annealed by the end.
check("LR annealed to <2% of its initial value", lrs[-1] < 0.02 * lrs[0],
      f"{lrs[-1]:.3e} = {lrs[-1]/lrs[0]*100:.2f}% of initial")

print("\n7. reproducibility of augmentation")
d1 = DomainData(splits["train"][:4], train=True, seed=42)
d2 = DomainData(splits["train"][:4], train=True, seed=42)
d1.set_epoch(3); d2.set_epoch(3)
check("same seed+epoch+index gives identical samples",
      all(torch.equal(d1[i]["image"], d2[i]["image"]) for i in range(4)))
d2.set_epoch(4)
check("a different epoch gives different augmentation",
      any(not torch.equal(d1[i]["image"], d2[i]["image"]) for i in range(4)))

print("\n8. normalization")
x = load_image(cs_img)
check("ImageNet constants unchanged from v1", MEAN == (0.485, 0.456, 0.406) and STD == (0.229, 0.224, 0.225))
check("normalized values in a sane range", -3 < x.min() < 0 < x.max() < 3,
      f"[{x.min():.2f}, {x.max():.2f}]")

print("\n9. augmentation introduces no constant-fill and no domain-correlated artefact")
# Two things are tested, and neither can be done position-wise: horizontal flipping
# moves pixels, so comparing aug and raw pixel by pixel measures the flip, not the
# augmentation. Both tests therefore compare saturated *area*, which is flip-invariant.
#   (a) the removed geometric transforms filled with black - no black may reappear
#   (b) the jitter must not widen the gap between the domains in low-level saturation,
#       because that would be a shortcut in a study about domain gaps
BLACK = -np.array(MEAN) / np.array(STD)
WHITE = (1 - np.array(MEAN)) / np.array(STD)
is_blk = lambda a: np.all(np.isclose(a, BLACK[:, None, None], atol=1e-4), axis=0)
is_wht = lambda a: np.all(np.isclose(a, WHITE[:, None, None], atol=1e-4), axis=0)

worst_blk, area = 0.0, {}
for domain, tag in [(0, "real"), (1, "synth")]:
    items = [it for it in splits["train"] if it[1] == domain][:40]
    d = DomainData(items, train=True, seed=42)
    raw_w, aug_w = [], []
    for i, (p, _) in enumerate(items):
        aug, raw = d[i]["image"].numpy(), load_image(p).numpy()
        worst_blk = max(worst_blk, float(is_blk(aug).mean() - is_blk(raw).mean()))
        raw_w.append(float(is_wht(raw).mean())); aug_w.append(float(is_wht(aug).mean()))
    area[tag] = (np.mean(raw_w), np.mean(aug_w))

check("augmentation adds no pure-black area", worst_blk < 0.005, f"worst {worst_blk*100:+.3f}%")
gap_raw = area["real"][0] - area["synth"][0]
gap_aug = area["real"][1] - area["synth"][1]
check("augmentation does not widen the domain saturation gap", abs(gap_aug) <= abs(gap_raw),
      f"raw {gap_raw*100:+.2f} pp -> augmented {gap_aug*100:+.2f} pp")

print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
sys.exit(0 if ok else 1)
