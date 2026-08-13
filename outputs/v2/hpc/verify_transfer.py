# Verify the HPC copy against the local source. Run ON THE CLUSTER, from /home/abdahmed/step1.
#
# This checks that the transferred subset is complete and identical, and - more importantly -
# that no substitution happened: that the images present are exactly the ones the manifest
# names, drawn from the recorded splits, and not some other set that happens to be the right
# size. A silent train/test swap would not change any file count.
#
#   python outputs/v2/hpc/verify_transfer.py

import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent
HPC = ROOT / "outputs/v2/hpc"

# Recorded on the Mac at transfer time. These are the authority.
EXPECTED_CKPT_SHA = "6d2e77d356af479544cf8f07fb139dd489bfd190f94c10c41253a8bb07a6ab53"
EXPECTED_MANIFEST_SHA = "4d4da5a71c4c0083464e2f7b129d7ecd6648f7565e9661afc20e9decb65e85e0"
EXPECTED_FILES = 213
EXPECTED_REAL = 100
EXPECTED_SYNTH = 100
EXPECTED_CITIES = 21
EXPECTED_SPLIT = {"train": 85, "val": 15}

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    return bool(cond)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while (b := f.read(1 << 20)):
            h.update(b)
    return h.hexdigest()


print(f"project root: {ROOT}")

print("\n1. FILE LIST AND CHECKSUMS")
listing = HPC / "transfer_files.txt"
sums = HPC / "transfer_checksums.sha256"
if not listing.is_file() or not sums.is_file():
    print("  [FAIL] transfer_files.txt / transfer_checksums.sha256 not found - copy them first")
    sys.exit(1)
files = [l.strip() for l in listing.read_text().splitlines() if l.strip()]
check(f"file list has {EXPECTED_FILES} entries", len(files) == EXPECTED_FILES, str(len(files)))

missing = [f for f in files if not (ROOT / f).is_file()]
check("missing files = 0", len(missing) == 0, f"{len(missing)} missing")
for m in missing[:10]:
    print(f"        missing: {m}")

bad = []
for line in sums.read_text().splitlines():
    if not line.strip():
        continue
    want, rel = line.split("  ", 1)
    p = ROOT / rel
    if not p.is_file() or sha256(p) != want:
        bad.append(rel)
check("every transferred file matches its source checksum", len(bad) == 0,
      f"{len(bad)} mismatched")
for b in bad[:10]:
    print(f"        mismatch: {b}")

print("\n2. CHECKPOINT IDENTITY")
ck = ROOT / "outputs/v2/best_model_v2.pt"
if check("checkpoint present", ck.is_file()):
    s = sha256(ck)
    check("checkpoint SHA256 matches the local source", s == EXPECTED_CKPT_SHA, s[:32] + "...")
    check("checkpoint size is 45,841,235 bytes", ck.stat().st_size == 45841235,
          f"{ck.stat().st_size:,}")

print("\n3. MANIFEST UNCHANGED")
mf = ROOT / "outputs/v2/attributions/sample_manifest_v2.json"
if check("manifest present", mf.is_file()):
    s = sha256(mf)
    check("manifest SHA256 matches the local source", s == EXPECTED_MANIFEST_SHA,
          s[:32] + "...")
    man = json.load(open(mf))
    check("manifest seed is 42", man["seed"] == 42, str(man["seed"]))
    check("n_per_domain is 100", man["n_per_domain"] == 100, str(man["n_per_domain"]))
    check(f"{EXPECTED_REAL} real entries", len(man["real"]) == EXPECTED_REAL,
          str(len(man["real"])))
    check(f"{EXPECTED_SYNTH} synthetic entries", len(man["synthetic"]) == EXPECTED_SYNTH,
          str(len(man["synthetic"])))

    print("\n4. EVERY MANIFEST IMAGE RESOLVES")
    unresolved = [it["path"] for it in man["real"] + man["synthetic"]
                  if not (ROOT / it["path"]).is_file()]
    check("all 200 manifest image paths resolve", len(unresolved) == 0,
          f"{len(unresolved)} unresolved")
    for u in unresolved[:10]:
        print(f"        unresolved: {u}")

    print("\n5. NO SUBSTITUTION — composition must match what the manifest records")
    cities = {it["city"] for it in man["real"]}
    split = dict(collections.Counter(it["source_split"] for it in man["real"]))
    check(f"{EXPECTED_CITIES} distinct Cityscapes cities", len(cities) == EXPECTED_CITIES,
          str(len(cities)))
    check("Cityscapes split composition is train 85 / val 15", split == EXPECTED_SPLIT,
          str(split))
    check("no Cityscapes image comes from the official test split",
          all("/test/" not in it["path"] for it in man["real"]))
    check("all real entries are label 0", all(it["label"] == 0 for it in man["real"]))
    check("all synthetic entries are label 1", all(it["label"] == 1 for it in man["synthetic"]))
    check("all synthetic images live in images/",
          all(it["path"].startswith("images/") for it in man["synthetic"]))
    ids = [it["image_id"] for it in man["real"] + man["synthetic"]]
    check("200 unique image ids", len(ids) == len(set(ids)) == 200, str(len(set(ids))))
    # the file on disk must be the file the manifest names, not merely a file of the right name
    import random
    spot = random.Random(0).sample(man["real"] + man["synthetic"], 5)
    print("        spot-check (name and size of 5 random manifest entries):")
    for it in spot:
        p = ROOT / it["path"]
        print(f"          {it['image_id'][:34]:36s} {p.stat().st_size:>10,} B")

print("\n6. SOURCE FILES NEEDED TO RUN")
for f in ["scripts/sanity_checks_v2.py", "scripts/preflight_hpc.py",
          "scripts/preprocess_v2.py", "scripts/model.py",
          "xai/__init__.py", "xai/v2/__init__.py",
          "xai/v2/gradcam_v2.py", "xai/v2/methods_v2.py"]:
    check(f"{f}", (ROOT / f).is_file())

print("\n7. IMPORTABILITY (does the path setup actually work here?)")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import torch  # noqa
    from model import create_model  # noqa
    from preprocess_v2 import load_image  # noqa
    from xai.v2.gradcam_v2 import gradcam  # noqa
    from xai.v2.methods_v2 import scorecam, integrated_gradients_batched  # noqa
    check("all required modules import", True)
except Exception as e:
    check("all required modules import", False, repr(e))

print("\n" + ("TRANSFER VERIFIED - safe to run the pre-flight, then the jobs"
              if ok else "TRANSFER VERIFICATION FAILED - do not run anything"))
sys.exit(0 if ok else 1)
