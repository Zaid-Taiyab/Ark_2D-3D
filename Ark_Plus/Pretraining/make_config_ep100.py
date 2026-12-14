"""
make_config_ep100.py -- builds /scratch/ztaiyab/ark_runs/configs/datasets_config_ep100.yaml for the 100-epoch runs:
  * everything from datasets_config_2d3d.yaml (VinDrCXR, ChestXray14, RICORD, CTRATE, ...)
  * the CheXpert entry copied from Ark's own datasets_config.yaml (if the base config lacks it)
  * an INSPECT entry (the block prep_inspect.py prints)
  * batches_per_epoch caps: CheXpert 400, CTRATE 725, INSPECT 500  (needs patch_caps_seed.py in engine.py)
Never edits the existing configs. Prints the CheXpert / CTRATE / INSPECT entries and checks paths.
  python make_config_ep100.py [--base ...] [--ark_yaml ...] [--out ...]
"""
import argparse, glob, os, re

p = argparse.ArgumentParser()
p.add_argument("--base", default="/scratch/ztaiyab/ark_runs/configs/datasets_config_2d3d.yaml")
p.add_argument("--ark_yaml", default="")
p.add_argument("--out", default="/scratch/ztaiyab/ark_runs/configs/datasets_config_ep100.yaml")
p.add_argument("--inspect_dir", default="/scratch/ztaiyab/data/INSPECT_ark")
p.add_argument("--caps", default="CheXpert=400,CTRATE=725,INSPECT=500")
a = p.parse_args()

def block(txt, name):
    m = re.search(rf"^{re.escape(name)}:[^\n]*\n(?:(?:[ \t]+[^\n]*|)\n)*", txt, re.M)
    return m

txt = open(a.base).read()
if not txt.endswith("\n"):
    txt += "\n"

if not block(txt, "CheXpert"):
    cands = [a.ark_yaml] if a.ark_yaml else sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets_config*.yaml")))
    src = None
    for c in cands:
        if c and os.path.exists(c) and block(open(c).read(), "CheXpert"):
            src = c
            break
    if not src:
        raise SystemExit(f"no CheXpert entry found in {cands}; pass --ark_yaml PATH to Ark's datasets_config.yaml")
    txt += "\n" + block(open(src).read(), "CheXpert").group(0).rstrip() + "\n"
    print(f"[CheXpert] entry copied from {src}")

if not block(txt, "INSPECT"):
    d = os.path.abspath(a.inspect_dir)
    txt += f"""
INSPECT:
  loader: CTVolume
  dims: 3
  data_dir: {d}
  train_list: {d}/lists/train.txt
  val_list: {d}/lists/val.txt
  test_list: {d}/lists/test.txt
  diseases: ['pe_positive', 'pe_acute', 'pe_subsegmentalonly']
  task_type: multi-label classification
  batch_size: 8
  accum_steps: 1
  drr_head: false
  dataset_kwargs:
    volume_size: [128, 224, 224]
    drr_dir: drr
    drr_size: 224
    return_drr: false
"""
    print("[INSPECT] entry added")

for item in a.caps.split(","):
    name, n = item.split("=")
    m = block(txt, name)
    if not m:
        raise SystemExit(f"no {name} entry to cap")
    b = re.sub(r"^[ \t]+batches_per_epoch:[^\n]*\n", "", m.group(0), flags=re.M)
    indent = re.search(r"\n([ \t]+)\S", b).group(1)
    first, rest = b.split("\n", 1)
    b = f"{first}\n{indent}batches_per_epoch: {int(n)}\n{rest}"
    txt = txt[:m.start()] + b + txt[m.end():]

os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
open(a.out, "w").write(txt)
print(f"[written] {a.out}")
for name in ("CheXpert", "CTRATE", "INSPECT"):
    print("-" * 20); print(block(txt, name).group(0).rstrip())
try:
    import yaml
    cfg = yaml.safe_load(open(a.out))
    print("-" * 20)
    print("[yaml] parses OK; datasets:", list(cfg))
    print("[yaml] caps:", {k: v.get("batches_per_epoch") for k, v in cfg.items() if isinstance(v, dict) and v.get("batches_per_epoch")})
    cx = cfg.get("CheXpert", {})
    for key in ("data_dir", "train_list", "val_list", "test_list"):
        v = cx.get(key)
        if v:
            here = v if os.path.isabs(v) else os.path.join(os.path.dirname(os.path.abspath(__file__)), v)
            print(f"[CheXpert] {key}: {v}  -> {'exists' if os.path.exists(here) else 'NOT FOUND (check)'}")
    print("[CheXpert] diseases:", len(cx.get("diseases", [])), "| test_diseases_name:", cx.get("test_diseases_name"))
except ImportError:
    print("[yaml] PyYAML not available here: run inside the container to validate")
