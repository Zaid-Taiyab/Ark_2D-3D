"""
patch_caps_seed.py -- run from Ark_Plus/Pretraining/ (branch switchable-3d):   python patch_caps_seed.py
1. Per-dataset cap: `batches_per_epoch: N` under a dataset in datasets_config.yaml makes its training loader draw
   N batches per epoch, a NEW random subset each epoch (RandomSampler without replacement). Datasets without
   the key (or smaller than the cap) are unchanged: every sample once per epoch, shuffled.
2. Seed: if the environment variable ARK_SEED is set, Python / NumPy / PyTorch (CPU + GPU) are seeded at the
   start of training (and again on every resume). Unset = unseeded, exactly as before.
Makes engine.py.bak_caps; refuses to write anything that does not compile; does nothing if already applied.
"""
import re, shutil, sys

path = "engine.py"
src = open(path, newline="").read().replace("\r\n", "\n")
if "batches_per_epoch" in src:
    sys.exit("already patched: engine.py")

edits = [
    (r"^from torch\.utils\.data import DataLoader$",
     "from torch.utils.data import DataLoader, RandomSampler",
     "the DataLoader import"),
    (r"^(\s*)cudnn\.benchmark = True\n",
     r"\g<0>\1_seed = os.environ.get('ARK_SEED')\n"
     r"\1if _seed not in (None, ''):\n"
     r"\1    import random as _random\n"
     r"\1    _random.seed(int(_seed)); np.random.seed(int(_seed)); torch.manual_seed(int(_seed)); torch.cuda.manual_seed_all(int(_seed))\n"
     r"\1    print('[seed] ARK_SEED = {} (python, numpy, torch, cuda)'.format(_seed))\n",
     "cudnn.benchmark = True"),
    (r"^(\s*)for k, d in enumerate\(dataset_train_list\):\n"
     r"\s*data_loader_list_train\.append\(DataLoader\(dataset=d, batch_size=bs_list\[k\], shuffle=True,\n"
     r"\s*num_workers=args\.workers, pin_memory=True\)\)\n",
     r"\1for k, d in enumerate(dataset_train_list):\n"
     r"\1    _cap = datasets_config[dataset_list[k]].get('batches_per_epoch')\n"
     r"\1    if _cap and int(_cap) * bs_list[k] < len(d):\n"
     r"\1        _sampler = RandomSampler(d, replacement=False, num_samples=int(_cap) * bs_list[k])\n"
     r"\1        data_loader_list_train.append(DataLoader(dataset=d, batch_size=bs_list[k], sampler=_sampler,\n"
     r"\1                                        num_workers=args.workers, pin_memory=True))\n"
     r"\1        print('[cap] {}: {} of {} training samples per epoch ({} batches), a new random subset each epoch'.format(\n"
     r"\1            dataset_list[k], int(_cap) * bs_list[k], len(d), int(_cap)))\n"
     r"\1    else:\n"
     r"\1        data_loader_list_train.append(DataLoader(dataset=d, batch_size=bs_list[k], shuffle=True,\n"
     r"\1                                        num_workers=args.workers, pin_memory=True))\n",
     "the training DataLoader loop"),
]
for pattern, repl, what in edits:
    new, n = re.subn(pattern, repl, src, count=1, flags=re.M)
    if n != 1:
        sys.exit(f"could not find {what} in engine.py (nothing written)")
    src = new
compile(src, path, "exec")
shutil.copy2(path, path + ".bak_caps")
open(path, "w", newline="\n").write(src)
print("patched: engine.py (batches_per_epoch caps, ARK_SEED)")
