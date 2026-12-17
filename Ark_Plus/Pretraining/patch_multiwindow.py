"""
patch_multiwindow.py -- run from Ark_Plus/Pretraining/ (branch switchable-3d):   python patch_multiwindow.py

Multi-window CT input (e.g. lung / soft tissue / wide, as in AnyMC3D):
  prep_ctrate.py, prep_inspect.py, prep_ricord.py : --store hu16  saves int16 HU volumes (default uint8 = old behaviour)
                                                     prep_ricord.py also clips scanner padding to air before resampling
  dataloader_3d.py : dataset_kwargs  hu_windows: [[-1000, 400], [-150, 250], [-1000, 1000]]  -> one channel per window
                     (3 channels: ImageNet mean/std per channel; 1 channel: grey stats as before)
  unified_swin.py  : UnifiedSwin(in_ch3d=...) ; ImageNet/Ark RGB patch kernel inflated PER CHANNEL when in_ch3d == 3
                     (summed to 1 channel as before when in_ch3d == 1)
  models.py        : passes in_ch3d = args.ct_channels
  engine.py        : sets args.ct_channels from the 3D datasets' hu_windows (all 3D datasets must agree)
Without hu_windows / --store hu16 everything behaves exactly as before.
Backups: <file>.bak_mw. Refuses to write any file that does not compile. Safe to run twice.
"""
import re
import shutil
import sys

STORE_FN = '''

def store_volume(fixed, mode="uint8"):
    """uint8: one lung window (old format); hu16: int16 HU clipped to [-1024, 3071] (multi-window loading)."""
    if mode == "hu16":
        return np.clip(np.round(fixed), -1024, 3071).astype(np.int16)
    return window_uint8(fixed)
'''
STORE_ARG = ('    p.add_argument("--store", choices=["uint8", "hu16"], default="uint8",\n'
             '                   help="uint8: one lung window (old); hu16: int16 HU volumes for multi-window loading")\n')

EDITS = {
    "unified_swin.py": [
        ("UnifiedSwin signature (in_ch3d)",
         r"(merge_depth_3d=\(True, True, True\), drop_path_rate=[0-9.]+, use_checkpoint=(?:True|False))\):",
         r"\1, in_ch3d=1):"),
        ("patch embed construction",
         r"self\.patch_embed = SwitchablePatchEmbed\(embed_dim, 4, patch3d\)",
         "self.patch_embed = SwitchablePatchEmbed(embed_dim, 4, patch3d, in_ch3d=in_ch3d)"),
        ("I3D inflation",
         r'new\["patch_embed\.proj3d\.weight"\] = v\.sum\(1, keepdim=True\)\.unsqueeze\(2\)\.repeat\(1, 1, pd, 1, 1\) / pd',
         'cin = model.patch_embed.proj3d.weight.shape[1]   # 3: keep R,G,B (one per CT window); 1: sum\n'
         '                w3 = v if v.shape[1] == cin else v.sum(1, keepdim=True)\n'
         '                new["patch_embed.proj3d.weight"] = w3.unsqueeze(2).repeat(1, 1, pd, 1, 1) / pd'),
    ],
    "models.py": [
        ("ArkUnifiedSwin(...) in build_omni_model",
         r"use_checkpoint=args\.grad_checkpoint, \*\*UNIFIED_CFGS\[args\.model_name\]\)",
         "use_checkpoint=args.grad_checkpoint, in_ch3d=getattr(args, 'ct_channels', 1), **UNIFIED_CFGS[args.model_name])"),
    ],
    "engine.py": [
        ("ct_channels before build_omni_model",
         r"^(    )model = build_omni_model\(args, num_classes_list\)\n",
         r"\1_ct_ch = [len((datasets_config[d].get('dataset_kwargs') or {}).get('hu_windows') or [None])"
         r" for d in dataset_list if datasets_config[d].get('dims', 2) == 3]\n"
         r"\1if len(set(_ct_ch)) > 1:\n"
         r"\1    raise RuntimeError('all 3D datasets must use the same number of hu_windows: {}'.format(_ct_ch))\n"
         r"\1args.ct_channels = _ct_ch[0] if _ct_ch else 1\n"
         r"\1print('[ct_channels] CT input channels: {}'.format(args.ct_channels))\n"
         r"\1model = build_omni_model(args, num_classes_list)\n"),
    ],
    "dataloader_3d.py": [
        ("CTVolume signature (hu_windows)",
         r"volume_size=\(128, 224, 224\), hu_window=\(-1000, 400\), return_drr=True,",
         "volume_size=(128, 224, 224), hu_window=(-1000, 400), hu_windows=None, return_drr=True,"),
        ("store hu_windows",
         r"^(        )self\.hu_window = tuple\(float\(v\) for v in hu_window\)\n",
         r"\g<0>\1self.hu_windows = [tuple(float(x) for x in w) for w in hu_windows] if hu_windows else None\n"),
        ("multi-window to01 + per-channel stats",
         r"^        if prewindowed:\n            to01 = lambda t: t / 255\.0\n        else:\n"
         r"            lo, hi = self\.hu_window\n            to01 = lambda t: \(t\.clamp\(lo, hi\) - lo\) / \(hi - lo\)\n",
         "        if self.hu_windows and not prewindowed:      # one channel per HU window\n"
         "            wins = self.hu_windows\n"
         "            to01 = lambda t: torch.cat([(t.clamp(lo, hi) - lo) / (hi - lo) for lo, hi in wins], dim=1)\n"
         "        elif self.hu_windows and len(self.hu_windows) > 1:\n"
         "            raise ValueError(f\"{path}: hu_windows needs int16 HU volumes (prep --store hu16), got pre-windowed uint8\")\n"
         "        elif prewindowed:\n"
         "            to01 = lambda t: t / 255.0\n"
         "        else:\n"
         "            lo, hi = self.hu_window\n"
         "            to01 = lambda t: (t.clamp(lo, hi) - lo) / (hi - lo)\n"
         "        nch = len(self.hu_windows) if (self.hu_windows and not prewindowed) else 1\n"
         "        if nch == 3:\n"
         "            mean = torch.tensor(IMNET_MEAN).view(1, 3, 1, 1, 1)\n"
         "            std = torch.tensor(IMNET_STD).view(1, 3, 1, 1, 1)\n"
         "        else:\n"
         "            mean, std = GREY_MEAN, GREY_STD\n"),
        ("teacher normalisation",
         r"teacher = \(\(to01\(self\._resize\(v\)\) - GREY_MEAN\) / GREY_STD\)\[0\]",
         "teacher = ((to01(self._resize(v)) - mean) / std)[0]"),
        ("student normalisation",
         r"student = \(\(self\._intensity\(to01\(self\._resize\(self\._random_crop\(v\)\)\)\) - GREY_MEAN\) / GREY_STD\)\[0\]",
         "student = ((self._intensity(to01(self._resize(self._random_crop(v)))) - mean) / std)[0]"),
    ],
    "prep_ctrate.py": [
        ("store_volume helper",
         r"^from ct_utils import resample, center_fit, window_uint8, make_drr, preview_panel  # noqa: E402\n",
         lambda m: m.group(0) + STORE_FN),
        ("save via store_volume",
         r"^        np\.save\(vol_p, window_uint8\(fixed\)\)\n",
         '        np.save(vol_p, store_volume(fixed, getattr(CFG, "store", "uint8")))\n'),
        ("--store option", r'^    p\.add_argument\("--drr_px", type=int, default=512\)\n', lambda m: m.group(0) + STORE_ARG),
    ],
    "prep_inspect.py": [
        ("--store option", r'^    p\.add_argument\("--drr_px", type=int, default=512\)\n', lambda m: m.group(0) + STORE_ARG),
    ],
    "prep_ricord.py": [
        ("store_volume helper",
         r"^from ct_utils import window_uint8, preview_panel, resample, center_fit, make_drr  # noqa: E402\n",
         lambda m: m.group(0) + STORE_FN),
        ("padding clip before resampling",
         r"^(    )target = tuple\(f / s for f, s in zip\(cfg\.fov, cfg\.shape\)\)\n(    fixed = center_fit\(resample\(hu, spacing, target\))",
         r"\1target = tuple(f / s for f, s in zip(cfg.fov, cfg.shape))\n"
         r"\1hu = np.maximum(np.asarray(hu, dtype=np.float32), -1024.0)   # scanner padding -> air before resampling\n\2"),
        ("save via store_volume",
         r"^        np\.save\(vol_p, window_uint8\(fixed\)\)\n",
         '        np.save(vol_p, store_volume(fixed, getattr(CFG, "store", "uint8")))\n'),
        ("--store option", r'^    p\.add_argument\("--drr_px", type=int, default=512\)\n', lambda m: m.group(0) + STORE_ARG),
    ],
}
MARKERS = {"unified_swin.py": "in_ch3d=in_ch3d)", "models.py": "ct_channels", "engine.py": "args.ct_channels",
           "dataloader_3d.py": "hu_windows", "prep_ctrate.py": "def store_volume", "prep_inspect.py": '"--store"',
           "prep_ricord.py": "def store_volume"}

ok = True
for fn, edits in EDITS.items():
    try:
        src = open(fn, newline="").read().replace("\r\n", "\n")
    except FileNotFoundError:
        print(f"[MISSING] {fn}")
        ok = False
        continue
    if MARKERS[fn] in src:
        print(f"[skip] {fn}: already patched")
        continue
    new = src
    for what, pat, repl in edits:
        out, n = re.subn(pat, repl, new, count=0 if fn == "models.py" else 1, flags=re.M)
        if n < 1:
            print(f"[FAIL] {fn}: could not find the {what}; this file was NOT changed")
            ok = False
            break
        new = out
    else:
        try:
            compile(new, fn, "exec")
        except SyntaxError as e:
            print(f"[FAIL] {fn}: patched text does not compile ({e}); NOT changed")
            ok = False
            continue
        shutil.copy2(fn, fn + ".bak_mw")
        open(fn, "w", newline="\n").write(new)
        print(f"[ok] {fn}")
sys.exit(0 if ok else 1)
