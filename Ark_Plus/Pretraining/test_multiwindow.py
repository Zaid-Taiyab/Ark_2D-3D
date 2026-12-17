"""
test_multiwindow.py -- run inside the container from Ark_Plus/Pretraining/ AFTER patch_multiwindow.py (CPU, ~2-3 min).
  python test_multiwindow.py [/path/to/swin_base_patch4_window7_224_22kto1k.pth]
Checks:
  1. the 3-channel 3D patch embedding is the per-channel ImageNet inflation (its channel sum == the old 1-channel one)
  2. the X-ray (2D) path is unchanged
  3. three identical windows give exactly what the old 1-channel model gives (so the change is a strict generalisation)
  4. a 3-channel CT volume runs through the model
  5. the loader returns one channel per HU window, with the expected values; refuses uint8 volumes for multi-window
  6. prep's int16 storage keeps HU
"""
import os
import sys
import tempfile

import numpy as np
import torch

from unified_swin import ArkUnifiedSwin, load_ark_checkpoint
from models import UNIFIED_CFGS
from dataloader_3d import CTVolume, IMNET_MEAN, IMNET_STD

W = sys.argv[1] if len(sys.argv) > 1 else "/scratch/ztaiyab/weights/swin_base_patch4_window7_224_22kto1k.pth"
cfg = UNIFIED_CFGS["unified_swin_base"]
fails = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        fails.append(name)


def build(c):
    torch.manual_seed(0)
    m = ArkUnifiedSwin([6, 3], 1376, False, window_depth=4, patch3d=(4, 4, 4), use_checkpoint=False, in_ch3d=c, **cfg)
    load_ark_checkpoint(m, W)
    return m.eval()


m1, m3 = build(1), build(3)
w1, w3 = m1.patch_embed.proj3d.weight.detach(), m3.patch_embed.proj3d.weight.detach()
check("proj3d shapes", w1.shape[1] == 1 and w3.shape[1] == 3, f"{tuple(w1.shape)} vs {tuple(w3.shape)}")
check("per-channel inflation sums to the 1-channel inflation", torch.allclose(w3.sum(1, keepdim=True), w1, atol=1e-6))
with torch.no_grad():
    x2 = torch.randn(1, 3, 224, 224)
    d2 = (m1.forward_features(x2) - m3.forward_features(x2)).abs().max().item()
    v = torch.randn(1, 1, 32, 56, 56)
    d3 = (m1.forward_features(v) - m3.forward_features(v.repeat(1, 3, 1, 1, 1))).abs().max().item()
    feat, pred = m3(torch.randn(2, 3, 32, 56, 56), 1)
check("X-ray path unchanged", d2 < 1e-5, f"(max diff {d2:.2e})")
check("3 identical windows == old 1-channel model", d3 < 1e-3, f"(max diff {d3:.2e})")
check("3-channel CT forward", tuple(pred.shape) == (2, 3), f"features {tuple(feat.shape)}, predictions {tuple(pred.shape)}")

tmp = tempfile.mkdtemp()
os.makedirs(f"{tmp}/volumes")
hu = np.full((40, 64, 64), -1000, np.int16)
hu[10:30, 16:48, 16:48] = 40          # soft tissue
hu[18:22, 28:36, 28:36] = 300         # contrast-filled vessel
np.save(f"{tmp}/volumes/a.npy", hu)
np.save(f"{tmp}/volumes/b.npy", np.zeros((40, 64, 64), np.uint8))
open(f"{tmp}/a.txt", "w").write("volumes/a.npy 1 0\n")
open(f"{tmp}/b.txt", "w").write("volumes/b.npy 1 0\n")
wins = [[-1000, 400], [-150, 250], [-1000, 1000]]
tr = CTVolume(tmp, f"{tmp}/a.txt", augment=None, volume_size=(32, 56, 56), hu_windows=wins, return_drr=False)
te = CTVolume(tmp, f"{tmp}/a.txt", augment="test", volume_size=(32, 56, 56), hu_windows=wins, return_drr=False)
s, t, lab = tr[0]
x, _, _ = te[0]
check("loader shapes (train student/teacher, test)", tuple(s.shape) == tuple(t.shape) == tuple(x.shape) == (3, 32, 56, 56),
      f"{tuple(s.shape)} {tuple(t.shape)} {tuple(x.shape)}")
# un-normalise the test view and look at the background (air) and the 'vessel' per window
mean = torch.tensor(IMNET_MEAN).view(3, 1, 1, 1)
std = torch.tensor(IMNET_STD).view(3, 1, 1, 1)
u = x * std + mean
air = u[:, 0, 0, 0]
vessel = u[:, 16, 28, 28]
exp_air = torch.tensor([0.0, 0.0, 0.0])
exp_vessel = torch.tensor([(300 + 1000) / 1400, 1.0, (300 + 1000) / 2000])   # lung 0.93, soft tissue clipped to 1, wide 0.65
check("air is 0 in every window", torch.allclose(air, exp_air, atol=0.02), f"{air.numpy().round(3)}")
check("300 HU vessel per window", torch.allclose(vessel, exp_vessel, atol=0.06), f"{vessel.numpy().round(3)} vs {exp_vessel.numpy().round(3)}")
try:
    CTVolume(tmp, f"{tmp}/b.txt", augment="test", volume_size=(32, 56, 56), hu_windows=wins, return_drr=False)[0]
    check("uint8 volumes refused for multi-window", False)
except ValueError:
    check("uint8 volumes refused for multi-window", True)

import prep_ctrate
st = prep_ctrate.store_volume(np.array([-3000.0, -1000.4, 40.0, 1500.0]), "hu16")
check("prep int16 storage", st.dtype == np.int16 and st.tolist() == [-1024, -1000, 40, 1500], f"{st.tolist()}")

print("\nALL PASSED" if not fails else f"\nFAILED: {fails}")
sys.exit(1 if fails else 0)
