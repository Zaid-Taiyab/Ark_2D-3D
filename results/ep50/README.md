
# 50-epoch comparison (cyclic, focused/unfocused evaluation)



Swin-B unified 2D/3D model, ImageNet start, X-ray lr 0.01, CT lr 0.0003 (separate CT optimizer, clipping 5).

Final-epoch (49) test mAUC, teacher (student in brackets).



| Dataset | Main: VinDr + ChestX-ray14 + CT-RATE + RICORD | Control | Difference |

|---|---|---|---|

| CT-RATE (1,564 test volumes) | 0.8383 (0.8395) | 0.8318 (0.8359), CT-only | +0.0065 |

| RICORD (84 test series) | 0.9045 (0.9059) | 0.8995 (0.9095), CT-only | +0.0050 |

| VinDr-CXR (3,000 test images) | 0.9184 (0.9185) | 0.9090 (0.9118), X-ray-only | +0.0094 |

| ChestX-ray14 (official test) | 0.7802 (0.7813) | 0.7708 (0.7772), X-ray-only | +0.0094 |



Runs: ark2d3d_..._focus_ep50 (main), ark3d_..._focus_ep50 (CT-only control), arkuni_..._ep50 (X-ray-only control).

Per-run test logs, run_info (git commit + environment) and focus CSVs are in ../runs/.

