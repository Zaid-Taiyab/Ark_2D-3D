"""
prep_inspect.py -- INSPECT (CT pulmonary angiography, Stanford AIMI) -> the same fixed-grid volumes, DRRs and
lists as CT-RATE / RICORD. Put it next to prep_ctrate.py and ct_utils.py (it reuses their image pipeline:
orientation from the NIfTI header, HU check, scanner padding clipped to air, 360 mm grid, window, DRR).

Labels (3, complete for every study): pe_positive, pe_acute, pe_subsegmentalonly  (labels_*.tsv)
Volumes: <image_id>.nii.gz, linked to labels through study_mapping_*.tsv (impression_id -> image_id)
Splits:  official patient-level train / valid / test from splits_*.tsv   ('valid' -> our val list)

  # 1. previews of N training volumes (check orientation like CT-RATE)
  python prep_inspect.py --root /scratch/ztaiyab/data/INSPECT/full --meta /scratch/ztaiyab/data/INSPECT/meta \
                         --out /scratch/ztaiyab/data/INSPECT_ark --inspect 4 --workers 4
  # 2. everything (resumable: finished volumes are skipped)
  python prep_inspect.py --root ... --meta ... --out /scratch/ztaiyab/data/INSPECT_ark --workers 16
  # lists only (from volumes already processed)
  python prep_inspect.py --root ... --meta ... --out ... --lists_only
"""
import argparse
import csv
import glob
import os
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np

import prep_ctrate as pc     # init / work / load_hu_zyx / process_hu (tested on CT-RATE)

LABELS = ["pe_positive", "pe_acute", "pe_subsegmentalonly"]
_ORIG_LOAD = pc.load_hu_zyx


def load_hu_zyx_inspect(path, m, cfg):
    """prep_ctrate's loader, plus two INSPECT special cases:
    * 4D files (x, y, z, 2): two volumes stored together -> the first one is used
    * a damaged affine (orientation matrix unusable): INSPECT's standard LAS layout is assumed
      (every other INSPECT volume is LAS), converted exactly as the canonical path does (flip x, then z,y,x)"""
    import nibabel as nib
    img = nib.load(path)
    try:
        aff = np.asarray(img.affine, dtype=float)
        nib.aff2axcodes(aff)
        affine_ok = bool(np.all(np.isfinite(aff))) and abs(np.linalg.det(aff[:3, :3])) > 1e-9
    except Exception:
        affine_ok = False
    if len(img.shape) == 3 and affine_ok:
        return _ORIG_LOAD(path, m, cfg)
    data = np.asarray(img.dataobj)
    note = []
    if data.ndim == 4:
        note.append(f"4D {tuple(data.shape)}: used volume 1 of {data.shape[3]}")
        data = data[..., 0]
    zooms = [float(z) for z in img.header.get_zooms()[:3]]
    if affine_ok:
        can = nib.as_closest_canonical(nib.Nifti1Image(data, aff))
        arr = np.asarray(can.dataobj, dtype=np.float32).transpose(2, 1, 0)
        zx, zy, zz = [float(z) for z in can.header.get_zooms()[:3]]
        spacing, orient = (zz, zy, zx), "header"
    else:
        arr = np.ascontiguousarray(np.flip(data, 0).astype(np.float32).transpose(2, 1, 0))
        spacing, orient = (zooms[2], zooms[1], zooms[0]), "assumed LAS (damaged affine)"
        note.append("damaged affine: assumed LAS")
    p1 = float(np.percentile(arr[::4, ::4, ::4], 1))
    hu = arr if p1 < -500 else arr * m["slope"] + m["inter"]
    info = {"raw_shape": tuple(img.shape), "hdr_zooms": tuple(round(z, 3) for z in zooms), "orient": orient,
            "hu": f"{'as stored' if p1 < -500 else 'shifted by intercept'} (p1={p1:.0f})", "special": "; ".join(note),
            "hu_p1_p99": tuple(round(float(v)) for v in np.percentile(hu[::4, ::4, ::4], (1, 99)))}
    return hu, spacing, info


pc.load_hu_zyx = load_hu_zyx_inspect     # used by pc.work in the worker processes (fork)


def read_tsv(path):
    with open(path, newline="") as f:
        return [{k.strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f, delimiter="\t")]


def one(meta, stem):
    hits = sorted(glob.glob(os.path.join(meta, f"{stem}_*.tsv"))) or sorted(glob.glob(os.path.join(meta, f"{stem}.tsv")))
    if not hits:
        raise SystemExit(f"cannot find {stem}_*.tsv in {meta}")
    return hits[-1]


def to01(v):
    v = v.strip().upper()
    if v in ("1", "TRUE", "1.0"):
        return 1
    if v in ("0", "FALSE", "0.0"):
        return 0
    raise ValueError(v)


def load_tables(meta):
    """-> {image_id: dict(labels=[...], split='train'|'val'|'test', person=...)}, report"""
    lab_rows, map_rows, spl_rows = (read_tsv(one(meta, s)) for s in ("labels", "study_mapping", "splits"))
    rep = Counter()
    labels = defaultdict(set)                 # impression_id -> {tuple(labels)}
    for r in lab_rows:
        try:
            labels[r["impression_id"]].add(tuple(to01(r[c]) for c in LABELS))
        except (KeyError, ValueError):
            rep["label row unreadable"] += 1
    splits = defaultdict(set)                 # impression_id -> {(split, person)}
    for r in spl_rows:
        s = {"train": "train", "valid": "val", "val": "val", "test": "test"}.get(r.get("split", "").lower())
        if s:
            splits[r["impression_id"]].add((s, r.get("person_id", "")))
    per_image = defaultdict(set)              # image_id -> {impression_id}
    for r in map_rows:
        if r.get("image_id"):
            per_image[r["image_id"]].add(r["impression_id"])

    out = {}
    for image_id, imps in per_image.items():
        labs = set().union(*(labels.get(i, set()) for i in imps))
        spls = set().union(*(splits.get(i, set()) for i in imps))
        if len(labs) != 1:
            rep["image skipped: missing or conflicting labels"] += 1
            continue
        if len({s for s, _ in spls}) != 1:
            rep["image skipped: missing or conflicting split"] += 1
            continue
        (s, person), = list(spls)[:1]
        out[image_id] = dict(labels=list(next(iter(labs))), split=s, person=person)
    rep["label rows"], rep["mapping rows"], rep["split rows"] = len(lab_rows), len(map_rows), len(spl_rows)
    rep["impression_ids with >1 label row"] = sum(1 for v in labels.values() if len(v) > 1)
    return out, rep


def write_lists(out_dir, table, names):
    out_dir = os.path.abspath(out_dir)
    os.makedirs(os.path.join(out_dir, "lists"), exist_ok=True)
    counts, pos, persons = {}, {}, defaultdict(set)
    for s in ("train", "val", "test"):
        rows = [n for n in names if table[n]["split"] == s and os.path.exists(os.path.join(out_dir, "volumes", n + ".npy"))]
        with open(os.path.join(out_dir, "lists", f"{s}.txt"), "w") as f:
            for n in rows:
                f.write(f"volumes/{n}.npy " + " ".join(str(v) for v in table[n]["labels"]) + "\n")
                persons[s].add(table[n]["person"])
        counts[s] = len(rows)
        pos[s] = [int(sum(table[n]["labels"][k] for n in rows)) for k in range(len(LABELS))]
    leak = (persons["train"] & persons["test"]) | (persons["train"] & persons["val"]) | (persons["val"] & persons["test"])
    print(f"[lists] {counts} -> {os.path.join(out_dir, 'lists')}")
    for s in ("train", "val", "test"):
        print(f"   {s:5s} positives  " + "  ".join(f"{l} {p}" for l, p in zip(LABELS, pos[s])))
    print(f"[lists] patients in more than one split: {len(leak)}  (must be 0)")
    print(f"""
# ---- add to datasets_config.yaml ----
INSPECT:
  loader: CTVolume
  dims: 3
  data_dir: {out_dir}
  train_list: {out_dir}/lists/train.txt
  val_list: {out_dir}/lists/val.txt
  test_list: {out_dir}/lists/test.txt
  diseases: {LABELS}
  task_type: multi-label classification
  batch_size: 8
  accum_steps: 1
  drr_head: false
  dataset_kwargs:
    volume_size: [128, 224, 224]
    drr_dir: drr
    drr_size: 224
    return_drr: false
""")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="folder with <image_id>.nii.gz (searched recursively)")
    p.add_argument("--meta", required=True, help="folder with labels_*.tsv, study_mapping_*.tsv, splits_*.tsv")
    p.add_argument("--out", required=True)
    p.add_argument("--inspect", type=int, default=0, help="only write previews for N training volumes")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--orient", choices=["auto", "header", "raw"], default="header")
    p.add_argument("--raw_axes", default="2,1,0")
    p.add_argument("--flip_z", action="store_true")
    p.add_argument("--flip_y", action="store_true")
    p.add_argument("--flip_x", action="store_true")
    p.add_argument("--fov", default="360,360,360")
    p.add_argument("--shape", default="160,256,256")
    p.add_argument("--drr_px", type=int, default=512)
    p.add_argument("--store", choices=["uint8", "hu16"], default="uint8",
                   help="uint8: one lung window (old); hu16: int16 HU volumes for multi-window loading")
    p.add_argument("--lists_only", action="store_true")
    p.add_argument("--dry_run", action="store_true", help="tables and file matching only; process nothing")
    p.add_argument("--only", default="", help="file with image_ids (e.g. failed.txt): previews/processing of just these")
    cfg = p.parse_args()
    cfg.fov = tuple(float(v) for v in cfg.fov.split(","))
    cfg.shape = tuple(int(v) for v in cfg.shape.split(","))
    for sub in ("volumes", "drr", "inspect", "lists"):
        os.makedirs(os.path.join(cfg.out, sub), exist_ok=True)

    table, rep = load_tables(cfg.meta)
    print("[tables] " + " | ".join(f"{k}: {v}" for k, v in sorted(rep.items())))
    files = {}
    for path in glob.glob(os.path.join(cfg.root, "**", "*.nii.gz"), recursive=True):
        files[os.path.basename(path)[:-len(".nii.gz")]] = path
    names = sorted(n for n in table if n in files)
    print(f"[files] {len(files)} NIfTI found; {len(table)} labelled images; {len(names)} usable "
          f"({len([n for n in table if n not in files])} labelled images have no file, "
          f"{len([n for n in files if n not in table])} files have no labels)")
    by_split = Counter(table[n]["split"] for n in names)
    print(f"[files] usable by official split: {dict(by_split)}")
    if cfg.dry_run:
        return
    if cfg.lists_only:
        write_lists(cfg.out, table, names)
        return
    if cfg.only:
        wanted = {l.strip() for l in open(cfg.only) if l.strip()}
        names = [n for n in names if n in wanted]
        print(f"[only] {len(names)} of {len(wanted)} listed image_ids are usable")
        if cfg.inspect:
            cfg.inspect = len(names)
    elif cfg.inspect:
        names = [n for n in names if table[n]["split"] == "train"][:cfg.inspect]
    # HU fallback for volumes NOT already in HU (p1 >= -500): stored value - 1024 (the series' usual intercept)
    jobs = [(n, files[n], dict(slope=1.0, inter=-1024.0, sz=1.0, sy=1.0, sx=1.0)) for n in names]
    n_ok, failed, notes = 0, [], Counter()
    with Pool(min(cfg.workers, max(1, len(jobs))), initializer=pc.init, initargs=(cfg,)) as pool:
        for i, (name, ok, info) in enumerate(pool.imap_unordered(pc.work, jobs, chunksize=1)):
            if ok:
                n_ok += 1
                if cfg.inspect:
                    print(f"\n{name}:")
                    for k, v in info.items():
                        if k != "meta_spacing":
                            print(f"   {k:13s} {v}")
                elif isinstance(info, str):
                    notes[info] += 1
            else:
                failed.append(name)
                print(f"[FAIL] {name}\n{info}")
            if not cfg.inspect and (i + 1) % 200 == 0:
                print(f"[progress] {i + 1}/{len(jobs)}  ok={n_ok}  failed={len(failed)}", flush=True)
    if cfg.inspect:
        print(f"\nPreviews in {os.path.join(cfg.out, 'inspect')}. Check as for CT-RATE: axial = sternum at top, "
              "heart on the image right; coronal = head at top; DRR = frontal chest X-ray look.")
        return
    with open(os.path.join(cfg.out, "failed.txt"), "w") as f:
        f.write("\n".join(failed))
    print(f"[done] ok={n_ok} failed={len(failed)} (see failed.txt); orientation used: {dict(notes)}")
    write_lists(cfg.out, table, names)


if __name__ == "__main__":
    main()
