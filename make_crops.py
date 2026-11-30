"""Rebuild the 144 course crops from the CREMI volumes and verify them byte-for-byte.

Contract from data/manifest.json:
  * crops are 512x512, cut at the recorded (z, y, x) of each volume;
  * the image is the raw 8-bit EM slice, stored as an 8-bit grayscale PNG;
  * labels are 16-bit PNGs, and every positive source ID is split into
    4-connected 2D components inside the crop;
  * source label 0 and the source dtype maximum are ignored (written as 0).

Every produced file is checked against the manifest SHA-256, so a mismatch means
this script's convention differs from the one that produced the course data.

Run with a Python that has h5py, numpy and Pillow:
    python tools/make_crops.py
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

PROJECT = Path(__file__).resolve().parents[1]
FOUR_CONNECTED = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def split_instances(labels, ignore_max=True, order="source"):
    """Split each positive source ID into its 4-connected 2D components.

    order="source": iterate source IDs ascending, then components in label order.
    order="raster": number instances by first appearance in raster order.
    """
    out = np.zeros(labels.shape, dtype=np.uint16)
    positive = labels > 0
    if ignore_max:
        positive &= labels != np.iinfo(labels.dtype).max
    ids = np.unique(labels[positive])

    pieces = []
    for value in ids:
        comp, count = ndi.label(labels == value, structure=FOUR_CONNECTED)
        for index in range(1, count + 1):
            pieces.append(comp == index)

    if order == "raster":
        pieces.sort(key=lambda mask: int(np.ravel_multi_index(
            np.unravel_index(np.argmax(mask), mask.shape), mask.shape, order="C")))

    for new_id, mask in enumerate(pieces, start=1):
        out[mask] = new_id
    return out, len(pieces)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=PROJECT / "data" / "source")
    ap.add_argument("--out", type=Path, default=PROJECT / "data")
    ap.add_argument("--order", choices=("source", "raster"), default="source")
    ap.add_argument("--split", choices=("train", "val", "test"), help="Only rebuild one split")
    ap.add_argument("--limit", type=int, default=0, help="Only check the first N crops")
    args = ap.parse_args()

    import h5py

    manifest = json.loads((PROJECT / "data" / "manifest.json").read_text(encoding="utf-8"))
    sources = {s["volume"]: s for s in manifest["sources"]}
    crops = manifest["crops"]
    if args.split:
        crops = [c for c in crops if c["split"] == args.split]
        needed = {c["source_volume"] for c in crops}
        sources = {v: s for v, s in sources.items() if v in needed}
    if args.limit:
        crops = crops[: args.limit]

    # Discover the dataset paths of each volume once.
    handles, paths = {}, {}
    for volume, meta in sources.items():
        path = args.source / meta["file"]
        if not path.exists():
            print(f"!! missing source {path} -- run tools/fetch_cremi.py first")
            return 2
        handles[volume] = h5py.File(path, "r")
        found = {}

        def collect(name, obj, _found=found):
            # h5py stops visititems when the callback returns a non-None value.
            _found[name] = obj
            return None

        handles[volume].visititems(collect)
        raw = [n for n in found if n.endswith("raw")]
        neurons = [n for n in found if "neuron_ids" in n]
        if not raw or not neurons:
            print(f"!! {path.name}: cannot locate raw / neuron_ids datasets; found {sorted(found)}")
            return 2
        paths[volume] = (raw[0], neurons[0])
        print(f"{volume}: raw={raw[0]} labels={neurons[0]}")

    failures = []
    for index, crop in enumerate(crops, start=1):
        volume = crop["source_volume"]
        z, y, x = crop["crop_zyx"]
        height, width = crop["shape_yx"]
        raw_ds = handles[volume][paths[volume][0]]
        lab_ds = handles[volume][paths[volume][1]]
        image = np.asarray(raw_ds[z, y:y + height, x:x + width], dtype=np.uint8)
        labels = np.asarray(lab_ds[z, y:y + height, x:x + width])
        if image.shape != (height, width) or labels.shape != image.shape:
            failures.append((crop["name"], "shape"))
            continue
        instances, count = split_instances(labels.astype(np.uint64), order=args.order)

        split_dir = args.out / crop["split"]
        (split_dir / "images").mkdir(parents=True, exist_ok=True)
        (split_dir / "labels").mkdir(parents=True, exist_ok=True)
        image_path = split_dir / "images" / crop["name"]
        label_path = split_dir / "labels" / crop["name"]
        Image.fromarray(image).save(image_path, optimize=False, compress_level=6)
        Image.fromarray(instances).save(label_path, optimize=False, compress_level=6)

        image_ok = sha256_file(image_path) == crop["image_sha256"]
        label_ok = sha256_file(label_path) == crop["label_sha256"]
        count_ok = count == crop["instances"]
        status = "ok " if (image_ok and label_ok and count_ok) else "BAD"
        print(f"[{index:3d}/{len(crops)}] {status} {crop['name']} inst={count} "
              f"(want {crop['instances']}) image={'y' if image_ok else 'n'} "
              f"label={'y' if label_ok else 'n'}")
        if not (image_ok and label_ok and count_ok):
            failures.append((crop["name"], f"image={image_ok} label={label_ok} count={count}"))

    for handle in handles.values():
        handle.close()

    if failures:
        print(f"\nFAIL: {len(failures)} of {len(crops)} crops do not match the manifest")
        for name, why in failures[:10]:
            print(f"  {name}: {why}")
        return 1
    print(f"\nPASS: all {len(crops)} crops match the manifest SHA-256 exactly")
    return 0


if __name__ == "__main__":
    sys.exit(main())
