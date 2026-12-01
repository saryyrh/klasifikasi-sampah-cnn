import argparse
import os
import random
from pathlib import Path
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split

SEED = 42
IMG_SIZE = (224, 224)
CLASSES = ["O", "R"]
VALID_EXT = {".jpg", ".jpeg", ".png"}


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)


def list_images(folder: Path):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in VALID_EXT)


def collect(src: Path, split_name: str):
    """Kumpulkan (path, label) dari src/<split_name>/{O,R}."""
    items = []
    for cls in CLASSES:
        folder = src / split_name / cls
        if not folder.exists():
            raise FileNotFoundError(f"Folder tidak ditemukan: {folder}")
        for p in list_images(folder):
            items.append((p, cls))
    return items


def is_valid(path: Path):
    """Cek berkas bisa dibuka dan tidak rusak."""
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def process_and_save(path: Path, cls: str, out_root: Path, idx: int):
    """Konversi ke RGB, resize 224x224, simpan sebagai JPG."""
    out_dir = out_root / cls
    out_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(path) as im:
        im = im.convert("RGB").resize(IMG_SIZE, Image.BILINEAR)
        im.save(out_dir / f"{cls}_{idx:05d}.jpg", "JPEG", quality=95)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="DATASET", help="Folder dataset asli (berisi TRAIN dan TEST)")
    parser.add_argument("--dst", default="data_siap", help="Folder keluaran")
    args = parser.parse_args()

    set_seed()
    src, dst = Path(args.src), Path(args.dst)

    # 1-2. Verifikasi struktur, jumlah, dan integritas
    train_items = collect(src, "TRAIN")
    test_items = collect(src, "TEST")
    print(f"Ditemukan: TRAIN={len(train_items)}, TEST={len(test_items)}, total={len(train_items) + len(test_items)}")

    def filter_valid(items, name):
        good, bad = [], []
        for p, c in items:
            (good if is_valid(p) else bad).append((p, c))
        print(f"[{name}] valid={len(good)}, rusak={len(bad)}")
        for p, _ in bad:
            print("  berkas rusak:", p)
        return good

    train_items = filter_valid(train_items, "TRAIN")
    test_items = filter_valid(test_items, "TEST")

    # 5. Split TRAIN -> train/val (90:10, stratified, seed tetap)
    labels = [c for _, c in train_items]
    tr, va = train_test_split(
        train_items, test_size=0.10, stratify=labels, random_state=SEED, shuffle=True
    )
    splits = {"train": tr, "val": va, "test": test_items}

    # 3-4, 6. Konversi, resize, simpan
    for name, items in splits.items():
        counters = {c: 0 for c in CLASSES}
        for p, c in items:
            process_and_save(p, c, dst / name, counters[c])
            counters[c] += 1
        print(f"[{name}] total={len(items)} | O={counters['O']} R={counters['R']}")

    print("\nSelesai. Dataset siap pakai di:", dst.resolve())


if __name__ == "__main__":
    main()