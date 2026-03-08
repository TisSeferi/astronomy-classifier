import random
import shutil
from pathlib import Path

random.seed(42)

DATA_ROOT = Path(__file__).resolve().parent.parent / "data"
CLASSES = ["GALAXY", "STAR", "QSO"]


def main() -> None:
    splits = ["train", "val", "test"]
    for split in splits:
        for cls in CLASSES:
            (DATA_ROOT / split / cls).mkdir(parents=True, exist_ok=True)

    for cls in CLASSES:
        images = sorted((DATA_ROOT / cls).glob("*.jpg"))
        random.shuffle(images)
        n = len(images)
        n_train = int(n * 0.70)
        n_val = int(n * 0.15)

        train_imgs = images[:n_train]
        val_imgs = images[n_train:n_train + n_val]
        test_imgs = images[n_train + n_val:]

        for img in train_imgs:
            shutil.move(str(img), DATA_ROOT / "train" / cls / img.name)
        for img in val_imgs:
            shutil.move(str(img), DATA_ROOT / "val" / cls / img.name)
        for img in test_imgs:
            shutil.move(str(img), DATA_ROOT / "test" / cls / img.name)

        print(f"{cls}: {len(train_imgs)} train, {len(val_imgs)} val, {len(test_imgs)} test")

    # clean up empty staging dirs
    for cls in CLASSES:
        cls_dir = DATA_ROOT / cls
        if cls_dir.exists() and not any(cls_dir.iterdir()):
            cls_dir.rmdir()

    print("Done.")


if __name__ == "__main__":
    main()
