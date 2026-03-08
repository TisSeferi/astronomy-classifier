from pathlib import Path

import pandas as pd
import requests

VALID_CLASSES = {"STAR", "GALAXY", "QSO"}

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"
CSV_FILES = [
    DATA_ROOT / "galaxies.csv",
    DATA_ROOT / "stars.csv",
    DATA_ROOT / "quasars.csv",
]


def main() -> None:
    frames = []
    for csv_path in CSV_FILES:
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing CSV file: {csv_path}")
        frames.append(pd.read_csv(csv_path, skiprows=1))

    df = pd.concat(frames, ignore_index=True)
    required = {"ra", "dec", "class"}
    if not required.issubset(df.columns):
        raise ValueError("CSV must include columns: ra, dec, class")

    for cls in VALID_CLASSES:
        (DATA_ROOT / cls).mkdir(parents=True, exist_ok=True)

    for i, row in df.iterrows():
        label = str(row.get("class", "")).strip().upper()
        if label not in VALID_CLASSES:
            print(f"Skipped {i}: unsupported class '{label}'")
            continue

        ra = row["ra"]
        dec = row["dec"]
        # 224x224 to match model input size
        url = (
            "https://skyserver.sdss.org/dr17/SkyServerWS/ImgCutout/getjpeg"
            f"?ra={ra}&dec={dec}&scale=0.2&width=224&height=224"
        )
        out_path = DATA_ROOT / label / f"{i}.jpg"

        if out_path.exists():
            continue

        try:
            resp = requests.get(url, timeout=10)
            resp.raise_for_status()
            out_path.write_bytes(resp.content)
            print(f"Downloaded {i} {label}")
        except Exception as exc:
            print(f"Failed {i}: {exc}")


if __name__ == "__main__":
    main()
