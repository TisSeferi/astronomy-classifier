import csv
import subprocess
import sys
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"

SDSS_SQL_URL = "https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch"

FETCH_PER_CLASS = 1000

# different sky region from original data (ra 150-220) to avoid duplicates
QUERIES = {
    "GALAXY": f"""
        SELECT TOP {FETCH_PER_CLASS} s.ra, s.dec, s.class
        FROM SpecObj s
        WHERE s.class = 'GALAXY'
          AND s.zWarning = 0
          AND s.ra BETWEEN 30 AND 100
          AND s.dec BETWEEN -10 AND 20
    """,
    "STAR": f"""
        SELECT TOP {FETCH_PER_CLASS} s.ra, s.dec, s.class
        FROM SpecObj s
        WHERE s.class = 'STAR'
          AND s.zWarning = 0
          AND s.ra BETWEEN 30 AND 100
          AND s.dec BETWEEN -10 AND 20
    """,
    "QSO": f"""
        SELECT TOP {FETCH_PER_CLASS} s.ra, s.dec, s.class
        FROM SpecObj s
        WHERE s.class = 'QSO'
          AND s.zWarning = 0
          AND s.ra BETWEEN 30 AND 100
          AND s.dec BETWEEN -10 AND 20
    """,
}

CSV_MAP = {
    "GALAXY": DATA_ROOT / "galaxies.csv",
    "STAR": DATA_ROOT / "stars.csv",
    "QSO": DATA_ROOT / "quasars.csv",
}


def fetch_objects(cls: str, sql: str) -> list[dict]:
    print(f"Querying SDSS for {cls}...")
    resp = requests.get(SDSS_SQL_URL, params={"cmd": sql, "format": "csv"}, timeout=30)
    resp.raise_for_status()

    rows = []
    lines = resp.text.strip().splitlines()
    # skip comment lines that SDSS sometimes returns before the header
    reader = csv.DictReader(l for l in lines if not l.startswith("#"))
    for row in reader:
        rows.append({"ra": row["ra"], "dec": row["dec"], "class": cls})
    print(f"  Got {len(rows)} new {cls} objects")
    return rows


def append_to_csv(csv_path: Path, rows: list[dict]) -> None:
    with open(csv_path, "a", newline="") as f:
        for row in rows:
            f.write(f",{row['ra']},{row['dec']},{row['class']}\n")


def main():
    for cls, sql in QUERIES.items():
        rows = fetch_objects(cls, sql)
        if rows:
            append_to_csv(CSV_MAP[cls], rows)

    print("\nDownloading new images...")
    subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "download_dataset.py")], check=True)

    print("\nRe-splitting dataset...")
    subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "split_dataset.py")], check=True)

    print("\nDone! Re-run src/train.py to train on the expanded dataset.")


if __name__ == "__main__":
    main()
