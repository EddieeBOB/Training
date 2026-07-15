import csv
from pathlib import Path

COUNTS_PATH = Path(__file__).parent / "defect_counts.csv"
DEFECT_CLASSES = ["Damaged potato", "Defected potato", "Diseased-fungal potato", "Sprouted potato"]


def load_counts() -> dict:
    counts = {c: 0 for c in DEFECT_CLASSES}
    if COUNTS_PATH.exists():
        with open(COUNTS_PATH, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["class_name"] in counts:
                    counts[row["class_name"]] = int(row["count"])
    return counts


def save_counts(counts: dict):
    with open(COUNTS_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_name", "count"])
        for name in DEFECT_CLASSES:
            writer.writerow([name, counts.get(name, 0)])


def record_detections(class_names) -> dict:
    """Increment the tally for every non-'Potato' class name seen. A plain
    'Potato' detection is not a defect class and is silently ignored."""
    counts = load_counts()
    changed = False
    for name in class_names:
        if name in counts:
            counts[name] += 1
            changed = True
    if changed:
        save_counts(counts)
    return counts


def clear_counts():
    if COUNTS_PATH.exists():
        COUNTS_PATH.unlink()
