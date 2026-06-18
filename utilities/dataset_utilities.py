from pathlib import Path
from PIL import Image
import pandas as pd

DATA_ROOT = Path("hateful_memes")
RAW_DIR = DATA_ROOT


def pick_text(row):
    for key in ["text", "caption", "sentence"]:
        if key in row and isinstance(row[key], str):
            return row[key]
    raise KeyError("Kein Textfeld gefunden. Erwartet text oder caption.")

def resolve_image_path(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None

    candidate = Path(str(value))

    if candidate.is_absolute() and candidate.exists():
        return candidate

    candidates = [
        DATA_ROOT / candidate,
        RAW_DIR / candidate,
        Path.cwd() / candidate,
    ]

    if not str(candidate).startswith("img/"):
        candidates.extend([
            DATA_ROOT / "img" / candidate.name,
            RAW_DIR / "img" / candidate.name,
        ])

    for path in candidates:
        if path.exists():
            return path.resolve()

    return None

def pick_image_source(row):
    if "image" in row and row["image"] is not None:
        resolved = resolve_image_path(row["image"])
        if resolved is not None:
            return resolved

    if "img" in row:
        resolved = resolve_image_path( row["img"])
        if resolved is not None:
            return resolved

    if "image_path" in row and row["image_path"] is not None:
        resolved = resolve_image_path(row["image_path"])
        if resolved is not None:
            return resolved

    raise FileNotFoundError(
        f"Bilddatei im Datensatz nicht gefunden. row id={row.get('id', 'unknown')}, "
        f"image={row.get('image', None)}, img={row.get('img', None)}, image_path={row.get('image_path', None)}"
    )

def load_image_rgb(image_source):
    if isinstance(image_source, Image.Image):
        return image_source.convert("RGB")
    if isinstance(image_source, dict) and "path" in image_source and image_source["path"]:
        return Image.open(image_source["path"]).convert("RGB")
    return Image.open(image_source).convert("RGB")