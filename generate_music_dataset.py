"""
Generate a synthetic sheet-music dataset for binary C-note recognition.

Creates:
  music_c_dataset/
    images/
      C/
      not_C/
    labels.csv

Each image contains one note on a five-line staff. The CSV records the
ground-truth pitch, clef, octave, and binary label.
"""

from pathlib import Path
import random
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

# -------------------- SETTINGS --------------------
TOTAL_IMAGES = 1000
OUTPUT_DIR = Path("music_c_dataset")
IMAGE_SIZE = (4.0, 2.5)
DPI = 100
SEED = 42

# Start with a balanced dataset: half C, half non-C.
# Pitches are scientific pitch notation (for example, C4 = middle C).
TREBLE_PITCHES = [
    "C4", "D4", "E4", "F4", "G4", "A4", "B4",
    "C5", "D5", "E5", "F5", "G5", "A5", "B5",
    "C6", "D3", "E3", "F3", "G3", "A3", "B3",
]
BASS_PITCHES = [
    "C2", "D2", "E2", "F2", "G2", "A2", "B2",
    "C3", "D3", "E3", "F3", "G3", "A3", "B3",
    "C4", "D4", "E4", "F4", "G4", "A4", "B4",
]

LETTERS = ["C", "D", "E", "F", "G", "A", "B"]
NATURAL_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def pitch_to_staff_step(pitch, clef):
    """Return diatonic half-space steps above the staff's bottom line."""
    letter = pitch[0]
    octave = int(pitch[1:])
    diatonic_number = octave * 7 + LETTERS.index(letter)

    # Bottom line: E4 in treble clef; G2 in bass clef.
    bottom_number = (4 * 7 + LETTERS.index("E")) if clef == "treble" \
                    else (2 * 7 + LETTERS.index("G"))
    return diatonic_number - bottom_number


def draw_note(ax, pitch, clef, rng):
    # Five staff lines; bottom line is y=0 and each line is 1 unit apart.
    for y in range(5):
        ax.plot([0.45, 3.75], [y, y], color="black", linewidth=1.0)

    # Label the clef in text. The note's vertical position follows that clef.
    clef_label = "TREBLE CLEF" if clef == "treble" else "BASS CLEF"
    ax.text(0.48, 5.15, clef_label, fontsize=7, family="DejaVu Sans",
            ha="left", va="center")

    step = pitch_to_staff_step(pitch, clef)
    x = rng.uniform(2.15, 2.75)
    y = step * 0.5

    # Draw ledger lines wherever the note lies beyond the five-line staff.
    if y < 0:
        ledger_ys = [v for v in range(-10, 1, 2) if v * 0.5 >= y - 0.01]
        for ledger_step in ledger_ys:
            ax.plot([x - 0.27, x + 0.27], [ledger_step * 0.5] * 2,
                    color="black", linewidth=0.9)
    elif y > 4:
        ledger_ys = [v for v in range(10, 2, -2) if v * 0.5 <= y + 0.01]
        for ledger_step in ledger_ys:
            ax.plot([x - 0.27, x + 0.27], [ledger_step * 0.5] * 2,
                    color="black", linewidth=0.9)

    # Vary notehead style: filled or open.
    open_note = rng.random() < 0.22
    note = Ellipse(
        (x, y), width=0.34, height=0.23, angle=-18,
        facecolor="white" if open_note else "black",
        edgecolor="black", linewidth=1.2
    )
    ax.add_patch(note)

    # Add a stem with randomized direction.
    stem_up = rng.random() < 0.5
    stem_x = x + (0.14 if stem_up else -0.14)
    stem_end = y + (2.6 if stem_up else -2.6)
    ax.plot([stem_x, stem_x], [y, stem_end], color="black", linewidth=1.1)

    # Slightly vary horizontal placement/visual presentation.
    ax.set_xlim(0.25, 3.95)
    ax.set_ylim(-2.8, 7.0)
    ax.set_aspect("auto")
    ax.axis("off")


def create_image(pitch, clef, filepath, rng):
    fig, ax = plt.subplots(figsize=IMAGE_SIZE, dpi=DPI)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    draw_note(ax, pitch, clef, rng)

    # Small variations in margins and image appearance.
    fig.subplots_adjust(
        left=rng.uniform(0.015, 0.04),
        right=rng.uniform(0.96, 0.99),
        top=rng.uniform(0.93, 0.98),
        bottom=rng.uniform(0.03, 0.07)
    )
    fig.savefig(filepath, dpi=DPI, facecolor="white")
    plt.close(fig)


def main():
    rng = random.Random(SEED)
    random.seed(SEED)

    c_dir = OUTPUT_DIR / "images" / "C"
    not_c_dir = OUTPUT_DIR / "images" / "not_C"
    c_dir.mkdir(parents=True, exist_ok=True)
    not_c_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    c_count = TOTAL_IMAGES // 2
    not_c_count = TOTAL_IMAGES - c_count

    examples = []
    for _ in range(c_count):
        clef = rng.choice(["treble", "bass"])
        pitch = rng.choice(["C3", "C4", "C5", "C6"] if clef == "treble"
                           else ["C2", "C3", "C4"])
        examples.append((pitch, clef, 1))

    for _ in range(not_c_count):
        clef = rng.choice(["treble", "bass"])
        pitch_pool = TREBLE_PITCHES if clef == "treble" else BASS_PITCHES
        pitch = rng.choice([p for p in pitch_pool if not p.startswith("C")])
        examples.append((pitch, clef, 0))

    rng.shuffle(examples)

    for index, (pitch, clef, is_c) in enumerate(examples, start=1):
        category = "C" if is_c else "not_C"
        folder = c_dir if is_c else not_c_dir
        filename = f"{category}_{index:04d}.png"
        image_path = folder / filename

        create_image(pitch, clef, image_path, rng)

        rows.append({
            "image_id": filename,
            "relative_image_path": str(image_path).replace("\\", "/"),
            "clef": clef,
            "pitch": pitch,
            "letter": pitch[0],
            "octave": int(pitch[1:]),
            "is_C": is_c,
            "class_name": category,
        })

    csv_path = OUTPUT_DIR / "labels.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"Finished! Generated {len(rows)} images.")
    print(f"C images: {c_count}")
    print(f"Non-C images: {not_c_count}")
    print(f"Dataset folder: {OUTPUT_DIR.resolve()}")
    print(f"Labels file: {csv_path.resolve()}")


if __name__ == "__main__":
    main()
