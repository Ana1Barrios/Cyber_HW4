"""HW5 Member 5: figure with one malware image per family (for the report).

Takes the first image of each family from client 1 in the image manifest.
Run from the repository root:
    python member5_report/make_sample_images.py
Output: reports/figures_hw5/sample_images.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures_hw5" / "sample_images.png"


def main():
    manifest = pd.read_csv(ROOT / "malware_images" / "image_manifest.csv")
    client1 = manifest[manifest["client"] == "client1"]
    families = sorted(client1["family"].unique())

    fig, axes = plt.subplots(1, len(families), figsize=(11, 2.6))
    for ax, family in zip(axes, families):
        row = client1[client1["family"] == family].iloc[0]       # first sample
        img = Image.open(ROOT / row["image_path"]).convert("L")
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)              # byte value = grey level
        ax.set_title("%s\n(%s)" % (family, row["sample_id"]), fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    print("saved", OUT)


if __name__ == "__main__":
    main()
