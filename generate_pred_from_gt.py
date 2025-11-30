"""Copy ground-truth disparities into pred/ for a perfect-PSNR baseline.

This is a debugging utility: it mirrors `gt/<scene>/disp1.png` to
`pred/<scene>/disp1.png` so the evaluation script can be validated.
"""

from pathlib import Path
import shutil


SCENES = ("Art", "Dolls", "Reindeer")


def main() -> None:
    for scene in SCENES:
        src = Path("gt") / scene / "disp1.png"
        dst_dir = Path("pred") / scene
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / "disp1.png"
        shutil.copy2(src, dst)
        print(f"Copied {src} -> {dst}")


if __name__ == "__main__":
    main()
