# Repository Guidelines

## Project Structure & Module Organization
- `psnr_cal.py` runs PSNR evaluation across the three sample scenes.
- `gt/<Scene>/disp1.png` stores ground-truth disparity maps (Art, Dolls, Reindeer). Treat as read-only.
- `pred/<Scene>/disp1.png` should contain your generated disparity maps before running the script; keep naming, shape, and type aligned with ground truth.
- Add new scripts/utilities in the repo root or a new `tools/` directory; mirror the scene folder layout for any extra datasets.

## Build, Test, and Development Commands
- Optional venv: `python -m venv .venv && source .venv/bin/activate`.
- Install runtime deps: `pip install pillow numpy`.
- Run evaluation over bundled scenes: `python psnr_cal.py`. The script crops columns 1-250 and ignores zero-valued ground-truth pixels before computing PSNR.
- When experimenting, keep intermediate outputs out of `gt/`; write them to `pred/<Scene>/disp1.png` or a scratch folder.

## Coding Style & Naming Conventions
- Target Python 3.x with 4-space indents and PEP 8 defaults; prefer snake_case for functions/variables.
- Use NumPy operations for pixel math; convert images to float before metrics to avoid overflow.
- Image filenames follow `disp1.png`; if you add variants, suffix with scene and step (e.g., `disp1_art_refined.png`).

## Testing Guidelines
- Re-run `python psnr_cal.py` after changing disparity generation to confirm PSNR improvements.
- If you add modules, include lightweight tests with `pytest` under `tests/` (e.g., shape checks, mask handling). Sample: `pytest -q`.
- Log PSNR per scene so regressions are easy to spot; keep sample outputs small to commit.

## Commit & Pull Request Guidelines
- No existing git history here; use concise, imperative subjects (e.g., `Add census-based matcher`, `Improve PSNR masking`).
- In PRs, describe method changes and list PSNR before/after per scene, plus any new files added to `pred/`.
- Add brief reproduction steps (commands run, seeds, external data links) so reviewers can validate locally.
