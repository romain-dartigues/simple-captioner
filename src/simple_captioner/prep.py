"""Prepare an image dataset for SD1.5 / SDXL LoRA or textual-inversion training.

Walks the dataset folder recursively and, in-place, does two things:

1. Drops images whose shortest visible side is below the model's recommended threshold
   (sd15 -> 512 px, sdxl -> 1024 px; tunable with `--min-side`).
   Any matching caption sidecar (`.txt`, `.caption`, `.tags`) is removed too.
2. Re-encodes images stored in formats most trainers reject (webp, bmp, gif, tiff, avif…)
   to either PNG (lossless, default) or JPEG.
   Already-trainable `.jpg` / `.jpeg` / `.png` files are left untouched when they pass the size check.

`--dry-run` reports what would change without touching disk.

Pillow-only; no torch / transformers / GPU — same fast-import niche as `cleanup.py`.
CLI registered as `simple-captioner-prep` in pyproject.toml.
"""

# stdlib
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser, BooleanOptionalAction
from logging import CRITICAL, DEBUG, basicConfig, getLogger
from pathlib import Path

# dependencies
from PIL import Image, ImageOps, UnidentifiedImageError

# project
from .common import DISTRIBUTION

logger = getLogger("caption_prep")

# Model -> recommended minimum length of the shortest visible side.
# Below this the trainer's aspect-ratio bucketer ends up upscaling, which adds nothing and only dilutes the dataset.
MODEL_MIN_SIDE = {
    "sd15": 512,
    "sdxl": 1024,
}

# Already trainable by every common SD trainer (kohya_ss, OneTrainer, sd-scripts):
# left alone unless the size check rejects them.
NATIVE_EXTENSIONS = (".jpg", ".jpeg", ".png")

# Pillow-readable formats we'll re-encode.
# Anything outside this list and NATIVE_EXTENSIONS is ignored (not our file).
CONVERT_EXTENSIONS = (
    ".webp", ".bmp", ".gif", ".tif", ".tiff", ".avif",
    ".jp2", ".jpe", ".jfif", ".jpx", ".heic", ".heif",
)

ALL_IMAGE_EXTENSIONS = NATIVE_EXTENSIONS + CONVERT_EXTENSIONS

# Caption sidecar extensions cleaned up when an image is removed. Covers the
# captioner's default (`txt`) plus the two most common community alternatives.
SIDECAR_EXTENSIONS = (".txt", ".caption", ".tags")

TARGET_FORMATS = {
    "png": "PNG",
    "jpg": "JPEG",
}


def _open_oriented(path: Path) -> Image.Image:
    """Open `path` and apply EXIF orientation so `img.size` matches what a viewer would render.
    Forces full decode via `load()` so corrupted files fail here rather than at save time."""
    img = Image.open(path)
    img.load()
    return ImageOps.exif_transpose(img)


def _prepare_for_save(img: Image.Image, target_format: str) -> Image.Image:
    """Coerce the image's mode into something the target encoder accepts.

    JPEG has no alpha — composite RGBA / LA / palette-with-transparency onto white so transparency doesn't render
    as solid black.
    PNG handles every mode Pillow writes natively."""
    if target_format == "JPEG":
        if img.mode in ("RGBA", "LA"):
            bg = Image.new("RGB", img.size, (255, 255, 255))
            bg.paste(img, mask=img.split()[-1])
            return bg
        if img.mode == "P":
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[-1])
            return bg
        if img.mode != "RGB":
            return img.convert("RGB")
        return img
    if img.mode in ("RGB", "RGBA", "L", "LA", "P"):
        return img
    return img.convert("RGBA")


def _save(img: Image.Image, dest: Path, target_format: str) -> None:
    if target_format == "JPEG":
        img.save(dest, format="JPEG", quality=95, subsampling=0, optimize=True)
    else:
        img.save(dest, format="PNG", optimize=True)


def _find_sidecars(image_path: Path) -> list[Path]:
    return [
        sidecar
        for ext in SIDECAR_EXTENSIONS
        if (sidecar := image_path.with_suffix(ext)).is_file()
    ]


def _remove_small(path: Path, w: int, h: int, min_side: int, dry_run: bool) -> str:
    sidecars = _find_sidecars(path)
    verb = "would remove" if dry_run else "remove"
    suffix = "" if not sidecars else f" + {len(sidecars)} sidecar(s)"
    logger.info("%s small %dx%d (min=%d): %s%s", verb, w, h, min_side, path, suffix)
    if dry_run:
        return "removed_small"
    for sidecar in sidecars:
        try:
            sidecar.unlink()
        except OSError as e:
            logger.error("sidecar unlink failed: %s (%s)", sidecar, e)
    try:
        path.unlink()
    except OSError as e:
        logger.error("unlink failed: %s (%s)", path, e)
        return "error"
    return "removed_small"


def _convert(
    img: Image.Image, path: Path, w: int, h: int, target_format: str, target_ext: str, dry_run: bool
) -> str:
    dest = path.with_suffix("." + target_ext)
    # Different-basename collision: refuse rather than clobber a sibling.
    # Same-path can't happen here — NATIVE_EXTENSIONS short-circuits earlier.
    if dest.exists() and dest != path:
        logger.warning("target already exists, skipping conversion: %s -> %s", path, dest)
        return "error"

    verb = "would convert" if dry_run else "convert"
    logger.info("%s %dx%d %s -> %s", verb, w, h, path, dest)
    if dry_run:
        return "converted"

    try:
        out = _prepare_for_save(img, target_format)
        _save(out, dest, target_format)
    except (OSError, ValueError) as e:
        logger.error("encode failed for %s (%s)", path, e)
        return "error"
    try:
        path.unlink()
    except OSError as e:
        logger.error("source unlink failed: %s (%s)", path, e)
    return "converted"


def _process_file(
    path: Path,
    min_side: int,
    target_format: str,
    target_ext: str,
    dry_run: bool,
) -> str:
    """Process a single image. Returns one of:
    `"kept"`, `"removed_small"`, `"converted"`, `"error"`."""
    try:
        img = _open_oriented(path)
    except (UnidentifiedImageError, OSError) as e:
        logger.warning("unreadable, skipping: %s (%s)", path, e)
        return "error"

    w, h = img.size
    if min(w, h) < min_side:
        return _remove_small(path, w, h, min_side, dry_run)
    if path.suffix.lower() in NATIVE_EXTENSIONS:
        logger.debug("keep %s (%dx%d)", path, w, h)
        return "kept"
    return _convert(img, path, w, h, target_format, target_ext, dry_run)


def _walk_images(folder: Path) -> list[Path]:
    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in ALL_IMAGE_EXTENSIONS
    )


def _build_parser() -> ArgumentParser:
    p = ArgumentParser(
        prog="simple-captioner-prep",
        description=(
            "Prepare an image dataset for SD1.5 / SDXL LoRA or textual-inversion training. "
            "Drops images smaller than the model's recommended shortest-side threshold and re-encodes non-trainable"
            " formats (webp / bmp / tiff / gif / avif / ...) to PNG or JPEG. "
            "Operates in-place; use --dry-run first."
        ),
        formatter_class=ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("-q", "--quiet", action="store_const", const=0, default=2, dest="verbose")
    p.add_argument("-v", "--verbose", action="count")
    p.add_argument("-V", "--version", action="version", version=DISTRIBUTION.version)

    p.add_argument("folder", help="Dataset folder; walked recursively. A single image file is also accepted.")
    p.add_argument(
        "--model",
        choices=tuple(MODEL_MIN_SIDE),
        default="sdxl",
        help="Target training model. Sets the default minimum shortest-side threshold.",
    )
    p.add_argument(
        "--min-side",
        type=int,
        default=None,
        help="Override the model's default minimum shortest-side (pixels).",
        metavar="PX",
    )
    p.add_argument(
        "--convert-to",
        choices=tuple(TARGET_FORMATS),
        default="png",
        help="Target format for non-trainable image conversion.",
    )
    p.add_argument(
        "--dry-run",
        dest="dry_run",
        action=BooleanOptionalAction,
        default=False,
        help="Report would-be removals / conversions without touching any file.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    log_level = min(max(CRITICAL - args.verbose * 10, DEBUG), CRITICAL)
    basicConfig(
        format="%(asctime)s [%(levelname)s %(name)s] %(message)s",
        datefmt="%F %T",
        level=log_level,
    )
    getLogger("caption_prep").setLevel(log_level)

    folder = Path(args.folder)
    if not folder.exists():
        logger.error("path not found: %s", folder)
        return 2

    min_side = args.min_side if args.min_side is not None else MODEL_MIN_SIDE[args.model]
    target_format = TARGET_FORMATS[args.convert_to]
    target_ext = args.convert_to

    if folder.is_file():
        if folder.suffix.lower() not in ALL_IMAGE_EXTENSIONS:
            logger.error("not a recognized image extension: %s", folder)
            return 2
        targets = [folder]
    else:
        targets = _walk_images(folder)

    logger.warning(
        "%s %s (model=%s min_side=%d convert_to=%s)%s",
        "scanning" if args.dry_run else "preparing",
        folder, args.model, min_side, args.convert_to,
        " [dry-run]" if args.dry_run else "",
    )

    counts = {"kept": 0, "removed_small": 0, "converted": 0, "error": 0}
    for path in targets:
        result = _process_file(
            path,
            min_side=min_side,
            target_format=target_format,
            target_ext=target_ext,
            dry_run=args.dry_run,
        )
        counts[result] = counts.get(result, 0) + 1

    verb = "would" if args.dry_run else "did"
    logger.warning(
        "%s prep %d files: %d kept, %d removed (too small), %d converted, %d errors",
        verb, len(targets),
        counts["kept"], counts["removed_small"], counts["converted"], counts["error"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
