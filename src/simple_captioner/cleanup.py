"""Post-process caption files to trim repetition loops.

VL models occasionally get stuck in tight loops ("a cat. a cat. a cat. ..."),
even with `repetition_penalty` and `no_repeat_ngram_size` set at generation
time. This module is the cleanup safety net for captions that escaped those
guards.

`clean_caption(text)` is the library entry point. The module also exposes a
CLI (`simple-captioner-cleanup FOLDER`) registered as a console script in
pyproject.toml. Deliberately stdlib-only — no torch / transformers — so it
loads instantly under nohup/tmux and can be run on machines without a GPU.
"""

# stdlib
import logging
import re
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser, BooleanOptionalAction
from logging import CRITICAL, DEBUG, basicConfig, getLogger
from pathlib import Path

# project
from .common import DISTRIBUTION

logger = getLogger("caption_cleanup")

DEFAULT_MAX_NGRAM_SIZE = 20
DEFAULT_MAX_REPEATS = 2
DEFAULT_MAX_SENTENCE_REPEATS = 1

# Lookbehind splits on sentence terminators while keeping the terminator with
# the preceding sentence. Captions rarely have inline abbreviations that would
# trip this up, and the cost of an occasional over-split (e.g. "Dr.") is one
# extra "sentence" — sentence dedup only acts on exact matches anyway.
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _normalize_sentence_key(sentence: str) -> str:
    """Match sentences case- and whitespace-insensitively for dedup."""
    return re.sub(r"\s+", " ", sentence).strip().lower()


def collapse_consecutive_sentences(text: str, max_repeats: int = DEFAULT_MAX_SENTENCE_REPEATS) -> str:
    """Drop runs of consecutive sentences whose normalized form is identical
    beyond `max_repeats` copies. Preserves original casing / spacing of the
    kept copies."""
    if max_repeats < 1:
        max_repeats = 1
    parts = _SENT_SPLIT.split(text)
    kept: list[str] = []
    prev_key: str | None = None
    run = 0
    for part in parts:
        key = _normalize_sentence_key(part)
        if not key:
            kept.append(part)
            prev_key = None
            run = 0
            continue
        if key == prev_key:
            run += 1
            if run > max_repeats:
                continue
        else:
            prev_key = key
            run = 1
        kept.append(part)
    return " ".join(kept)


def collapse_ngram_repeats(
    words: list[str],
    max_ngram_size: int = DEFAULT_MAX_NGRAM_SIZE,
    max_repeats: int = DEFAULT_MAX_REPEATS,
) -> list[str]:
    """At each position, scan from the *shortest* n-gram up. The first
    length k whose window words[i:i+k] is followed by another copy of
    itself triggers a count of how many copies repeat consecutively. If
    that count exceeds `max_repeats`, keep only `max_repeats` copies and
    jump past the rest.

    Shortest-first picks the minimal repeating unit: "ab ab ab ab" is
    detected as the 1-gram pair ("ab", k=2) repeating, not the 2-gram
    ("abab", k=4) repeating half as often. Catches both tight 1-word
    loops ("blue blue blue...") and longer phrase loops
    ("a cat sits. a cat sits. ...")."""
    if max_repeats < 1:
        max_repeats = 1
    if max_ngram_size < 1:
        return list(words)

    out: list[str] = []
    n = len(words)
    i = 0
    while i < n:
        collapsed = False
        limit = min(max_ngram_size, (n - i) // 2)
        for k in range(1, limit + 1):
            window = words[i : i + k]
            if words[i + k : i + 2 * k] != window:
                continue
            reps = 2
            j = i + 2 * k
            while j + k <= n and words[j : j + k] == window:
                reps += 1
                j += k
            if reps > max_repeats:
                out.extend(words[i : i + k * max_repeats])
                # If a partial copy of the same window follows (the generator
                # was cut off mid-cycle, e.g. "...quality, no light source"),
                # consume that prefix too so the run ends on a clean boundary.
                partial_len = min(k - 1, n - j)
                if partial_len > 0 and words[j : j + partial_len] == window[:partial_len]:
                    j += partial_len
                i = j
                collapsed = True
                break
        if not collapsed:
            out.append(words[i])
            i += 1
    return out


def _trim_trailing_partial_block(blocks: list[str]) -> list[str]:
    """If the last block is a strict word-level prefix of some earlier block
    in the list, drop it. Handles the "generator was cut off mid-phrase"
    case: the comma cycle was "..., no light source quality, no light
    source type, ..., no light source quality, **no light source**" — the
    trailing block has the same first few words as a cycle entry but is
    missing its suffix, so block-level equality doesn't catch it.

    Conservative: only fires when the trailing block is strictly shorter
    than an earlier match (proper prefix) and the line has at least four
    blocks. Both guards keep this from chewing up legitimate single-word
    tail phrases on short lines."""
    if len(blocks) < 4:
        return blocks
    last_words = blocks[-1].split()
    if not last_words:
        return blocks
    for earlier in blocks[:-1]:
        earlier_words = earlier.split()
        if len(earlier_words) > len(last_words) and earlier_words[: len(last_words)] == last_words:
            return blocks[:-1]
    return blocks


def collapse_comma_block_repeats(
    text: str,
    max_ngram_size: int = DEFAULT_MAX_NGRAM_SIZE,
    max_repeats: int = DEFAULT_MAX_REPEATS,
) -> str:
    """Per-line: split on commas, run the n-gram collapser on the resulting
    phrase list, rejoin with ', '. Catches loops whose repeating unit is a
    multi-word phrase that the word-level pass can't see — when the cycle
    expressed in words exceeds max_ngram_size.

    A common VL-model failure mode looks like
    "..., X1, X2, ..., X11, X1, X2, ..., X11, X1, X2, ..., X11, ..." —
    an 11-phrase cycle inside a single comma-chain (~44 words). Word-level
    n-gram collapse misses it at any reasonable max_ngram_size; treating
    each comma-block as one unit shrinks the cycle to 11 tokens which
    fits comfortably.

    Per-line scoping keeps unrelated sections (e.g. a separate paragraph)
    from accidentally being merged together."""
    out_lines: list[str] = []
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        nl = line[len(body) :]
        if "," not in body:
            out_lines.append(line)
            continue
        stripped = body.lstrip()
        leading = body[: len(body) - len(stripped)]
        blocks = [b.strip() for b in stripped.split(",")]
        collapsed = collapse_ngram_repeats(
            blocks,
            max_ngram_size=max_ngram_size,
            max_repeats=max_repeats,
        )
        if collapsed == blocks:
            out_lines.append(line)
            continue
        # The line had a cycle the n-gram pass collapsed; aggressively trim a
        # truncated trailing block whose words prefix an earlier block.
        collapsed = _trim_trailing_partial_block(collapsed)
        out_lines.append(leading + ", ".join(collapsed) + nl)
    return "".join(out_lines)


def clean_caption(
    text: str,
    max_ngram_size: int = DEFAULT_MAX_NGRAM_SIZE,
    max_repeats: int = DEFAULT_MAX_REPEATS,
    max_sentence_repeats: int = DEFAULT_MAX_SENTENCE_REPEATS,
) -> str:
    """Three-pass cleanup, ordered coarse-to-fine. Each pass narrows the
    scope of what counts as a "unit":

    1. Sentence pass — collapses consecutive duplicate sentences
       ("Foo. Foo. Foo. Foo." -> "Foo.").
    2. Comma-block pass — splits each line on commas and collapses cyclic
       repeats in the phrase list ("X1, X2, ..., X11, X1, X2, ..."
       -> two cycles kept). Critical for the open-ended-enumeration
       failure mode that survives the word-level pass.
    3. Word pass — catches whatever remains
       ("blue eyes blue eyes blue eyes" -> "blue eyes blue eyes")."""
    if not text:
        return text
    deduped = collapse_consecutive_sentences(text, max_repeats=max_sentence_repeats)
    deduped = collapse_comma_block_repeats(
        deduped,
        max_ngram_size=max_ngram_size,
        max_repeats=max_repeats,
    )
    words = deduped.split()
    if not words:
        return deduped.strip()
    collapsed = collapse_ngram_repeats(
        words,
        max_ngram_size=max_ngram_size,
        max_repeats=max_repeats,
    )
    return " ".join(collapsed)


def _process_file(
    path: Path,
    max_ngram_size: int,
    max_repeats: int,
    max_sentence_repeats: int,
    dry_run: bool,
    backup_ext: str | None,
) -> tuple[bool, int, int]:
    """Returns (changed, before_chars, after_chars). On dry-run never writes."""
    try:
        original = path.read_text(encoding="utf-8")
    except OSError as e:
        logger.error("read failed: %s (%s)", path, e)
        return False, 0, 0
    cleaned = clean_caption(
        original,
        max_ngram_size=max_ngram_size,
        max_repeats=max_repeats,
        max_sentence_repeats=max_sentence_repeats,
    )
    if cleaned == original:
        return False, len(original), len(original)
    delta = len(original) - len(cleaned)
    logger.info(
        "%s: %d -> %d chars (-%d, -%.1f%%)",
        path,
        len(original),
        len(cleaned),
        delta,
        100.0 * delta / max(1, len(original)),
    )
    if dry_run:
        logger.debug("# File: %s\n%s\n", path, cleaned)
        return True, len(original), len(cleaned)
    if backup_ext:
        backup = path.with_suffix(path.suffix + ("." + backup_ext.lstrip(".")))
        try:
            backup.write_text(original, encoding="utf-8")
        except OSError as e:
            logger.error("backup failed (%s), skipping rewrite of %s", e, path)
            return False, len(original), len(original)
    try:
        path.write_text(cleaned, encoding="utf-8")
    except OSError as e:
        logger.error("write failed: %s (%s)", path, e)
        return False, len(original), len(original)
    return True, len(original), len(cleaned)


def _build_parser() -> ArgumentParser:
    p = ArgumentParser(
        prog="simple-captioner-cleanup",
        description=(
            "Trim repetition loops out of generated caption files. "
            "Stdlib-only; no model needed. Walks a folder recursively for "
            "files matching the chosen extension."
        ),
        formatter_class=ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("-q", "--quiet", action="store_const", const=0, default=2, dest="verbose")
    p.add_argument("-v", "--verbose", action="count")
    p.add_argument("-V", "--version", action="version", version=DISTRIBUTION.version)

    p.add_argument("folder", help="Folder to walk recursively for caption files.")
    p.add_argument(
        "--extension",
        default="txt",
        help="Extension of caption files (without the leading dot).",
        metavar="EXT",
    )
    p.add_argument(
        "--max-ngram-size",
        type=int,
        default=DEFAULT_MAX_NGRAM_SIZE,
        help="Largest n-gram length checked for repetition.",
        metavar="INT",
    )
    p.add_argument(
        "--max-repeats",
        type=int,
        default=DEFAULT_MAX_REPEATS,
        help="Max consecutive copies of any n-gram kept (extras are dropped).",
        metavar="INT",
    )
    p.add_argument(
        "--max-sentence-repeats",
        type=int,
        default=DEFAULT_MAX_SENTENCE_REPEATS,
        help="Max consecutive copies of any sentence kept.",
        metavar="INT",
    )
    p.add_argument(
        "--dry-run",
        dest="dry_run",
        action=BooleanOptionalAction,
        default=False,
        help="Print the changes that would be made without rewriting any file.",
    )
    p.add_argument(
        "--backup-ext",
        default="",
        help="If non-empty, save a sibling backup before rewriting (e.g. 'bak' -> 'foo.txt.bak').",
        metavar="EXT",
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
    logging.getLogger("caption_cleanup").setLevel(log_level)

    folder = Path(args.folder)
    if not folder.exists():
        logger.error("folder not found: %s", folder)
        return 2
    if not folder.is_dir():
        logger.warning("not a directory: %s", folder)
        _process_file(
            folder,
            max_ngram_size=args.max_ngram_size,
            max_repeats=args.max_repeats,
            max_sentence_repeats=args.max_sentence_repeats,
            dry_run=args.dry_run,
            backup_ext=args.backup_ext or None,
        )
        return 0

    ext = args.extension.lstrip(".").strip() or "txt"
    pattern = f"*.{ext}"

    changed = 0
    scanned = 0
    saved = 0
    for path in sorted(folder.rglob(pattern)):
        if not path.is_file():
            continue
        scanned += 1
        was_changed, before, after = _process_file(
            path,
            max_ngram_size=args.max_ngram_size,
            max_repeats=args.max_repeats,
            max_sentence_repeats=args.max_sentence_repeats,
            dry_run=args.dry_run,
            backup_ext=args.backup_ext or None,
        )
        if was_changed:
            changed += 1
            saved += before - after

    action = "would clean" if args.dry_run else "cleaned"
    logger.warning(
        "%s %d/%d caption files (saved %d chars)",
        action,
        changed,
        scanned,
        saved,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
