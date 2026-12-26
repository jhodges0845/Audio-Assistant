"""Local text-only draft preparation; not an authorization or a recording tool."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unicodedata

from lexical_coverage import audit_lines, read_lines
from manifest_metadata import entry_commitment, key

SIZES = {"fit": 60, "diagnostic": 72, "final": 48}
ROLES = ("deep", "bright")
LIMIT = 1024 * 1024
RESERVED_ID = re.compile(r"(?:CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9])", re.IGNORECASE)


class CoverageError(ValueError):
    def __init__(self, counts):
        self.counts = counts
        super().__init__("incomplete lexical coverage")


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def tokens(text):
    return tuple(re.findall("[a-z']+", text.lower()))


def parse_rows(lines, expected=None):
    if (expected is not None and len(lines) != expected
            or not lines or len(lines) > 2000):
        raise ValueError("invalid prompt count")
    rows = []
    for line in lines:
        fields = line.split("\t")
        if len(fields) != 2:
            raise ValueError("invalid prompt row")
        identifier, text = fields
        if (not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", identifier)
                or RESERVED_ID.fullmatch(identifier)
                or not text.strip() or len(text) > 1000
                or any(unicodedata.category(c).startswith("C") for c in text)
                or expected is not None and not re.fullmatch(r"[A-Za-z '.,?!;:-]+", text)
                or not tokens(text)):
            raise ValueError("invalid prompt metadata")
        key(text)
        rows.append({"id": identifier, "text": text})
    return rows


def unique_rows(rows):
    # Check both the existing trainer's normalization and the aligner's
    # lexical tokenizer, plus case-insensitive IDs for portable filenames.
    ids, text_keys, token_keys = set(), set(), set()
    for row in rows:
        identifier = row["id"].casefold()
        t, lex = key(row["text"]), tokens(row["text"])
        if identifier in ids or t in text_keys or lex in token_keys:
            raise ValueError("duplicate ID or normalized text")
        ids.add(identifier)
        text_keys.add(t)
        token_keys.add(lex)


def possible_duplicates(splits, prior):
    """Conservative lexical flags only; never substitute, omit, or reassign rows."""
    labeled = [(name, row, set(tokens(row["text"])))
               for name, rows in splits.items() for row in rows]
    earlier = [("prior", row, set(tokens(row["text"]))) for row in prior]
    found, total = [], 0
    for i, (name, row, words) in enumerate(labeled):
        for other, candidate, other_words in labeled[:i] + earlier:
            union = words | other_words
            # Jaccard >= 0.8 (integer arithmetic); semantic duplicates can be missed.
            if 5 * len(words & other_words) >= 4 * len(union):
                total += 1
                if len(found) < 1000:
                    found.append([[other, candidate["id"]], [name, row["id"]]])
    return found, total


def pair(row, source, target):
    identifier, text = row["id"], row["text"]
    return {"id": identifier, "source": f"recordings/{source}/{identifier}.wav",
            "target": f"recordings/{target}/{identifier}.wav",
            "source_text": text, "target_text": text}


def build_plan(lines, vocabulary, provenance, prior_lines=None):
    """Build independent draft files in memory from explicit, unswapped splits."""
    if set(lines) != set(SIZES) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._-]{0,159}", provenance):
        raise ValueError("invalid split or opaque provenance")
    splits = {name: parse_rows(lines[name], count) for name, count in SIZES.items()}
    prior = parse_rows(prior_lines) if prior_lines is not None else []
    all_rows = [row for rows in splits.values() for row in rows]
    unique_rows(all_rows + prior)
    counts = {name: audit_lines(lines[name], vocabulary) for name in SIZES}
    if any(counts[name]["fully_covered_prompts"] != SIZES[name] for name in SIZES):
        raise CoverageError(counts)
    warnings, warning_count = possible_duplicates(splits, prior)

    drafts = {}
    for source, target in (ROLES, ROLES[::-1]):
        direction = f"{source}-to-{target}"
        drafts[f"training/{direction}.json"] = dict(
            version="paired-training-v1", authorization=False, direction=direction,
            provenance=provenance,
            training=[pair(row, source, target) for row in splits["fit"]],
            reserved=splits["final"])
        drafts[f"diagnostic/{direction}.json"] = dict(
            version="paired-diagnostic-plan-v1", authorization=False, direction=direction,
            diagnostic=[pair(row, source, target) for row in splits["diagnostic"]])
        drafts[f"custodian/{direction}.json"] = dict(
            version="paired-reserved-v1", authorization=False, direction=direction,
            reserved=[pair(row, source, target) for row in splits["final"]])
    # Bind normalized provenance and all ordered rows/roles/draft bytes. This is
    # a local integrity aid, not evidence that an owner or independent custodian
    # reviewed it, that timing is trustworthy, or that collection is allowed.
    drafts["plan-receipt.json"] = {
        "version": "paired-collection-draft-v1", "authorization": False,
        "plan_sha256": digest(dict(splits=splits, roles=ROLES, provenance=provenance,
                                   vocabulary=vocabulary, prior=prior_lines)),
        "split_entries": {
            name: [entry_commitment(row["id"], row["text"]) for row in rows]
            for name, rows in splits.items()},
        "draft_sha256": {path: digest(doc) for path, doc in drafts.items()},
        "coverage": counts, "prior_metadata_supplied": prior_lines is not None,
        "possible_lexical_duplicates": warnings,
        "possible_lexical_duplicate_pairs": warning_count,
        "duplicate_report_truncated": warning_count > len(warnings),
        "status": "draft only; consent, independence, review and acoustic eligibility not verified"}
    summary = {"drafts": len(drafts)-1, "coverage": counts,
               "possible_lexical_duplicate_pairs": warning_count,
               "prior_metadata_supplied": prior_lines is not None,
               "authorization": False}
    return drafts, summary


def write_doc(path, doc):
    # All names are generated by this module, not supplied filenames.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as file:
        file.write(encoded(doc))
        file.flush()
        os.fsync(file.fileno())


def publish_package(output, drafts):
    """Reserve a new directory, then publish a complete bundle in one rename.

    Only output/plan is a completed package. The caller must use a private
    parent directory and separately provision custodian access.
    """
    output = Path(output)
    output.mkdir(mode=0o700)  # Existing destinations, even empty ones, fail.
    stage = None
    try:
        stage = Path(tempfile.mkdtemp(prefix=".staging-", dir=output))
        for dirname in ("training", "diagnostic", "custodian"):
            (stage / dirname).mkdir(mode=0o700)
        for name, doc in drafts.items():
            write_doc(stage / name, doc)
        stage.rename(output / "plan")
    except BaseException:
        if stage is not None:
            shutil.rmtree(stage)
        output.rmdir()
        raise


class PrivateParser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "Invalid collection plan arguments; use --help.\n")


def main():
    parser = PrivateParser(description=__doc__)
    for name in SIZES:
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--provenance", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        lines = {name: read_lines(getattr(args, name), LIMIT) for name in SIZES}
        vocabulary = read_lines(args.vocabulary, 8 * LIMIT)
        prior = read_lines(args.prior, LIMIT) if args.prior is not None else None
        draft, summary = build_plan(lines, vocabulary, args.provenance, prior)
        publish_package(args.output, draft)
        print(json.dumps(summary, sort_keys=True))
    except CoverageError as exc:
        print(json.dumps({"drafts": 0, "coverage": exc.counts, "authorization": False},
                         sort_keys=True))
        sys.exit("Incomplete lexical coverage; no draft published.")
    except (ValueError, OSError, OverflowError):
        sys.exit("Invalid local collection metadata or destination; no draft published.")


if __name__ == "__main__":
    main()
