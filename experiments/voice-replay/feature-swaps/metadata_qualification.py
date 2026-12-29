"""Metadata-only eligibility screening; never authorizes acquisition, training or audio.

Requires an externally reviewed, independently pinned receipt. Hashes and
operator assertions do not establish truth, consent or historical completeness.
No prior transcript, recording, or reserved audio is read by this module.
"""
import hashlib
import json
import re

from collection_plan import SIZES, digest, parse_rows, unique_rows, tokens, possible_duplicates
from manifest_metadata import key

MAX_HISTORY = 10000
MAX_TOKENS = 100
MAX_RECEIPT_BYTES = 32 * 1024 * 1024
SCOPE = frozenset(("recording", "voice-conversion", "identity-use",
                   "model-training", "commercial-use", "output", "retention"))


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def is_hash(v):
    return type(v) is str and re.fullmatch("[0-9a-f]{64}", v) is not None and v != "0" * 64


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def exact_fields(doc, fields):
    return type(doc) is dict and set(doc) == set(fields)


def unique_hash_list(value, *, nonempty=True):
    return (type(value) is list and (bool(value) or not nonempty)
            and all(is_hash(v) for v in value) and len(set(value)) == len(value))


def no_duplicate_keys(pairs):
    doc = {}
    for k, v in pairs:
        require(k not in doc, "duplicate receipt field")
        doc[k] = v
    return doc


def invalid_constant(_):
    raise ValueError("invalid receipt constant")


def prompt_fingerprint(text):
    """Deterministic, unsalted hash commitments; not anonymization."""
    seq = tokens(text)
    require(0 < len(seq) <= MAX_TOKENS, "unsupported token count")
    return {"normalized_sha256": sha(key(text)),
            "lexical_tokens_sha256": [sha(t) for t in seq]}


def valid_prompt(row):
    return (exact_fields(row, ("normalized_sha256", "lexical_tokens_sha256"))
            and is_hash(row["normalized_sha256"])
            and type(row["lexical_tokens_sha256"]) is list
            and 0 < len(row["lexical_tokens_sha256"]) <= MAX_TOKENS
            and all(is_hash(x) for x in row["lexical_tokens_sha256"]))


def one_edit(a, b):
    """One token insertion/deletion/substitution, including equal sequences."""
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) <= 1
    if len(a) > len(b):
        a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    return a[i:] == b[i+1:]


def conflict(a, b, aset, bset):
    if a["normalized_sha256"] == b["normalized_sha256"]:
        return True
    seq1, seq2 = a["lexical_tokens_sha256"], b["lexical_tokens_sha256"]
    if seq1 == seq2:
        return True
    common = len(aset & bset)
    union = len(aset) + len(bset) - common
    # Same lexical threshold as collection_plan; additionally flag tiny edits.
    return (5 * common >= 4 * union
            or min(len(seq1), len(seq2)) >= 4
            and one_edit(seq1, seq2))


def screen(lines, provenance, raw_receipt, expected_sha256, required_sources):
    """Check an explicit external review record against candidate metadata.

    The independently obtained expected digest and required source IDs must
    not be inferred from the receipt under review. The caller is responsible
    for verifying the external evidence, not merely generating a receipt.
    This function is deliberately separate from #20 draft creation.
    """
    require(type(raw_receipt) is bytes and 0 < len(raw_receipt) <= MAX_RECEIPT_BYTES
            and is_hash(expected_sha256)
            and hashlib.sha256(raw_receipt).hexdigest() == expected_sha256,
            "unpinned or invalid review receipt")
    doc = json.loads(raw_receipt.decode("utf-8"), object_pairs_hook=no_duplicate_keys,
                     parse_constant=invalid_constant)
    require(exact_fields(doc, ("version", "review_evidence_sha256", "provenance",
                              "candidate_sha256", "source_provenance_evidence_sha256",
                              "history_review_evidence_sha256",
                              "history_complete_reviewed", "voice_use_evidence",
                              "prior_actor_sha256", "history_sources"))
            and doc["version"] == "paired-metadata-review-v1"
            and type(provenance) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,159}", provenance)
            and doc["provenance"] == provenance
            and is_hash(doc["review_evidence_sha256"])
            and is_hash(doc["source_provenance_evidence_sha256"])
            and is_hash(doc["history_review_evidence_sha256"])
            and doc["history_complete_reviewed"] is True,
            "missing externally reviewed provenance/history")
    require(type(lines) is dict and set(lines) == set(SIZES), "invalid split")
    splits = {name: parse_rows(lines[name], n) for name, n in SIZES.items()}
    all_rows = [r for name in SIZES for r in splits[name]]
    unique_rows(all_rows)
    require(doc["candidate_sha256"] == digest({"provenance": provenance, "splits": splits}),
            "review not bound to candidate")
    require(type(required_sources) is list and bool(required_sources)
            and all(type(x) is str and re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", x)
                    for x in required_sources)
            and len(set(required_sources)) == len(required_sources),
            "missing expected history sources")
    sources = doc["history_sources"]
    require(type(sources) is dict and set(sources) == set(required_sources),
            "incomplete history source coverage")
    prior = []
    for source in sources.values():
        require(exact_fields(source, ("evidence_sha256", "prompts"))
                and is_hash(source["evidence_sha256"])
                and type(source["prompts"]) is list and bool(source["prompts"])
                and len(prior) + len(source["prompts"]) <= MAX_HISTORY
                and all(valid_prompt(r) for r in source["prompts"]),
                "missing or invalid historical prompt commitments")
        prior.extend(source["prompts"])
    old_actors = doc["prior_actor_sha256"]
    require(unique_hash_list(old_actors), "missing historical actor commitments")
    voices = doc["voice_use_evidence"]
    require(type(voices) is dict and set(voices) == {"deep", "bright"},
            "missing voice-use evidence")
    current = []
    for v in voices.values():
        require(exact_fields(v, ("actor_sha256", "scope_evidence_sha256", "scopes"))
                and is_hash(v["actor_sha256"]) and is_hash(v["scope_evidence_sha256"])
                and type(v["scopes"]) is list and all(type(x) is str for x in v["scopes"])
                and len(v["scopes"]) == len(SCOPE) and set(v["scopes"]) == SCOPE,
                "missing reviewed voice-use scope")
        current.append(v["actor_sha256"])
    require(len(set(current)) == 2 and not set(current) & set(old_actors),
            "historical or within-pair actor reuse")
    # Keep existing planner warnings as hard stops in this strict screen.
    require(possible_duplicates(splits, [])[1] == 0, "candidate lexical duplicate")
    candidate = [prompt_fingerprint(r["text"]) for r in all_rows]
    reviewed = [(r, set(r["lexical_tokens_sha256"])) for r in prior]
    for a in candidate:
        aset = set(a["lexical_tokens_sha256"])
        require(not any(conflict(a, b, aset, bset) for b, bset in reviewed),
                "exact or near historical/candidate prompt duplicate")
        reviewed.append((a, aset))
    return {"version": "paired-metadata-screen-v1",
            "review_sha256": expected_sha256, "candidate_sha256": doc["candidate_sha256"],
            "screened_prompts": len(candidate), "history_prompt_rows": len(prior),
            "history_source_count": len(sources), "authorization": False,
            "status": "metadata predicates passed; external evidence and rights not independently verified"}



def screen_independent_pairs(pairs, required_sources):
    """Screen exactly two 60/72/48 pairs with a common reviewed history.

    Each pair supplies lines, provenance, raw_receipt, and an independently
    obtained expected_sha256. Both pinned receipts must commit to exactly
    the same historical review, sources, and actor commitments. This
    detects four-actor and cross-pair text overlap, not actual identity,
    authorization, acoustic freshness or semantic/phonetic independence.
    """
    fields = ("lines", "provenance", "raw_receipt", "expected_sha256")
    require(type(pairs) in (tuple, list) and len(pairs) == 2
            and all(exact_fields(pair, fields) for pair in pairs),
            "expected two independently pinned metadata receipts")
    results = [screen(pair["lines"], pair["provenance"], pair["raw_receipt"],
                      pair["expected_sha256"], required_sources) for pair in pairs]
    # Each receipt already passed the strict individual schema and digest.
    # Decode exactly those bytes, with the same duplicate-field checks.
    docs = [json.loads(pair["raw_receipt"].decode("utf-8"),
                       object_pairs_hook=no_duplicate_keys,
                       parse_constant=invalid_constant) for pair in pairs]
    shared = ("history_review_evidence_sha256", "history_sources",
              "prior_actor_sha256")
    require(all(docs[0][k] == docs[1][k] for k in shared),
            "incompatible reviewed history commitments")
    actors = [doc["voice_use_evidence"][role]["actor_sha256"]
              for doc in docs for role in ("deep", "bright")]
    require(len(set(actors)) == 4, "cross-pair actor reuse")
    rows = [[row for name in SIZES
             for row in parse_rows(pair["lines"][name], SIZES[name])]
            for pair in pairs]
    first = [(fp, set(fp["lexical_tokens_sha256"]))
             for fp in (prompt_fingerprint(row["text"]) for row in rows[0])]
    for row in rows[1]:
        fp = prompt_fingerprint(row["text"])
        token_set = set(fp["lexical_tokens_sha256"])
        require(not any(conflict(fp, other, token_set, other_set)
                        for other, other_set in first),
                "cross-pair exact or near prompt duplicate")
    return {"version": "paired-independent-metadata-screen-v1",
            "review_sha256": [r["review_sha256"] for r in results],
            "candidate_sha256": [r["candidate_sha256"] for r in results],
            "screened_pairs": 2, "screened_prompts": sum(map(len, rows)),
            "distinct_actor_commitments": len(set(actors)),
            "authorization": False,
            "status": "metadata predicates passed; external evidence and rights not independently verified"}
