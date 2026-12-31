"""Diagnostic-only prospective snapshot execution. Private metadata, not authorization.

The renderer receives only immutable source PCM and numeric profile bytes.
This Python callback boundary is not a sandbox or independent-process isolation.
No final execution, quality threshold, model selection, file access or promotion.
Hash inequality proves only distinct committed entries/PCM bytes, not distinct
normalized prompts, actors or verified diagnostic roles. The existing preflight
receipt is phase-agnostic. External split/role/custody and code/environment
qualification remain required; the policy's labels do not supply that evidence.
"""
import hashlib
import json
import math
import re
from statistics import fmean

DIRECTIONS = ("deep-to-bright", "bright-to-deep")
SIZES = {"diagnostic": 72, "final": 48}
# Match the existing preflight PCM bounds (16 kHz mono signed little-endian PCM16).
MIN_BYTES, MAX_BYTES, MAX_TOTAL_BYTES = 1280, 960000, 102000000


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def exact(value, fields):
    return type(value) is dict and set(value) == set(fields)


def hex_digest(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def unique_object(rows):
    obj = dict(rows)
    require(len(obj) == len(rows), "duplicate policy field")
    return obj


def invalid_constant(_):
    raise ValueError("nonfinite policy token")


def inventory_commitment(manifest_sha256, inventory):
    return digest(json.dumps({"reserved_manifest_sha256": manifest_sha256,
                              "reserved_inventory": inventory},
                             sort_keys=True, separators=(",", ":")).encode("ascii"))


def _validate_policy(raw, expected, *, matched):
    require(type(raw) is bytes and 0 < len(raw) <= 128000 and hex_digest(expected)
            and digest(raw) == expected, "policy hash mismatch")
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object,
                     parse_constant=invalid_constant)
    fields = ("version", "direction", "profile_sha256", "diagnostic", "final", "metrics")
    version = "paired-diagnostic-policy-v1"
    if matched:
        fields += ("implementations",)
        version = "matched-diagnostic-policy-v2"
    require(exact(doc, fields)
            and doc["version"] == version
            and doc["direction"] in DIRECTIONS and hex_digest(doc["profile_sha256"]),
            "invalid diagnostic policy")
    if matched:
        roles = doc["implementations"]
        require(exact(roles, ("candidate", "control", "scorer"))
                and all(hex_digest(h) for h in roles.values())
                and len(set(roles.values())) == 3, "invalid implementation commitments")
    metrics = doc["metrics"]
    require(type(metrics) is list and 1 <= len(metrics) <= 16
            and all(type(m) is str and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", m) for m in metrics)
            and len(set(metrics)) == len(metrics), "invalid metric contract")
    entries, pcm, receipts, manifests, snapshots = set(), set(), set(), set(), set()
    for phase, count in SIZES.items():
        split = doc[phase]
        require(exact(split, ("receipt_sha256", "reserved_manifest_sha256",
                              "reserved_inventory", "reserved_snapshot_sha256")),
                "invalid phase commitment")
        for field, seen in (("receipt_sha256", receipts), ("reserved_manifest_sha256", manifests),
                            ("reserved_snapshot_sha256", snapshots)):
            h = split[field]
            require(hex_digest(h) and h not in seen, "duplicate or invalid phase digest")
            seen.add(h)
        inventory = split["reserved_inventory"]
        require(type(inventory) is list and len(inventory) == count, "invalid phase size")
        for row in inventory:
            require(exact(row, ("entry_sha256", "source_pcm_sha256", "target_pcm_sha256")),
                    "invalid phase row")
            entry = row["entry_sha256"]
            require(hex_digest(entry) and entry not in entries, "overlapping entry commitments")
            entries.add(entry)
            for role in ("source_pcm_sha256", "target_pcm_sha256"):
                h = row[role]
                require(hex_digest(h) and h not in pcm, "overlapping PCM commitments")
                pcm.add(h)
        require(inventory_commitment(split["reserved_manifest_sha256"], inventory)
                == split["reserved_snapshot_sha256"], "phase inventory hash mismatch")
    return doc


def validate_policy(raw, expected):
    return _validate_policy(raw, expected, matched=False)


def valid_pcm(raw):
    return (type(raw) is bytes and MIN_BYTES <= len(raw) <= MAX_BYTES
            and len(raw) % 2 == 0 and any(raw))


def finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, ValueError):
        return False


def _load_panel(policy, load_snapshot):
    split = policy["diagnostic"]
    result = load_snapshot(split["receipt_sha256"], split["reserved_snapshot_sha256"],
                           split["reserved_manifest_sha256"])
    require(type(result) is tuple and len(result) == 3, "invalid loader result")
    report, profile, pairs = result
    require(exact(report, ("version", "receipt_sha256", "profile_sha256", "direction",
                           "reserved_pairs", "reserved_manifest_sha256", "reserved_inventory",
                           "reserved_snapshot_sha256", "verified"))
            and report["version"] == "paired-preflight-v2"
            and report["verified"] == "local snapshots only; no evaluation"
            and report["direction"] == policy["direction"]
            and type(report["reserved_pairs"]) is int
            and report["reserved_pairs"] == SIZES["diagnostic"]
            and report["profile_sha256"] == policy["profile_sha256"]
            and all(report[k] == v for k, v in split.items()), "diagnostic report mismatch")
    require(type(profile) is bytes and 0 < len(profile) <= 8000000
            and digest(profile) == policy["profile_sha256"],
            "diagnostic profile mismatch")
    require(type(pairs) is tuple and len(pairs) == SIZES["diagnostic"],
            "diagnostic pair count mismatch")
    total, source_total = 0, 0
    for pair, row in zip(pairs, split["reserved_inventory"]):
        require(type(pair) is tuple and len(pair) == 3, "invalid immutable pair")
        entry, source, target = pair
        require(type(entry) is str and entry == row["entry_sha256"]
                and valid_pcm(source) and valid_pcm(target)
                and digest(source) == row["source_pcm_sha256"]
                and digest(target) == row["target_pcm_sha256"], "diagnostic pair mismatch")
        source_total += len(source)
        total += len(source) + len(target)
        require(total <= MAX_TOTAL_BYTES, "diagnostic sample budget exceeded")
    return split, profile, pairs, source_total


def _render_panel(pairs, profile, source_total, render_source):
    # Render the complete validated source panel before any scoring callback
    # receives a target. A later render cannot get feedback from an earlier score.
    outputs, output_total = [], 0
    for pair in pairs:
        source = pair[1]
        rendered = render_source(source, profile)
        require(valid_pcm(rendered) and len(rendered) == len(source), "invalid diagnostic render")
        output_total += len(rendered)
        require(output_total <= source_total, "diagnostic render budget exceeded")
        outputs.append(rendered)
    require(output_total == source_total, "diagnostic render length mismatch")
    return tuple(outputs)


def _checked_scores(names, score_pair, source, rendered, target):
    row = score_pair(source, rendered, target)
    require(exact(row, names)
            and all(finite_number(v) for v in row.values()),
            "invalid diagnostic metrics")
    # Copy immediately: a scoring callback may reuse a mutable dictionary.
    return dict(row)


def _means(values):
    try:
        means = {name: fmean(rows) for name, rows in values.items()}
    except (OverflowError, ValueError) as exc:
        raise ValueError("invalid diagnostic means") from exc
    require(all(math.isfinite(v) for v in means.values()), "invalid diagnostic means")
    return means


def run_diagnostic(phase, policy_raw, policy_sha256, load_snapshot, render_source, score_pair):
    """Execute an externally pinned *diagnostic* panel, not a final gate.

    load_snapshot(receipt_sha256, snapshot_sha256, manifest_sha256) must call the separately
    authorized preflight snapshot loader. It returns (report, profile_bytes,
    tuple of (entry_sha256, source_pcm_bytes, target_pcm_bytes)).
    render_source(source_pcm_bytes, profile_bytes) returns PCM16 bytes.
    score_pair(source_pcm_bytes, rendered_pcm_bytes, target_pcm_bytes) returns
    exactly the finite numeric metric keys pinned in the policy. All source
    renders complete and pass the byte/length checks before the first score
    callback sees a target. No threshold is interpreted here; means summarize
    the full diagnostic panel only.
    """
    require(type(phase) is str and phase == "diagnostic", "only diagnostic phase is implemented")
    policy = validate_policy(policy_raw, policy_sha256)
    split, profile, pairs, source_total = _load_panel(policy, load_snapshot)
    outputs = _render_panel(pairs, profile, source_total, render_source)
    names = tuple(policy["metrics"])
    values = {name: [] for name in names}
    for (_, source, target), rendered in zip(pairs, outputs):
        row = _checked_scores(names, score_pair, source, rendered, target)
        for name in names:
            values[name].append(row[name])
    means = _means(values)
    return {"version": "paired-diagnostic-execution-v1", "policy_sha256": policy_sha256,
            "receipt_sha256": split["receipt_sha256"], "profile_sha256": policy["profile_sha256"],
            "snapshot_sha256": split["reserved_snapshot_sha256"], "direction": policy["direction"],
            "diagnostic_pairs": SIZES["diagnostic"], "metric_means": means,
            "authorization": False, "status": "diagnostic summary only; no acceptance or final access"}


def run_matched_diagnostic(phase, policy_raw, policy_sha256, load_snapshot, registry):
    """Summarize two source-only variants on one diagnostic snapshot.

    A v2 policy pins three distinct external implementation commitments:
    candidate renderer, control renderer, and a shared metric callback. The
    trusted caller provides exactly those digest-to-callable mappings. A
    registry match is not code hashing, attestation, sandboxing or rights
    verification; independent custody must establish the actual bindings.
    Both render panels must finish before any target is passed to the scorer.
    No final execution, thresholds, selection or promotion is implemented.
    """
    require(type(phase) is str and phase == "diagnostic", "only diagnostic phase is implemented")
    policy = _validate_policy(policy_raw, policy_sha256, matched=True)
    roles = policy["implementations"]
    require(exact(registry, roles.values())
            and all(callable(cb) for cb in registry.values()),
            "implementation registry mismatch")
    candidate, control, score = (registry[roles[role]]
                                 for role in ("candidate", "control", "scorer"))
    require(len({id(candidate), id(control), id(score)}) == 3,
            "duplicate implementation callbacks")
    # Capture the validated references before invoking any external callback.
    split, profile, pairs, source_total = _load_panel(policy, load_snapshot)
    candidate_outputs = _render_panel(pairs, profile, source_total, candidate)
    control_outputs = _render_panel(pairs, profile, source_total, control)
    names = tuple(policy["metrics"])
    values = {role: {name: [] for name in names}
              for role in ("candidate", "control", "candidate_minus_control")}
    for (_, source, target), a, b in zip(pairs, candidate_outputs, control_outputs):
        first = _checked_scores(names, score, source, a, target)
        second = _checked_scores(names, score, source, b, target)
        for name in names:
            delta = first[name] - second[name]
            require(finite_number(delta), "invalid diagnostic metric delta")
            values["candidate"][name].append(first[name])
            values["control"][name].append(second[name])
            values["candidate_minus_control"][name].append(delta)
    means = {role: _means(rows) for role, rows in values.items()}
    return {"version": "matched-diagnostic-execution-v2", "policy_sha256": policy_sha256,
            "receipt_sha256": split["receipt_sha256"], "profile_sha256": policy["profile_sha256"],
            "snapshot_sha256": split["reserved_snapshot_sha256"], "direction": policy["direction"],
            "diagnostic_pairs": SIZES["diagnostic"], "implementations": dict(roles),
            "metric_means": means, "authorization": False,
            "status": "matched diagnostic summary only; no acceptance or final access"}
