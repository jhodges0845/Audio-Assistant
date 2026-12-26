"""Shared text commitment format for local research manifests."""
import hashlib
import json
import re


def key(s):
    if type(s) is not str or len(s) > 1000:
        raise ValueError("invalid text")
    k = " ".join(re.findall(r"\w+", s.casefold()))
    if not k:
        raise ValueError("empty text")
    return k


def entry_commitment(id_, text):
    payload = json.dumps([id_, key(text)], ensure_ascii=False,
                         separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()
