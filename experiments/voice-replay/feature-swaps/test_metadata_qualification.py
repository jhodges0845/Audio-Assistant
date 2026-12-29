"""Synthetic-only tests for strict metadata screen. No recording access."""
import hashlib
import json
import unittest

import metadata_qualification as m
from collection_plan import SIZES, digest, parse_rows, encoded


def fixture():
    rows = [f"p{i:03d}\tFixture word{chr(97+i//26)}{chr(97+i%26)}." for i in range(180)]
    lines = dict(fit=rows[:60], diagnostic=rows[60:132], final=rows[132:])
    p = "synthetic-qualification"
    splits = {name: parse_rows(lines[name], n) for name, n in SIZES.items()}
    h = m.sha
    doc = dict(version="paired-metadata-review-v1", review_evidence_sha256=h("review"),
               provenance=p, candidate_sha256=digest(dict(provenance=p, splits=splits)),
               source_provenance_evidence_sha256=h("source-provenance"),
               history_review_evidence_sha256=h("history-review"),
               history_complete_reviewed=True,
               voice_use_evidence={
                   role: dict(actor_sha256=h(role), scope_evidence_sha256=h(role+"scope"),
                              scopes=sorted(m.SCOPE)) for role in ("deep","bright")},
               prior_actor_sha256=[h("old-actor")],
               history_sources={"corpus-a":dict(evidence_sha256=h("source"),
                                                  prompts=[m.prompt_fingerprint("Old text only.")])})
    return lines, p, doc


class QualificationTests(unittest.TestCase):
    def setUp(self):
        self.lines, self.provenance, self.doc = fixture()

    def rebind(self):
        self.doc["candidate_sha256"] = digest(dict(provenance=self.provenance,
            splits={n:parse_rows(self.lines[n], c) for n,c in SIZES.items()}))

    def screen(self, expected=None, sources=None, raw=None):
        if raw is None: raw = encoded(self.doc)
        return m.screen(self.lines, self.provenance, raw,
                        expected or hashlib.sha256(raw).hexdigest(),
                        sources if sources is not None else ["corpus-a"])

    def test_pass_never_authorizes(self):
        result = self.screen()
        self.assertIs(result["authorization"], False)
        self.assertEqual(result["screened_prompts"], 180)
        self.assertEqual(result["history_prompt_rows"], 1)
        self.assertNotIn("Fixture", json.dumps(result))

    def test_receipt_pinned_and_duplicate_fields(self):
        with self.assertRaisesRegex(ValueError, "unpinned"):
            self.screen(expected=m.sha("wrong"))
        raw=encoded(self.doc).replace(b'"version":', b'"version":"shadow","version":', 1)
        with self.assertRaisesRegex(ValueError, "duplicate receipt"):
            self.screen(raw=raw)

    def test_missing_history_or_scope_fails(self):
        for field in ("review_evidence_sha256", "source_provenance_evidence_sha256", "history_review_evidence_sha256",
                      "history_complete_reviewed", "history_sources", "prior_actor_sha256",
                      "voice_use_evidence", "candidate_sha256"):
            _,_,self.doc=fixture()
            self.doc.pop(field)
            with self.subTest(field=field), self.assertRaises(ValueError): self.screen()
        _,_,self.doc=fixture(); self.doc["history_complete_reviewed"]=False
        with self.assertRaises(ValueError): self.screen()
        _,_,self.doc=fixture(); self.doc["voice_use_evidence"]["deep"]["scopes"].remove("identity-use")
        with self.assertRaisesRegex(ValueError, "scope"): self.screen()

    def test_required_source_completeness(self):
        with self.assertRaisesRegex(ValueError, "coverage"): self.screen(sources=["corpus-a","corpus-b"])
        with self.assertRaisesRegex(ValueError, "expected history"): self.screen(sources=[])
        self.doc["history_sources"]["corpus-a"]["prompts"]=[]
        with self.assertRaisesRegex(ValueError, "historical prompt"): self.screen()

    def test_candidate_and_provenance_binding(self):
        self.lines["fit"][0]="p000\tChanged synthetic words."
        with self.assertRaisesRegex(ValueError, "candidate"): self.screen()
        self.rebind()
        self.doc["provenance"]="different"
        with self.assertRaisesRegex(ValueError, "provenance"): self.screen()

    def test_cross_id_exact_history_duplicate(self):
        self.doc["history_sources"]["corpus-a"]["prompts"]=[m.prompt_fingerprint("FIXTURE wordaa!")]
        with self.assertRaisesRegex(ValueError, "duplicate"): self.screen()

    def test_history_near_duplicate_hash_only(self):
        self.lines["fit"][0]="p000\tAlpha beta gamma delta epsilon."
        self.rebind()
        self.doc["history_sources"]["corpus-a"]["prompts"]=[m.prompt_fingerprint("Alpha beta gamma delta zeta.")]
        with self.assertRaisesRegex(ValueError, "duplicate"): self.screen()
        self.doc["history_sources"]["corpus-a"]["prompts"]=[m.prompt_fingerprint("Alpha beta gamma delta epsilon more.")]
        with self.assertRaisesRegex(ValueError, "duplicate"): self.screen()

    def test_between_splits_near_duplicate(self):
        self.lines["fit"][0]="p000\talpha beta gamma delta green"
        self.lines["diagnostic"][0]="p060\talpha beta gamma delta blue"
        self.rebind()
        with self.assertRaisesRegex(ValueError, "duplicate"): self.screen()

    def test_actor_reuse(self):
        self.doc["prior_actor_sha256"]=[self.doc["voice_use_evidence"]["deep"]["actor_sha256"]]
        with self.assertRaisesRegex(ValueError, "actor reuse"): self.screen()
        _,_,self.doc=fixture()
        self.doc["voice_use_evidence"]["bright"]["actor_sha256"]=self.doc["voice_use_evidence"]["deep"]["actor_sha256"]
        with self.assertRaisesRegex(ValueError, "actor reuse"): self.screen()

    def test_invalid_commitments(self):
        self.doc["history_sources"]["corpus-a"]["prompts"][0]["lexical_tokens_sha256"]=["bad"]
        with self.assertRaisesRegex(ValueError, "historical prompt"): self.screen()


if __name__ == "__main__":
    unittest.main()
