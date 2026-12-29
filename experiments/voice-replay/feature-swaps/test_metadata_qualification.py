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



class IndependentPairTests(unittest.TestCase):
    def setUp(self):
        self.a, self.pa, self.da = fixture()
        self.b, self.pb, self.db = fixture()
        self.b = {n: [r.replace("Fixture word", "Second token") for r in rows]
                  for n, rows in self.b.items()}
        for role in ("deep", "bright"):
            self.db["voice_use_evidence"][role]["actor_sha256"] = m.sha("second-"+role)
        self.rebind()

    def rebind(self):
        for lines, provenance, doc in ((self.a, self.pa, self.da), (self.b, self.pb, self.db)):
            doc["candidate_sha256"] = digest(dict(provenance=provenance,
                splits={name: parse_rows(lines[name], c) for name,c in SIZES.items()}))

    def specs(self):
        out = []
        for lines, provenance, doc in ((self.a, self.pa, self.da), (self.b, self.pb, self.db)):
            raw = encoded(doc)
            out.append(dict(lines=lines, provenance=provenance, raw_receipt=raw,
                            expected_sha256=hashlib.sha256(raw).hexdigest()))
        return out

    def run_screen(self, specs=None, sources=None):
        return m.screen_independent_pairs(self.specs() if specs is None else specs,
                                          ["corpus-a"] if sources is None else sources)

    def test_360_prompts_four_actors_always_unauthorized(self):
        result = self.run_screen()
        self.assertEqual(result["screened_prompts"], 360)
        self.assertEqual(result["screened_pairs"], 2)
        self.assertEqual(result["distinct_actor_commitments"], 4)
        self.assertIs(result["authorization"], False)
        self.assertNotIn("Fixture", json.dumps(result))
        self.assertNotIn("Second", json.dumps(result))

    def test_exact_two_pinned_receipts(self):
        a,b = self.specs()
        for specs in ([], [a], [a,b,a]):
            with self.assertRaisesRegex(ValueError, "two independently"):
                self.run_screen(specs)
        b["expected_sha256"] = m.sha("wrong")
        with self.assertRaisesRegex(ValueError, "unpinned"):
            self.run_screen([a,b])

    def test_shared_history_review_and_source_scope(self):
        self.db["history_review_evidence_sha256"] = m.sha("different history review")
        with self.assertRaisesRegex(ValueError, "incompatible reviewed history"):
            self.run_screen()
        self.db["history_review_evidence_sha256"] = self.da["history_review_evidence_sha256"]
        self.db["history_sources"]["corpus-a"]["evidence_sha256"] = m.sha("different evidence")
        with self.assertRaisesRegex(ValueError, "incompatible reviewed history"):
            self.run_screen()
        self.db["history_sources"]["corpus-a"]["evidence_sha256"] = self.da["history_sources"]["corpus-a"]["evidence_sha256"]
        self.db["history_sources"]["corpus-a"]["prompts"] = [m.prompt_fingerprint("Other past prompt.")]
        with self.assertRaisesRegex(ValueError, "incompatible reviewed history"):
            self.run_screen()

    def test_incompatible_actor_history(self):
        self.db["prior_actor_sha256"] = [m.sha("different prior actor")]
        with self.assertRaisesRegex(ValueError, "incompatible reviewed history"):
            self.run_screen()

    def test_individual_receipt_prerequisites_not_bypassed(self):
        self.db["history_complete_reviewed"] = False
        with self.assertRaisesRegex(ValueError, "provenance/history"):
            self.run_screen()
        self.db["history_complete_reviewed"] = True
        self.db["voice_use_evidence"]["deep"]["scopes"].remove("identity-use")
        with self.assertRaisesRegex(ValueError, "scope"):
            self.run_screen()

    def test_cross_pair_actor_reuse(self):
        self.db["voice_use_evidence"]["deep"]["actor_sha256"] = self.da["voice_use_evidence"]["bright"]["actor_sha256"]
        # Each pair independently passes; pair-level screening catches reuse.
        for spec in self.specs():
            self.assertFalse(m.screen(required_sources=["corpus-a"], **spec)["authorization"])
        with self.assertRaisesRegex(ValueError, "cross-pair actor reuse"):
            self.run_screen()

    def test_cross_pair_exact_prompt_with_new_id(self):
        self.b["final"][0] = "cross-pair-test\tFixture wordaa!"
        self.rebind()
        for spec in self.specs():
            self.assertFalse(m.screen(required_sources=["corpus-a"], **spec)["authorization"])
        with self.assertRaisesRegex(ValueError, "cross-pair exact or near"):
            self.run_screen()

    def test_cross_pair_near_prompt(self):
        self.a["fit"][0] = "a-new\tAlpha beta gamma delta epsilon."
        self.b["diagnostic"][0] = "b-new\tAlpha beta gamma delta zeta."
        self.rebind()
        for spec in self.specs():
            self.assertFalse(m.screen(required_sources=["corpus-a"], **spec)["authorization"])
        with self.assertRaisesRegex(ValueError, "cross-pair exact or near"):
            self.run_screen()



if __name__ == "__main__":
    unittest.main()
