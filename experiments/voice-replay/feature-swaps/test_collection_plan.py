"""Metadata-only collection draft tests, with synthetic text and no WAVs."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import collection_plan as plan
from manifest_metadata import entry_commitment


def fixture():
    words = ["word" + chr(97 + i // 26) + chr(97 + i % 26) for i in range(180)]
    rows = [f"p{i:03d}\tFixture {word}." for i, word in enumerate(words)]
    return dict(fit=rows[:60], diagnostic=rows[60:132], final=rows[132:]), ["fixture", *words]


class CollectionPlanTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.lines, self.vocabulary = fixture()

    def build(self, prior=None):
        return plan.build_plan(self.lines, self.vocabulary, "toy-fixture", prior)

    def test_exact_split_reverse_roles_and_commitments(self):
        drafts, summary = self.build()
        self.assertEqual(summary["drafts"], 6)
        self.assertEqual(drafts, self.build()[0])
        self.assertIs(summary["authorization"], False)
        self.assertFalse(summary["prior_metadata_supplied"])
        self.assertEqual({name: summary["coverage"][name]["fully_covered_prompts"]
                          for name in plan.SIZES}, plan.SIZES)
        fw, rv = [drafts[f"training/{d}.json"] for d in ("deep-to-bright", "bright-to-deep")]
        self.assertEqual(fw["reserved"], rv["reserved"])
        self.assertEqual(len(fw["reserved"]), 48)
        self.assertTrue(all(set(r) == {"id", "text"} for r in fw["reserved"]))
        self.assertEqual(len(fw["training"]), 60)
        for a, b in zip(fw["training"], rv["training"]):
            self.assertEqual((a["id"], a["source_text"]), (b["id"], b["source_text"]))
            self.assertEqual((a["source"], a["target"]), (b["target"], b["source"]))
            self.assertEqual(a["source_text"], a["target_text"])
        receipt = drafts["plan-receipt.json"]
        for name, group in (("diagnostic", "diagnostic"), ("custodian", "reserved")):
            a, b = [drafts[f"{name}/{d}.json"][group]
                    for d in ("deep-to-bright", "bright-to-deep")]
            self.assertEqual(len(a), 72 if name == "diagnostic" else 48)
            for x, y in zip(a, b):
                self.assertEqual(x["id"], y["id"])
                self.assertEqual((x["source"], x["target"]), (y["target"], y["source"]))
        self.assertTrue(all(doc["authorization"] is False for doc in drafts.values()))
        for name, rows in self.lines.items():
            self.assertEqual(receipt["split_entries"][name],
                             [entry_commitment(*row.split("\t")) for row in rows])
        for name, h in receipt["draft_sha256"].items():
            self.assertEqual(h, hashlib.sha256(plan.encoded(drafts[name])).hexdigest())
        before = receipt["plan_sha256"]
        self.lines["diagnostic"][0] = "p060\tFixture newword."
        self.vocabulary.append("newword")
        after = self.build()[0]["plan-receipt.json"]
        self.assertNotEqual(before, after["plan_sha256"])
        self.assertNotEqual(receipt["split_entries"]["diagnostic"], after["split_entries"]["diagnostic"])
        self.assertEqual(receipt["split_entries"]["final"], after["split_entries"]["final"])

    def test_duplicate_invalid_and_coverage_refusals(self):
        for replacement in ("P000\tUnique wordzz.", "private-id\tFixture wordaa!",
                            "p060\tFixture wordaa 2", "p060\tprivate\tmalformed",
                            "../escape\tFixture wordci.", "p060\tPrivate\0word"):
            original = self.lines["diagnostic"][0]
            self.lines["diagnostic"][0] = replacement
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                self.build()
            self.lines["diagnostic"][0] = original
        with self.assertRaises(ValueError):
            self.build(["old-id\tFixture wordaa 42"])  # lexical collision, trainer key differs
        with self.assertRaises(ValueError):
            self.build(["P000\tUnrelated words"])
        self.lines["final"].pop()
        with self.assertRaises(ValueError):
            self.build()
        self.lines, self.vocabulary = fixture()
        self.vocabulary.remove("wordaa")
        with self.assertRaises(plan.CoverageError) as exc:
            self.build()
        self.assertEqual(exc.exception.counts["fit"]["fully_covered_prompts"], 59)
        self.assertEqual(exc.exception.counts["diagnostic"]["fully_covered_prompts"], 72)

    def test_portable_recording_ids(self):
        for name in ["CON", "PRN", "AUX", "NUL",
                     *[f"{prefix}{n}" for prefix in ("COM", "LPT") for n in range(10)]]:
            for variant in (name, name.lower(), name.title()):
                self.lines["fit"][0] = f"{variant}\tFixture wordaa."
                with self.subTest(identifier=variant), self.assertRaises(ValueError):
                    self.build()
        for name in ("CON1", "NUL-x", "com10", "LPT10", "aux_", "prn_1"):
            self.lines["fit"][0] = f"{name}\tFixture wordaa."
            with self.subTest(identifier=name):
                drafts, _ = self.build()
                self.assertEqual(drafts["training/deep-to-bright.json"]["training"][0]["source"],
                                 f"recordings/deep/{name}.wav")

    def test_near_duplicate_flag_no_substitution(self):
        common = "the quick brown fox jumps over a lazy green"
        self.lines["fit"][0] = f"p000\t{common} dog."
        self.lines["diagnostic"][0] = f"p060\t{common} cat."
        self.vocabulary.extend(common.split()+["dog", "cat"])
        drafts, summary = self.build(["prior-id\tAn isolated old prompt"])
        self.assertTrue(summary["prior_metadata_supplied"])
        self.assertEqual(summary["possible_lexical_duplicate_pairs"], 1)
        self.assertEqual(drafts["plan-receipt.json"]["possible_lexical_duplicates"],
                         [[["fit", "p000"], ["diagnostic", "p060"]]])
        self.assertEqual(drafts["training/deep-to-bright.json"]["training"][0]["source_text"],
                         f"{common} dog.")
        self.assertEqual(drafts["diagnostic/deep-to-bright.json"]["diagnostic"][0]["source_text"],
                         f"{common} cat.")

    def test_atomic_publication_and_no_overwrite(self):
        drafts, _ = self.build()
        valid = self.root/"valid"
        plan.publish_package(valid, drafts)
        first = (valid/"plan/plan-receipt.json").read_bytes()
        with self.assertRaises(FileExistsError):
            plan.publish_package(valid, drafts)
        self.assertEqual((valid/"plan/plan-receipt.json").read_bytes(), first)
        empty = self.root/"existing"
        empty.mkdir()
        with self.assertRaises(FileExistsError):
            plan.publish_package(empty, drafts)
        failed = self.root/"failed"
        original = plan.write_doc
        calls = []
        def broken(path, doc):
            calls.append(path)
            if len(calls) == 3:
                raise OSError("synthetic failure")
            original(path, doc)
        with patch("collection_plan.write_doc", side_effect=broken), self.assertRaises(OSError):
            plan.publish_package(failed, drafts)
        self.assertFalse(failed.exists())

    def test_cli_stdlib_private_output_and_bounded_input(self):
        script = Path(plan.__file__)
        args = [sys.executable, "-S", str(script)]
        for name, rows in self.lines.items():
            path = self.root/(name+".tsv")
            path.write_text("\n".join(rows), encoding="utf-8")
            args.extend(["--"+name, str(path)])
        dictionary = self.root/"dictionary.txt"
        dictionary.write_text("\n".join(self.vocabulary), encoding="utf-8")
        args.extend(["--vocabulary", str(dictionary), "--provenance", "private-label",
                     "--output", str(self.root/"out")])
        result = subprocess.run(args, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(json.loads(result.stdout)["authorization"])
        for private in ("Fixture", "private-label", str(self.root), "p000"):
            self.assertNotIn(private, result.stdout+result.stderr)
        self.assertFalse((self.root/"out/plan/training/recordings").exists())
        self.assertTrue((self.root/"out/plan/custodian/deep-to-bright.json").is_file())
        bad = self.root/"fit.tsv"
        bad.write_bytes(b"x"*(plan.LIMIT+1))
        args[-1] = str(self.root/"bad")
        result = subprocess.run(args, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root/"bad").exists())
        self.assertNotIn(str(self.root), result.stderr)

    def test_unauthorized_drafts_rejected_without_audio_reads(self):
        # Exercise actual entry points with no waveform files; a fake numeric
        # receipt is used only to reach the reserved authorization check.
        import training_cli
        import evaluation_preflight
        drafts, _ = self.build()
        output = self.root/"bundle"
        plan.publish_package(output, drafts)
        folder = output/"plan"
        direction, provenance = "deep-to-bright", "toy-fixture"
        train_path = folder/f"training/{direction}.json"
        with patch("training_cli.pcm16", side_effect=AssertionError("audio accessed")) as probe:
            with self.assertRaisesRegex(ValueError, "invalid manifest"):
                training_cli.read_training(train_path, direction, True)
            probe.assert_not_called()
        raw = self.root/"raw.json"
        raw.write_bytes(b"{}")
        envelope = self.root/"env.json"
        envelope.write_bytes(plan.encoded(dict(version="authorized-trajectory-v2",
                                               direction=direction, authorization=True,
                                               provenance=provenance, profile={})))
        entries = drafts["plan-receipt.json"]["split_entries"]
        fake_pcm = [[hashlib.sha256(f"synthetic-{i}-{j}".encode()).hexdigest()
                     for j in range(2)] for i in range(60)]
        receipt = self.root/"receipt.json"
        receipt.write_bytes(plan.encoded(dict(
            version="paired-split-receipt-v1", direction=direction,
            authorization="operator attested; not verified", training_pairs=60,
            profile_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
            provenance_sha256=hashlib.sha256(provenance.encode()).hexdigest(),
            training_entries=entries["fit"], reserved_entries=sorted(entries["final"]),
            training_pcm_sha256=fake_pcm)))
        with patch("profile_cli.validate", return_value={"ratio": 1.2}), patch(
                "evaluation_preflight.pcm16", side_effect=AssertionError("audio accessed")) as probe:
            with self.assertRaisesRegex(ValueError, "invalid reserved manifest"):
                evaluation_preflight.preflight(receipt, hashlib.sha256(receipt.read_bytes()).hexdigest(),
                                               raw, envelope, folder/f"custodian/{direction}.json")
            probe.assert_not_called()
