"""Technical non-speech fixture, no speech or external source."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from scipy.io import wavfile
from training_cli import align, manifest, train
from experimental_adapter import read_doc, render_model, validate

class TrainingTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.doc=dict(version="paired-training-v1",direction="deep-to-bright",authorization=True,provenance="synthetic-fixture",reserved=[dict(id="reserved",text="fixture held")],training=[])
        for k in range(3):
            t=np.arange(16000)/16000
            for side,f in (("source",115),("target",205)):
                y=10000*np.sin(2*np.pi*(f*t+2*np.sin((k+1)*t)))+.1*10000*np.sin(2*np.pi*2*f*t)
                wavfile.write(self.root/f"{side}{k}.wav",16000,y.astype(np.int16))
            self.doc["training"].append(dict(id=f"pair{k}",source=f"source{k}.wav",target=f"target{k}.wav",source_text=f"fixture {k}",target_text=f"fixture {k}"))
        self.path=self.root/"manifest.json"
    def save(self):
        self.path.write_text(json.dumps(self.doc))
    def cmd(self,*args,ok=True):
        result=subprocess.run([sys.executable,*map(str,args)],capture_output=True,text=True)
        self.assertEqual(result.returncode==0,ok,result.stderr)
        return result.stdout
    def test_alignment(self):
        from scipy.spatial.distance import cdist
        rng=np.random.default_rng(4)
        for n,m in [(1,3),(4,1),(4,6),(7,2),(5,5)]:
            a=(rng.normal(size=(n,3)),rng.normal(size=(n,2)))
            b=(rng.normal(size=(m,3)),rng.normal(size=(m,2)))
            cost=cdist(a[1],b[1],"sqeuclidean")/2
            cost+=2*abs(np.linspace(0,1,n)[:,None]-np.linspace(0,1,m))
            back=np.zeros((n,m),"uint8")
            for i in range(n):
                for j in range(m):
                    if not i and not j:continue
                    best=cost[i-1,j-1] if i and j else 1e30
                    direction=0
                    if i and cost[i-1,j]+.3<best:best=cost[i-1,j]+.3;direction=1
                    if j and cost[i,j-1]+.3<best:best=cost[i,j-1]+.3;direction=2
                    cost[i,j]+=best;back[i,j]=direction
            i,j=n-1,m-1
            indices=[[] for _ in range(n)]
            while i>=0 and j>=0:
                indices[i].append(j)
                k=back[i,j];i-=k!=2;j-=k!=1
            np.testing.assert_array_equal(align(a,b),np.stack([b[0][x].mean(0) for x in indices]))
    def test_manifest_refusal(self):
        self.save()
        with self.assertRaises(ValueError):manifest(self.path,"deep-to-bright",False)
        for field,value in [("id","reserved"),("source_text","mismatch"),("source","../outside.wav"),("source","source1.wav")]:
            old=self.doc["training"][0][field];self.doc["training"][0][field]=value;self.save()
            with self.assertRaises(ValueError):manifest(self.path,"deep-to-bright",True)
            self.doc["training"][0][field]=old
        self.save()
        profile=self.root/"profile.json"
        self.cmd("training_cli.py",self.path,profile,"--direction","deep-to-bright",ok=False)
        self.assertFalse(profile.exists())
        self.path.write_bytes(b" "*8_000_001)
        self.cmd("training_cli.py",self.path,profile,"--direction","deep-to-bright","--authorized",ok=False)
        self.assertFalse(profile.exists())
        self.save()
        (self.root/"target0.wav").write_bytes(b" "*970001)
        with self.assertRaises(ValueError):manifest(self.path,"deep-to-bright",True)
    def test_sample_budget_boundary(self):
        from unittest.mock import patch
        self.save()
        # Six one-second mono PCM files; scale the cap to cheaply test equality.
        with patch("training_cli.MAX_SAMPLES", 96000):
            _, pairs = manifest(self.path, "deep-to-bright", True)
            self.assertEqual(sum(len(wav) for pair in pairs for wav in pair), 96000)
        with patch("training_cli.MAX_SAMPLES", 95999):
            with self.assertRaisesRegex(ValueError, "training sample budget"):
                manifest(self.path, "deep-to-bright", True)
        from training_cli import MAX_SAMPLES
        self.assertEqual(MAX_SAMPLES, 51_000_000)

    def test_end_to_end(self):
        for direction in ("deep-to-bright","bright-to-deep"):
            self.doc["direction"]=direction
            if direction=="bright-to-deep":
                for item in self.doc["training"]:
                    item["source"],item["target"]=item["target"],item["source"]
            self.save()
            _,pairs=manifest(self.path,direction,True)
            expected=train(pairs,direction)
            p=self.root/f"{direction}.json"
            env=self.root/f"{direction}-env.json"
            out=self.root/f"{direction}.wav"
            direct=self.root/f"{direction}-direct.wav"
            src=self.root/self.doc["training"][0]["source"]
            args=("training_cli.py",self.path,p,"--direction",direction,"--authorized")
            receipt_raw=self.cmd(*args,"--split-receipt").encode()
            receipt=json.loads(receipt_raw)
            import hashlib
            self.assertEqual(receipt["profile_sha256"],hashlib.sha256(p.read_bytes()).hexdigest())
            expected_pcm=[[hashlib.sha256(wavfile.read(self.root/item[field])[1]
                                          .astype("<i2").tobytes()).hexdigest()
                           for field in ("source","target")] for item in self.doc["training"]]
            self.assertEqual(receipt["training_pcm_sha256"],expected_pcm)
            self.assertEqual(receipt["reserved_entries"],[hashlib.sha256(
                b'["reserved","fixture held"]').hexdigest()])
            self.assertEqual(len(receipt["training_entries"]),3)
            self.assertNotIn("fixture held",json.dumps(receipt))
            got=read_doc(p)
            # Float arithmetic can vary across process/thread launch.
            for key,val in expected["arrays"].items():
                np.testing.assert_allclose(got["arrays"][key],val,rtol=1e-9,atol=1e-10)
            before=p.read_bytes();self.cmd(*args,ok=False);self.assertEqual(p.read_bytes(),before)
            self.cmd("profile_cli.py","import",p,env,"--direction",direction,"--authorized","--provenance","synthetic-fixture")
            receipt_path=self.root/f"{direction}-receipt.json"
            receipt_path.write_bytes(receipt_raw)
            receipt_sha=hashlib.sha256(receipt_raw).hexdigest()
            ev=self.root/"reserved.json"
            for side,f in (("source",150),("target",240)):
                t=np.arange(16000)/16000
                wavfile.write(self.root/f"rs-{side}.wav",16000,
                              (8000*np.sin(2*np.pi*f*t)).astype(np.int16))
            item=dict(id="reserved",source="rs-source.wav",target="rs-target.wav",
                      source_text="Fixture held!",target_text="fixture held")
            reserved=dict(version="paired-reserved-v1",direction=direction,authorization=True,
                          reserved=[item])
            ev.write_text(json.dumps(reserved))
            preflight=("evaluation_preflight.py",receipt_path,p,env,ev,
                       "--receipt-sha256",receipt_sha)
            report=json.loads(self.cmd(*preflight))
            self.assertEqual(report["reserved_pairs"],1)
            self.assertEqual(report["profile_sha256"],receipt["profile_sha256"])
            if direction=="deep-to-bright":
                # Invalid receipts fail before input reads; independently pin exact bytes.
                receipt_path.write_bytes(receipt_raw+b" ")
                self.cmd(*preflight,ok=False)
                malformed=dict(receipt,training_pcm_sha256=[])
                bad=json.dumps(malformed).encode()
                receipt_path.write_bytes(bad)
                self.cmd(*preflight[:-1],hashlib.sha256(bad).hexdigest(),ok=False)
                receipt_path.write_bytes(receipt_raw)
                before=p.read_bytes()
                p.write_bytes(before+b" ")
                self.cmd(*preflight,ok=False)
                p.write_bytes(before)
                good_env=env.read_bytes()
                wrong=json.loads(good_env);wrong["provenance"]="different"
                env.write_text(json.dumps(wrong))
                self.cmd(*preflight,ok=False)
                env.write_bytes(good_env)
                ev.write_text(json.dumps(dict(reserved,reserved=[])))
                self.cmd(*preflight,ok=False)
                for field, bad_value in (("id","other"),("target_text","wrong"),
                                         ("source","source0.wav"),("source","../outside.wav"),
                                         ("target","rs-source.wav")):
                    ev.write_text(json.dumps(dict(reserved,reserved=[dict(item,**{field:bad_value})])))
                    self.cmd(*preflight,ok=False)
                ev.write_text(json.dumps(reserved))
                wavfile.write(self.root/"rs-target.wav",16000,np.zeros(16000,dtype=np.int16))
                self.cmd(*preflight,ok=False)
            self.cmd("profile_cli.py","render",env,out,"--direction",direction,"--source",src)
            render_model(src,validate(got),direct)
            self.assertEqual(out.read_bytes(),direct.read_bytes())
            self.assertTrue(wavfile.read(out)[1].any())


class PreflightSnapshotTests(unittest.TestCase):
    """Exercise the receipt boundary with non-speech PCM and a stub profile check."""

    def setUp(self):
        import hashlib
        from manifest_metadata import entry_commitment
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.profile = self.root / "numeric.json"
        self.profile.write_bytes(b"{}")
        self.envelope = self.root / "authorized.json"
        self.envelope.write_text(json.dumps({"profile": {}, "provenance": "fixture"}))
        self.reserved = self.root / "reserved.json"
        self.items = [
            dict(id=f"held-{i}", source=f"left-{i}.wav", target=f"right-{i}.wav",
                 source_text=f"synthetic phrase {i}", target_text=f"synthetic phrase {i}")
            for i in range(2)]
        self.doc = dict(version="paired-reserved-v1", direction="deep-to-bright",
                        authorization=True, reserved=self.items)
        self.save()
        for i, item in enumerate(self.items):
            for j, role in enumerate(("source", "target")):
                self.write_pcm(item[role], i * 2 + j + 1)
        self.receipt = self.root / "receipt.json"
        digest = lambda b: hashlib.sha256(b).hexdigest()
        raw = dict(version="paired-split-receipt-v1", direction="deep-to-bright",
                   authorization="operator attested; not verified", training_pairs=2,
                   profile_sha256=digest(b"{}"), provenance_sha256=digest(b"fixture"),
                   training_entries=[digest(b"train-a"), digest(b"train-b")],
                   reserved_entries=sorted(entry_commitment(i["id"], i["source_text"])
                                           for i in self.items),
                   training_pcm_sha256=[[digest(bytes([x])) for x in range(a, a+2)]
                                        for a in (10, 12)])
        self.receipt.write_text(json.dumps(raw))
        self.pin = digest(self.receipt.read_bytes())

    def save(self):
        self.reserved.write_text(json.dumps(self.doc))

    def write_pcm(self, name, value):
        import wave
        import struct
        raw = struct.pack("<h", value) * 640
        with wave.open(str(self.root / name), "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", ""))
            out.writeframes(raw)
        return raw

    def run_preflight(self, pinned=None):
        from evaluation_preflight import preflight
        from unittest.mock import patch
        with patch("evaluation_preflight.check"):
            return preflight(self.receipt, self.pin, self.profile, self.envelope,
                             self.reserved, pinned)

    def test_snapshot_binding_and_replay(self):
        import hashlib
        import struct
        from manifest_metadata import entry_commitment
        digest = lambda b: hashlib.sha256(b).hexdigest()
        first = self.run_preflight()
        self.assertEqual(first["version"], "paired-preflight-v2")
        self.assertEqual(first["reserved_manifest_sha256"], digest(self.reserved.read_bytes()))
        expected = [dict(entry_sha256=entry_commitment(item["id"], item["source_text"]),
                         source_pcm_sha256=digest(struct.pack("<h", 2*i+1)*640),
                         target_pcm_sha256=digest(struct.pack("<h", 2*i+2)*640))
                    for i, item in enumerate(self.items)]
        self.assertEqual(first["reserved_inventory"], expected)
        snapshot = {key: first[key] for key in ("reserved_manifest_sha256", "reserved_inventory")}
        pin = digest(json.dumps(snapshot, sort_keys=True, separators=(",", ":")).encode("ascii"))
        self.assertEqual(first["reserved_snapshot_sha256"], pin)
        self.assertEqual(self.run_preflight(pin), first)
        for item in self.items:
            for field in ("source", "target", "source_text", "target_text", "id"):
                self.assertNotIn(item[field], json.dumps(first))
        self.write_pcm(self.items[0]["target"], 7)
        second = self.run_preflight()
        self.assertEqual(second["reserved_manifest_sha256"], first["reserved_manifest_sha256"])
        self.assertNotEqual(second["reserved_snapshot_sha256"], pin)
        self.assertNotEqual(second["reserved_inventory"], expected)
        with self.assertRaisesRegex(ValueError, "reserved snapshot hash mismatch"):
            self.run_preflight(pin)
        self.write_pcm(self.items[0]["target"], 2)
        self.assertEqual(self.run_preflight(pin), first)

    def test_snapshot_order_and_manifest_bytes(self):
        first = self.run_preflight()
        pin = first["reserved_snapshot_sha256"]
        self.items.reverse()
        self.save()
        reordered = self.run_preflight()
        self.assertEqual(reordered["reserved_inventory"], first["reserved_inventory"][::-1])
        self.assertNotEqual(reordered["reserved_snapshot_sha256"], pin)
        with self.assertRaisesRegex(ValueError, "reserved snapshot hash mismatch"):
            self.run_preflight(pin)
        self.items.reverse()
        self.save()
        self.reserved.write_bytes(self.reserved.read_bytes()+b" ")
        changed = self.run_preflight()
        self.assertEqual(changed["reserved_inventory"], first["reserved_inventory"])
        self.assertNotEqual(changed["reserved_snapshot_sha256"], pin)
        with self.assertRaisesRegex(ValueError, "reserved snapshot hash mismatch"):
            self.run_preflight(pin)

    def test_snapshot_failure_gates(self):
        from unittest.mock import patch
        with patch("evaluation_preflight.pcm16") as audio:
            with self.assertRaisesRegex(ValueError, "invalid reserved snapshot hash"):
                self.run_preflight("not-a-hash")
            self.reserved.write_bytes(b" "*8_000_001)
            with self.assertRaisesRegex(ValueError, "profile too large"):
                self.run_preflight()
            self.save()
            self.doc["authorization"] = False
            self.save()
            with self.assertRaisesRegex(ValueError, "invalid reserved manifest"):
                self.run_preflight()
            audio.assert_not_called()
        self.doc["authorization"] = True
        self.save()
        self.write_pcm(self.items[0]["source"], 2)
        with self.assertRaisesRegex(ValueError, "overlap, duplicate or silent PCM"):
            self.run_preflight()
        self.write_pcm(self.items[0]["source"], 1)
        (self.root / self.items[0]["source"]).write_bytes(b" "*970001)
        with self.assertRaisesRegex(ValueError, "oversize WAV"):
            self.run_preflight()

    def test_opt_in_snapshot_uses_same_bytes(self):
        from evaluation_preflight import load_verified_snapshot
        from unittest.mock import patch
        import struct
        first = self.run_preflight()
        args = (self.receipt, self.pin, self.profile, self.envelope, self.reserved)
        snapshot_pin = first["reserved_snapshot_sha256"]
        manifest_pin = first["reserved_manifest_sha256"]
        with patch("evaluation_preflight.check"):
            result = load_verified_snapshot(*args, snapshot_pin, manifest_pin)
        report, profile, pairs = result
        self.assertEqual((report, profile), (first, b"{}"))
        expected = tuple((record["entry_sha256"], struct.pack("<h", 2*i+1)*640,
                          struct.pack("<h", 2*i+2)*640)
                         for i, record in enumerate(first["reserved_inventory"]))
        self.assertEqual(pairs, expected)
        self.write_pcm(self.items[0]["source"], 7)
        self.assertEqual(pairs, expected)
        with patch("evaluation_preflight.check"), self.assertRaisesRegex(
                ValueError, "reserved snapshot hash mismatch"):
            load_verified_snapshot(*args, snapshot_pin, manifest_pin)
        with patch("evaluation_preflight.pcm16") as audio, patch("evaluation_preflight.check"):
            for pin, manifest in ((None, manifest_pin), (snapshot_pin, None),
                                  (snapshot_pin, "0"*64)):
                with self.assertRaises(ValueError):
                    load_verified_snapshot(*args, pin, manifest)
            audio.assert_not_called()


class ProspectiveDiagnosticTests(unittest.TestCase):
    """Synthetic non-speech byte fixtures only; callbacks are test doubles."""

    def setUp(self):
        import struct
        from prospective_diagnostic import digest, inventory_commitment
        self.digest = digest
        self.inventory_commitment = inventory_commitment
        self.profile = b"synthetic numeric profile fixture"
        self.policy = dict(version="paired-diagnostic-policy-v1",
                           direction="deep-to-bright",
                           profile_sha256=digest(self.profile),
                           metrics=["fixture_a", "fixture_b"])
        for phase, n, start in (("diagnostic", 72, 1), ("final", 48, 1000)):
            rows, pairs = [], []
            for i in range(n):
                entry = digest(f"synthetic-{phase}-{i}".encode())
                source = struct.pack("<h", start+2*i)*640
                target = struct.pack("<h", start+2*i+1)*640
                rows.append(dict(entry_sha256=entry, source_pcm_sha256=digest(source),
                                 target_pcm_sha256=digest(target)))
                if phase == "diagnostic":
                    pairs.append((entry, source, target))
            split = dict(receipt_sha256=digest(f"receipt-{phase}".encode()),
                         reserved_manifest_sha256=digest(f"manifest-{phase}".encode()),
                         reserved_inventory=rows)
            self.policy[phase] = split
            self.rehash(phase)
            if phase == "diagnostic":
                self.pairs = tuple(pairs)
        self.report = dict(version="paired-preflight-v2",
                           profile_sha256=self.policy["profile_sha256"],
                           direction=self.policy["direction"], reserved_pairs=72,
                           verified="local snapshots only; no evaluation",
                           **self.policy["diagnostic"])
        self.result = (self.report, self.profile, self.pairs)

    def rehash(self, phase):
        split = self.policy[phase]
        split["reserved_snapshot_sha256"] = self.inventory_commitment(
            split["reserved_manifest_sha256"], split["reserved_inventory"])

    def run_panel(self, loader, render, score, phase="diagnostic", raw=None, pin=None):
        from prospective_diagnostic import run_diagnostic
        if raw is None:
            raw = json.dumps(self.policy).encode()
        if pin is None:
            pin = self.digest(raw)
        return run_diagnostic(phase, raw, pin, loader, render, score)

    def test_source_only_complete_diagnostic(self):
        from unittest.mock import Mock
        calls = []
        def render(source, profile):
            entry, expected_source, target = self.pairs[len(calls)]
            self.assertEqual((source, profile), (expected_source, self.profile))
            self.assertNotEqual(source, target)
            calls.append("render")
            return source
        def score(source, output, target):
            entry, expected_source, expected_target = self.pairs[len(calls)-72]
            self.assertEqual((source, output, target), (expected_source, expected_source, expected_target))
            self.assertEqual(calls[:72], ["render"]*72)
            calls.append("score")
            return {"fixture_a": len(calls)-72, "fixture_b": -2.0}
        loader = Mock(return_value=self.result)
        report = self.run_panel(loader, render, score)
        split = self.policy["diagnostic"]
        loader.assert_called_once_with(split["receipt_sha256"], split["reserved_snapshot_sha256"],
                                       split["reserved_manifest_sha256"])
        self.assertEqual(calls, ["render"]*72 + ["score"]*72)
        self.assertEqual(report["metric_means"], {"fixture_a": 36.5, "fixture_b": -2.0})
        self.assertFalse(report["authorization"])
        self.assertEqual(report["diagnostic_pairs"], 72)
        self.assertNotIn("reserved_inventory", report)

    def test_policy_refuses_before_loading(self):
        from unittest.mock import Mock
        import copy
        loader, render, score = Mock(), Mock(), Mock()
        for phase, raw, pin in (("final", None, None), ("fit", None, None),
                                ("diagnostic", b"{}", "0"*64),
                                ("diagnostic", b"{}", None),
                                ("diagnostic", b'{"x":1,"x":2}', None)):
            with self.subTest(phase=phase, raw=raw), self.assertRaises(ValueError):
                self.run_panel(loader, render, score, phase, raw, pin)
        original = copy.deepcopy(self.policy)
        for change in ("same entry", "cross role", "bad hash", "duplicate receipt",
                       "wrong count", "missing metrics", "duplicate metrics"):
            self.policy = copy.deepcopy(original)
            final = self.policy["final"]
            row = final["reserved_inventory"][0]
            diagnostic = self.policy["diagnostic"]
            if change == "same entry":
                row["entry_sha256"] = diagnostic["reserved_inventory"][0]["entry_sha256"]
                self.rehash("final")
            elif change == "cross role":
                row["source_pcm_sha256"] = diagnostic["reserved_inventory"][0]["target_pcm_sha256"]
                self.rehash("final")
            elif change == "bad hash":
                final["reserved_snapshot_sha256"] = "0"*64
            elif change == "duplicate receipt":
                final["receipt_sha256"] = diagnostic["receipt_sha256"]
            elif change == "wrong count":
                final["reserved_inventory"].pop()
                self.rehash("final")
            elif change == "missing metrics":
                del self.policy["metrics"]
            else:
                self.policy["metrics"] = ["fixture_a", "fixture_a"]
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.run_panel(loader, render, score)
        loader.assert_not_called()
        render.assert_not_called()
        score.assert_not_called()

    def test_snapshot_refuses_before_rendering(self):
        from unittest.mock import Mock
        entry, source, target = self.pairs[0]
        bad_reports = []
        for field, value in (("receipt_sha256", self.policy["final"]["receipt_sha256"]),
                             ("reserved_manifest_sha256", "0"*64),
                             ("reserved_snapshot_sha256", "0"*64),
                             ("profile_sha256", "0"*64),
                             ("direction", "bright-to-deep"),
                             ("reserved_pairs", 48),
                             ("reserved_inventory", self.report["reserved_inventory"][::-1])):
            bad_reports.append(dict(self.report, **{field: value}))
        results = [(r, self.profile, self.pairs) for r in bad_reports]
        results.extend((self.report, profile, pairs) for profile, pairs in (
            (b"changed", self.pairs), (self.profile, self.pairs[::-1]),
            (self.profile, self.pairs[:-1]), (self.profile, list(self.pairs)),
            (self.profile, ((entry, target, source),)+self.pairs[1:]),
            (self.profile, ((entry, source[:-2]+b"xx", target),)+self.pairs[1:]),
            (self.profile, ((entry, bytearray(source), target),)+self.pairs[1:])))
        for i, result in enumerate(results):
            render, score = Mock(), Mock()
            with self.subTest(i=i), self.assertRaises(ValueError):
                self.run_panel(Mock(return_value=result), render, score)
            render.assert_not_called()
            score.assert_not_called()

    def test_invalid_callbacks_fail_closed(self):
        from unittest.mock import Mock
        source = self.pairs[0][1]
        for wrong in (b"", b"\0"*len(source), source[:-2], bytearray(source)):
            score = Mock()
            with self.assertRaisesRegex(ValueError, "invalid diagnostic render"):
                self.run_panel(Mock(return_value=self.result), Mock(return_value=wrong), score)
            score.assert_not_called()
        render = Mock(side_effect=[source]*71 + [b""])
        score = Mock()
        with self.assertRaisesRegex(ValueError, "invalid diagnostic render"):
            self.run_panel(Mock(return_value=self.result), render, score)
        self.assertEqual(render.call_count, 72)
        score.assert_not_called()
        for wrong in ({"fixture_a": 1}, {"fixture_a": 1, "fixture_b": 2, "extra": 3},
                      {"fixture_a": True, "fixture_b": 2},
                      {"fixture_a": float("nan"), "fixture_b": 2},
                      {"fixture_a": 10**1000, "fixture_b": 2},
                      {"fixture_a": 1, "fixture_b": float("inf")}):
            render, score = Mock(return_value=source), Mock(return_value=wrong)
            with self.assertRaisesRegex(ValueError, "invalid diagnostic metrics"):
                self.run_panel(Mock(return_value=self.result), render, score)
            self.assertEqual((render.call_count, score.call_count), (72, 1))

    def test_snapshot_budget_and_aggregate_overflow(self):
        from unittest.mock import Mock, patch
        loader = Mock(return_value=self.result)
        render, score = Mock(return_value=self.pairs[0][1]), Mock()
        with patch("prospective_diagnostic.MAX_TOTAL_BYTES", 72*2560-1):
            with self.assertRaisesRegex(ValueError, "diagnostic sample budget exceeded"):
                self.run_panel(loader, render, score)
        render.assert_not_called()
        score.assert_not_called()
        score = Mock(return_value={"fixture_a": 1e308, "fixture_b": 1e308})
        with self.assertRaisesRegex(ValueError, "invalid diagnostic means"):
            self.run_panel(loader, render, score)
        self.assertEqual((render.call_count, score.call_count), (72, 72))

    def matched_registry(self, candidate, control, scorer):
        self.policy["version"] = "matched-diagnostic-policy-v2"
        self.policy["implementations"] = {role: self.digest(role.encode())
                                           for role in ("candidate", "control", "scorer")}
        return dict(zip(self.policy["implementations"].values(),
                        (candidate, control, scorer)))

    def run_matched(self, loader, registry, phase="diagnostic", raw=None, pin=None):
        from prospective_diagnostic import run_matched_diagnostic
        if raw is None:
            raw = json.dumps(self.policy).encode()
        if pin is None:
            pin = self.digest(raw)
        return run_matched_diagnostic(phase, raw, pin, loader, registry)

    def test_matched_panel_order_identity_and_paired_deltas(self):
        from unittest.mock import Mock
        import struct
        calls = []
        def candidate(source, profile):
            self.assertEqual(source, self.pairs[len(calls)][1])
            self.assertEqual(profile, self.profile)
            calls.append("candidate")
            return struct.pack("<h", 300)*640
        def control(source, profile):
            self.assertEqual(source, self.pairs[len(calls)-72][1])
            self.assertEqual(profile, self.profile)
            calls.append("control")
            return struct.pack("<h", 200)*640
        row = {}
        def score(source, rendered, target):
            i, variant = divmod(len(calls)-144, 2)
            self.assertEqual(calls[:144], ["candidate"]*72 + ["control"]*72)
            self.assertEqual((source, target), self.pairs[i][1:])
            self.assertEqual(struct.unpack_from("<h", rendered)[0], (300, 200)[variant])
            calls.append("score")
            # Deliberately reuse the metric dict and alternate its values.
            row.update(fixture_a=(i+1 if variant == 0 else 2*(i+1)),
                       fixture_b=(-3.0 if variant == 0 else 2.0))
            return row
        registry = self.matched_registry(candidate, control, score)
        def load(*args):
            # Mutating the caller registry after validation cannot swap the captured refs.
            registry.clear()
            return self.result
        loader = Mock(side_effect=load)
        report = self.run_matched(loader, registry)
        split = self.policy["diagnostic"]
        loader.assert_called_once_with(split["receipt_sha256"], split["reserved_snapshot_sha256"],
                                       split["reserved_manifest_sha256"])
        self.assertEqual(calls, ["candidate"]*72 + ["control"]*72 + ["score"]*144)
        self.assertEqual(report["metric_means"], {
            "candidate": {"fixture_a": 36.5, "fixture_b": -3.0},
            "control": {"fixture_a": 73.0, "fixture_b": 2.0},
            "candidate_minus_control": {"fixture_a": -36.5, "fixture_b": -5.0}})
        self.assertEqual(report["implementations"], self.policy["implementations"])
        self.assertEqual(report["diagnostic_pairs"], 72)
        self.assertFalse(report["authorization"])
        self.assertNotIn("reserved_inventory", report)

    def test_matched_policy_and_registry_fail_before_loader(self):
        from unittest.mock import Mock
        import copy
        candidate, control, score = Mock(), Mock(), Mock()
        registry = self.matched_registry(candidate, control, score)
        original = copy.deepcopy(self.policy)
        loader = Mock()
        for phase in ("final", "fit", None):
            with self.subTest(phase=phase), self.assertRaises(ValueError):
                self.run_matched(loader, registry, phase=phase)
        for change in ("missing role", "extra role", "duplicate digest", "nonhex digest",
                       "v1 version", "stale digest", "overlap"):
            self.policy = copy.deepcopy(original)
            roles = self.policy["implementations"]
            if change == "missing role":
                del roles["candidate"]
            elif change == "extra role":
                roles["other"] = self.digest(b"other")
            elif change == "duplicate digest":
                roles["control"] = roles["candidate"]
            elif change == "nonhex digest":
                roles["control"] = "not-a-hash"
            elif change == "v1 version":
                self.policy["version"] = "paired-diagnostic-policy-v1"
            elif change == "stale digest":
                roles["candidate"] = self.digest(b"changed")
            else:
                self.policy["final"] = self.policy["diagnostic"]
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.run_matched(loader, registry)
        self.policy = original
        roles = self.policy["implementations"]
        for wrong in (dict(registry, extra=Mock()),
                      {k: v for k, v in registry.items() if k != roles["control"]},
                      dict(registry, **{roles["control"]: candidate}),
                      dict(registry, **{roles["control"]: None})):
            with self.assertRaises(ValueError):
                self.run_matched(loader, wrong)
        raw = json.dumps(self.policy).encode()
        with self.assertRaises(ValueError):
            self.run_matched(loader, registry, raw=raw, pin="0"*64)
        # Legacy entry point must not accept the v2 contract.
        with self.assertRaises(ValueError):
            self.run_panel(loader, candidate, score)
        loader.assert_not_called()
        candidate.assert_not_called()
        control.assert_not_called()
        score.assert_not_called()

    def test_matched_late_failure_never_scores_partial_panel(self):
        from unittest.mock import Mock
        pcm = self.pairs[0][1]
        for bad_role in ("candidate", "control"):
            candidate, control = Mock(return_value=pcm), Mock(return_value=pcm)
            score = Mock()
            bad = candidate if bad_role == "candidate" else control
            bad.side_effect = [pcm]*71 + [b""]
            registry = self.matched_registry(candidate, control, score)
            with self.assertRaisesRegex(ValueError, "invalid diagnostic render"):
                self.run_matched(Mock(return_value=self.result), registry)
            self.assertEqual(candidate.call_count, 72)
            self.assertEqual(control.call_count, (0 if bad_role == "candidate" else 72))
            score.assert_not_called()
        candidate, control, score = Mock(), Mock(), Mock()
        registry = self.matched_registry(candidate, control, score)
        bad = (self.report, self.profile, self.pairs[::-1])
        with self.assertRaises(ValueError):
            self.run_matched(Mock(return_value=bad), registry)
        candidate.assert_not_called()
        control.assert_not_called()
        score.assert_not_called()

    def test_matched_invalid_metric_and_delta_fail_closed(self):
        from unittest.mock import Mock
        pcm = self.pairs[0][1]
        valid = {"fixture_a": 1, "fixture_b": -4.0}
        for side_effect, reason in (
            ([valid]*143 + [{"fixture_a": 1}], "invalid diagnostic metrics"),
            ([{"fixture_a": 1e308, "fixture_b": 0},
              {"fixture_a": -1e308, "fixture_b": 0}], "invalid diagnostic metric delta"),
            ([{"fixture_a": 1e308, "fixture_b": 1e308}]*144, "invalid diagnostic means"),
        ):
            candidate, control = Mock(return_value=pcm), Mock(return_value=pcm)
            score = Mock(side_effect=side_effect)
            registry = self.matched_registry(candidate, control, score)
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                self.run_matched(Mock(return_value=self.result), registry)
            self.assertEqual((candidate.call_count, control.call_count), (72, 72))
