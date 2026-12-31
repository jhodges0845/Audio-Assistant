"""Local tests use declarative synthetic parameters; no external model needed."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from scipy.io import wavfile
import experimental_adapter as adapter

class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.arrays = {k:np.zeros(d).tolist() for k,d in adapter.SHAPES.items()}
        for k in ('trajectory_scale','frame_scale'):
            self.arrays[k] = np.ones(adapter.SHAPES[k]).tolist()
        self.arrays.update(ratio=1.2,cutoff=85)
        self.profile = self.root/'profile.json'

    def save(self):
        self.profile.write_text(json.dumps(dict(schema='trajectory-kernel-v1', arrays=self.arrays)))

    def test_invalid(self):
        for key,value in [('frame_bias',[0]*51),('trajectory_scale',[0]*157),('ratio',3),
                          ('pooled',[True]+[1]*51),('kernel_bias',[float('nan')]*52)]:
            with self.subTest(key=key):
                old=self.arrays[key]; self.arrays[key]=value; self.save()
                with self.assertRaises(ValueError): adapter.load(self.profile)
                self.arrays[key]=old

    def test_invalid_wav(self):
        self.save(); src=self.root/'src.wav'; out=self.root/'out.wav'
        wavfile.write(src,8000,np.ones(1000,dtype=np.int16))
        with self.assertRaises(ValueError): adapter.render(src,self.profile,out)
        self.assertFalse(out.exists())

    def test_render_and_preserve(self):
        self.save(); src=self.root/'src.wav'; out=self.root/'out.wav'
        wavfile.write(src,16000,(10000*np.sin(2*np.pi*150*np.arange(16000)/16000)).astype(np.int16))
        adapter.render(src,self.profile,out)
        rate,y=wavfile.read(out)
        self.assertEqual((rate,y.shape,y.dtype),(16000,(16000,),np.int16))
        raw = wavfile.read(src)[1].astype('<i2').tobytes()
        self.assertEqual(adapter.render_source_pcm(raw, self.profile.read_bytes()),
                         y.astype('<i2').tobytes())
        before=out.read_bytes()
        with self.assertRaises(FileExistsError): adapter.render(src,self.profile,out)
        self.assertEqual(before,out.read_bytes())

    def test_source_pcm_legacy_quantization(self):
        self.save()
        profile = self.profile.read_bytes()
        pcm = np.tile(np.array([-32768, -123, 0, 32767], dtype='<i2'), 160)
        raw = pcm.tobytes()
        synthetic = np.linspace(-.73, .19, pcm.size)
        expected = np.rint(30000*synthetic/np.max(np.abs(synthetic))).astype('<i2')
        src, out = self.root/'src.wav', self.root/'out.wav'
        wavfile.write(src, 16000, pcm)
        with patch.object(adapter.trajectory, 'convert', return_value={'kernel': synthetic}) as convert:
            result = adapter.render_source_pcm(raw, profile)
            self.assertIs(type(result), bytes)
            self.assertEqual(result, expected.tobytes())
            source_arg, model_arg = convert.call_args.args
            np.testing.assert_array_equal(source_arg, pcm.astype(float)/32768)
            self.assertEqual(set(model_arg), set(adapter.SHAPES))
            adapter.render(src, self.profile, out)
            np.testing.assert_array_equal(wavfile.read(out)[1], expected)
            self.assertEqual(convert.call_count, 2)

    def test_source_pcm_rejects_invalid_inputs_before_conversion(self):
        self.save()
        profile = self.profile.read_bytes()
        raw = b'\x01\x00'*640
        bad_pcm = [bytearray(raw), memoryview(raw), raw[:-2], raw+b'\x00',
                   b'\x00'*1280, b'\x01\x00'*480001]
        bad_profile = [bytearray(profile), memoryview(profile), str(self.profile),
                       b'', b'x'*8_000_001, b'\xff', b'{"schema":1,"schema":1}',
                       b'{"schema":"trajectory-kernel-v1","arrays":{"ratio":NaN}}',
                       json.dumps({'profile': json.loads(profile)}).encode()]
        self.arrays['ratio'] = True
        self.save()
        bad_profile.append(self.profile.read_bytes())
        with patch.object(adapter.trajectory, 'convert', side_effect=AssertionError('unexpected DSP')) as convert:
            for i, invalid in enumerate(bad_pcm):
                with self.subTest(kind='pcm', case=i), self.assertRaises(ValueError):
                    adapter.render_source_pcm(invalid, profile)
            for i, invalid in enumerate(bad_profile):
                with self.subTest(kind='profile', case=i), self.assertRaises(ValueError):
                    adapter.render_source_pcm(raw, invalid)
            convert.assert_not_called()

    def test_source_pcm_maximum_and_invalid_conversion(self):
        self.save()
        profile = self.profile.read_bytes()
        raw = b'\x01\x00'*640
        max_pcm = b'\x01\x00'*480000
        with patch.object(adapter.trajectory, 'convert',
                          return_value={'kernel': np.ones(480000)}) as convert:
            self.assertEqual(adapter.render_source_pcm(max_pcm, profile), (30000).to_bytes(2, 'little', signed=True)*480000)
            convert.assert_called_once()
        for i, output in enumerate([np.ones(639), np.ones((640, 1)), np.zeros(640),
                                   np.full(640, np.nan), np.full(640, np.inf),
                                   np.full(640, np.finfo(float).max)]):
            with self.subTest(case=i), patch.object(adapter.trajectory, 'convert',
                    return_value={'kernel': output}), self.assertRaises(ValueError):
                adapter.render_source_pcm(raw, profile)

    def test_pitch_control_matches_legacy_pitch_both_directions(self):
        # Stationary synthetic harmonics, not speech, training data or a listening test.
        t = np.arange(16000)/16000
        source = np.rint(8000*np.sin(2*np.pi*150*t) +
                         5000*np.sin(2*np.pi*1200*t) +
                         2500*np.sin(2*np.pi*2400*t)).astype('<i2')
        raw = source.tobytes()
        self.arrays['kernel_bias'] = np.linspace(-6, 6, 52).tolist()

        def quantize(y):
            return np.rint(30000*y/np.max(np.abs(y))).astype('<i2').tobytes()

        for ratio in (1.2, .8):
            with self.subTest(ratio=ratio):
                self.arrays['ratio'] = ratio
                self.save()
                profile = self.profile.read_bytes()
                # Historical source-only carrier, computed by the actual full mapper.
                variants = adapter.trajectory.convert(source.astype(float)/32768,
                                                      adapter.load(self.profile))
                expected = quantize(variants['pitch'])
                self.assertNotEqual(expected, quantize(variants['kernel']))
                with patch.object(adapter.trajectory, 'convert',
                                  side_effect=AssertionError('learned mapper called by control')):
                    actual = adapter.render_pitch_control_pcm(raw, profile)
                self.assertIs(type(actual), bytes)
                self.assertEqual(len(actual), len(raw))
                self.assertEqual(actual, expected)
                self.assertEqual(adapter.render_source_pcm(raw, profile), quantize(variants['kernel']))

    def test_pitch_control_reuses_input_and_output_guards(self):
        self.save()
        profile = self.profile.read_bytes()
        raw = b'\x01\x00' * 640
        with patch.object(adapter.trajectory, 'carrier',
                          side_effect=AssertionError('unexpected DSP')) as carrier:
            for bad_pcm, bad_profile in ((bytearray(raw), profile), (raw[:-2], profile),
                                         (bytes(len(raw)), profile), (raw, b'{}'),
                                         (raw, bytearray(profile)), (raw, self.profile)):
                with self.subTest(pcm_type=type(bad_pcm), profile_type=type(bad_profile)), self.assertRaises(ValueError):
                    adapter.render_pitch_control_pcm(bad_pcm, bad_profile)
            carrier.assert_not_called()
        for invalid in (np.full(640,np.nan), np.ones(639), np.zeros(640)):
            with patch.object(adapter.trajectory, 'carrier', return_value=invalid), self.assertRaises(ValueError):
                adapter.render_pitch_control_pcm(raw, profile)

    def test_cli_both_directions(self):
        import subprocess, sys
        cli = str(Path(__file__).with_name("profile_cli.py"))
        src = self.root/"source.wav"
        wavfile.write(src,16000,(10000*np.sin(2*np.pi*150*np.arange(16000)/16000)).astype(np.int16))
        for direction,ratio,other in [("deep-to-bright",1.2,"bright-to-deep"),("bright-to-deep",.8,"deep-to-bright")]:
            self.arrays["ratio"]=ratio
            self.save()
            env=self.root/(direction+".json")
            out=self.root/(direction+".wav")
            enroll = [sys.executable, cli, "import", self.profile, env, "--authorized",
                      "--direction", direction, "--provenance", "synthetic"]
            subprocess.run(enroll, check=True)
            imported = env.read_bytes()
            self.assertNotEqual(subprocess.run(enroll, capture_output=True).returncode, 0)
            self.assertEqual(env.read_bytes(), imported)
            cmd=[sys.executable,cli,"render",env,out,"--source",src,"--direction"]
            self.assertNotEqual(subprocess.run(cmd+[other],capture_output=True).returncode,0)
            self.assertFalse(out.exists())
            subprocess.run(cmd+[direction],check=True)
            rate, y = wavfile.read(out)
            self.assertEqual((rate, y.shape, y.dtype), (16000, (16000,), np.int16))
            self.assertTrue(y.any())
            rendered = out.read_bytes()
            self.assertNotEqual(subprocess.run(cmd+[direction], capture_output=True).returncode, 0)
            self.assertEqual(out.read_bytes(), rendered)
            doc=json.loads(env.read_text());doc["authorization"]=False;env.write_text(json.dumps(doc))
            cmd[4]=self.root/"bad.wav"
            self.assertNotEqual(subprocess.run(cmd+[direction],capture_output=True).returncode,0)
            self.assertFalse(cmd[4].exists())
