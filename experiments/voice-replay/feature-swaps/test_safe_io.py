import struct, sys, tempfile,unittest, wave
from pathlib import Path
from safe_io import publish,pcm16


def chunk(kind, payload):
    return struct.pack("<4sI", kind, len(payload)) + payload + b"\0" * (len(payload) % 2)


def riff(*chunks):
    body = b"WAVE" + b"".join(chunks)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def fmt(tag=1, channels=1, rate=16000, byte_rate=32000, align=2, bits=16):
    return struct.pack("<HHIIHH", tag, channels, rate, byte_rate, align, bits)


PCM_SUBTYPE = bytes.fromhex("0100000000001000800000aa00389b71")
SAMPLES = struct.pack("<hhhh", -32768, -1, 0, 32767) * 160


class SafeIO(unittest.TestCase):
 def test_publish(self):
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'out'
        with self.assertRaises(RuntimeError):
            with publish(p) as f: f.write(b'partial'); raise RuntimeError
        self.assertEqual(list(p.parent.iterdir()),[])
        with publish(p) as f: f.write(b'first')
        with self.assertRaises(FileExistsError):
            with publish(p) as f: f.write(b'wrong')
        self.assertEqual(p.read_bytes(),b'first')
        self.assertEqual(list(p.parent.iterdir()),[p])
 def test_input(self):
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'in'
        with wave.open(str(p),'wb') as w:
            w.setparams((1,2,16000,0,'NONE','')); w.writeframes(b'\x01\x00'*640)
        self.assertEqual(pcm16(p)[1].size,640)
        p.write_bytes(p.read_bytes()[:-2])
        with self.assertRaises(ValueError): pcm16(p)
        p.write_bytes(bytes(970001))
        with self.assertRaises(ValueError): pcm16(p)
 def test_exact_pcm_format(self):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "in.wav"
        # Legal ancillary chunks, including odd-sized chunks with padding.
        for classic in (fmt(), fmt() + struct.pack("<H", 0)):
            p.write_bytes(riff(chunk(b"JUNK", b"abc"), chunk(b"fmt ", classic),
                               chunk(b"data", SAMPLES), chunk(b"JUNK", b"x")))
            rate, pcm = pcm16(p)
            self.assertEqual((rate, pcm.size, pcm.tobytes()), (16000, 640, SAMPLES))
        for field, value in (("bits", 12), ("align", 4), ("byte_rate", 16000),
                             ("channels", 2), ("rate", 8000), ("tag", 3)):
            with self.subTest(field=field, value=value):
                p.write_bytes(riff(chunk(b"fmt ", fmt(**{field: value})),
                                   chunk(b"data", SAMPLES)))
                with self.assertRaises(ValueError):
                    pcm16(p)

 def test_chunk_bounds_and_frame_divisibility(self):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "in.wav"
        f, a = chunk(b"fmt ", fmt()), chunk(b"data", SAMPLES)
        correct = riff(f, a)
        cases = {
            "partial frame": riff(f, chunk(b"data", SAMPLES + b"x")),
            "truncated sample": correct[:-1],
            "trailing bytes outside RIFF": correct + b"x",
            "declared RIFF size too small": correct[:4] + struct.pack("<I", len(correct)-10) + correct[8:],
            "declared chunk size too large": riff(f, b"data" + struct.pack("<I", len(SAMPLES)+2) + SAMPLES),
            "short chunk header": riff(f, a, b"x"),
            "truncated padding": riff(f, a, chunk(b"JUNK", b"x")[:-1]),
            "duplicate data": riff(f, a, a),
            "duplicate format": riff(f, f, a),
            "missing format": riff(a),
            "data before format": riff(a, f),
            "missing data": riff(f),
            "short format": riff(chunk(b"fmt ", fmt()[:-2]), a),
            "too few frames": riff(f, chunk(b"data", SAMPLES[:-2])),
            "too many frames": riff(f, chunk(b"data", b"\x01\x00" * 480001)),
        }
        for name, raw in cases.items():
            with self.subTest(name=name):
                p.write_bytes(raw)
                with self.assertRaises(ValueError):
                    pcm16(p)

 def test_boundary_sizes(self):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "in.wav"
        f = chunk(b"fmt ", fmt())
        for n in (640, 480000):
            samples = b"\x01\x00" * n
            p.write_bytes(riff(f, chunk(b"data", samples)))
            rate, pcm = pcm16(p)
            self.assertEqual((rate, pcm.size, pcm.tobytes()), (16000, n, samples))
        a = chunk(b"data", SAMPLES)
        size = 970000 - len(riff(f, a)) - 8
        p.write_bytes(riff(f, a, chunk(b"JUNK", bytes(size))))
        self.assertEqual(p.stat().st_size, 970000)
        self.assertEqual(pcm16(p)[1].tobytes(), SAMPLES)
        p.write_bytes(riff(f, a, chunk(b"JUNK", bytes(size + 2))))
        with self.assertRaisesRegex(ValueError, "oversize WAV"):
            pcm16(p)

 def test_extensible_pcm_format(self):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "in.wav"
        def ext(valid_bits=16, size=22, subtype=PCM_SUBTYPE):
            return fmt(tag=0xFFFE) + struct.pack("<HHI", size, valid_bits, 4) + subtype
        for bad in (ext(valid_bits=12), ext(size=21), ext(size=23),
                    ext(subtype=bytes(16)), ext()[:-1]):
            p.write_bytes(riff(chunk(b"fmt ", bad), chunk(b"data", SAMPLES)))
            with self.assertRaises(ValueError):
                pcm16(p)
        p.write_bytes(riff(chunk(b"fmt ", ext()), chunk(b"data", SAMPLES)))
        # Python's wave module added PCM-extensible decoding in 3.12.
        if sys.version_info >= (3, 12):
            rate, pcm = pcm16(p)
            self.assertEqual((rate, pcm.size, pcm.tobytes()), (16000, 640, SAMPLES))
        else:
            with self.assertRaises(wave.Error):
                pcm16(p)

 def test_link_unavailable(self):
    from unittest.mock import patch
    with tempfile.TemporaryDirectory() as d, patch('safe_io.os.link',side_effect=OSError('unsupported')):
        with self.assertRaises(OSError):
            with publish(Path(d)/'out') as f: f.write(b'complete')
        self.assertEqual(list(Path(d).iterdir()),[])
 def test_closed_on_error_before_unlink(self):
    from unittest.mock import patch
    import os
    unlink=os.unlink
    with tempfile.TemporaryDirectory() as d:
        def refuse_open(name):
            self.assertTrue(f.closed)
            unlink(name)
        with patch('safe_io.os.unlink',side_effect=refuse_open),self.assertRaises(RuntimeError):
            with publish(Path(d)/'out') as f: f.write(b'x'); raise RuntimeError
        self.assertEqual(list(Path(d).iterdir()),[])
