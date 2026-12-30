import io, os, struct, tempfile, wave
from pathlib import Path
from contextlib import contextmanager
import numpy as np

# PCM subtype GUID in little-endian WAVEFORMATEXTENSIBLE representation.
_PCM_SUBTYPE = bytes.fromhex("0100000000001000800000aa00389b71")


def _pcm16_frames(data):
    """Check exact declared PCM format and chunk bounds before wave decoding."""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("invalid RIFF WAV")
    end = 8 + struct.unpack_from("<I", data, 4)[0]
    if end != len(data):
        raise ValueError("invalid RIFF bounds")
    offset, seen_fmt, frames = 12, False, None
    while offset < end:
        if end - offset < 8:
            raise ValueError("truncated WAV chunk header")
        kind, size = struct.unpack_from("<4sI", data, offset)
        start = offset + 8
        stop = start + size
        offset = stop + (size & 1)  # RIFF chunks are word-aligned.
        if offset > end:
            raise ValueError("truncated WAV chunk")
        if kind == b"fmt ":
            if seen_fmt or size < 16:
                raise ValueError("invalid WAV format chunk")
            tag, channels, rate, byte_rate, align, bits = struct.unpack_from(
                "<HHIIHH", data, start)
            if (channels, rate, byte_rate, align, bits) != (1, 16000, 32000, 2, 16):
                raise ValueError("unsupported WAV")
            if tag == 0xFFFE:
                if size < 40:
                    raise ValueError("truncated extensible WAV format")
                extension_size, valid_bits = struct.unpack_from("<HH", data, start + 16)
                if (extension_size < 22 or 18 + extension_size > size
                        or valid_bits != 16 or data[start + 24:start + 40] != _PCM_SUBTYPE):
                    raise ValueError("unsupported extensible WAV")
            elif tag != 1:
                raise ValueError("unsupported WAV")
            seen_fmt = True
        elif kind == b"data":
            if not seen_fmt or frames is not None or size % 2:
                raise ValueError("invalid WAV data chunk")
            frames = size // 2
    if not seen_fmt or frames is None or not 640 <= frames <= 480000:
        raise ValueError("unsupported WAV")
    return frames


def pcm16(path):
    with open(path,'rb') as f:
        data=f.read(970001)
    if len(data)>970000: raise ValueError('oversize WAV')
    n = _pcm16_frames(data)
    with wave.open(io.BytesIO(data),'rb') as w:
        if (w.getframerate(),w.getnchannels(),w.getsampwidth(),w.getcomptype())!=(16000,1,2,'NONE') or w.getnframes()!=n:
            raise ValueError('unsupported WAV')
        raw=w.readframes(n)
        if len(raw)!=2*n: raise ValueError('truncated WAV')
        return 16000,np.frombuffer(raw,dtype='<i2')

@contextmanager
def publish(path):
    path=Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
        try:
            yield tmp
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.link(tmp.name,path)
        finally:
            tmp.close()
            os.unlink(tmp.name)
