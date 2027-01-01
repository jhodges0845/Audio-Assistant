"""Historical trajectory metrics on immutable PCM, without a corpus runner.

Research diagnostic callback only: no data authorization, final evaluation,
thresholds, selection, listening claims, file access or production defaults.
"""
import math

import numpy as np

from buzz import measure as buzz_measure
from prospective_diagnostic import valid_pcm, MAX_BYTES
from training_cli import align
from trajectory import acoustic, FS


METRICS = (
    "envelope_db",
    "delta_db",
    "low_band_energy_db",
    "periodicity_1500_3500_abs_error",
    "upper_band_3500_7500_abs_error_db",
)
# The existing acoustic extractor uses a 10 ms hop at 16 kHz.
MAX_FRAMES = MAX_BYTES // 2 // (FS // 100) + 2


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _waveform(raw):
    require(valid_pcm(raw), "invalid diagnostic PCM")
    wave = np.frombuffer(raw, dtype="<i2").astype(float) / 32768
    require(float(wave.std()) > 0, "constant diagnostic waveform")
    return wave


def _features(wave):
    env, shape, level = acoustic.features(wave, FS)
    n = len(env)
    require(2 <= n <= MAX_FRAMES and env.shape == (n, 52)
            and shape.ndim == 2 and shape.shape[0] == n and shape.shape[1] > 0
            and level.shape == (n,), "invalid acoustic feature shape")
    require(all(np.isfinite(x).all() for x in (env, shape, level))
            and (level >= 0).all(), "invalid acoustic features")
    return env, shape, level


def _buzz(wave):
    values = np.asarray(buzz_measure(np.ascontiguousarray(wave)))
    require(values.shape == (10,) and np.isfinite(values).all(),
            "undefined artifact metrics")
    return values


def score_pair(source_pcm, rendered_pcm, target_pcm):
    """Return the five trajectory-study metrics for one paired PCM input.

    Source and rendered length must agree; target length can differ. DTW
    correspondence depends only on source and target, not on the candidate.
    The existing historical formulas operate here on quantized PCM16, not
    the original study's floating render. No acoustic result is perceptual.
    """
    require(all(valid_pcm(x) for x in (source_pcm, rendered_pcm, target_pcm))
            and len(rendered_pcm) == len(source_pcm), "invalid diagnostic PCM lengths")
    source, rendered, target = map(_waveform, (source_pcm, rendered_pcm, target_pcm))
    try:
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            a, b, out = map(_features, (source, target, rendered))
            require(a[1].shape[1] == b[1].shape[1] and out[0].shape == a[0].shape,
                    "unaligned diagnostic features")
            active = a[2] > .035 * a[2].max()
            adjacent = active[1:] & active[:-1]
            require(active.any() and adjacent.any(), "no adjacent active source frames")

            # Same source-to-target path and rounded target indices as the
            # historical trajectory_study.evaluate; the standalone Python
            # aligner shares the original DTW costs, tie order and traceback.
            path = align(a, (np.arange(len(b[0]))[:, None], b[1]))
            require(path.shape == (len(a[0]), 1) and np.isfinite(path).all()
                    and (path >= 0).all() and (path <= len(b[0]) - 1).all(),
                    "invalid diagnostic alignment")
            idx = np.rint(path[:, 0]).astype(int)
            require((np.diff(idx) >= 0).all(), "nonmonotonic diagnostic alignment")
            ref = b[0][idx]
            env = out[0]
            delta = np.diff(env, axis=0) - np.diff(ref, axis=0)

            target_buzz = _buzz(target)
            rendered_buzz = _buzz(rendered)
            result = (
                float(np.abs(env - ref)[active].mean()),
                float(np.abs(delta)[adjacent].mean()),
                float(rendered_buzz[0]),
                float(abs(rendered_buzz[7] - target_buzz[7])),
                float(abs(rendered_buzz[8] - target_buzz[8])),
            )
    except FloatingPointError as exc:
        raise ValueError("undefined diagnostic metrics") from exc
    require(all(math.isfinite(x) for x in result), "undefined diagnostic metrics")
    return dict(zip(METRICS, result))
