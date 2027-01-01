"""Procedural non-speech fixtures for the historical metric callback."""
import unittest
from unittest.mock import patch

import numpy as np

import diagnostic_scorer as scorer
from buzz import measure as buzz_measure
from training_cli import align
from trajectory import acoustic, FS


def fixture(n, f0, phase):
    t = np.arange(n) / FS
    # Slowly varying synthetic harmonics, not speech or a recorded identity.
    cycles = f0 * t + .3 * np.sin(2 * np.pi * 2 * t + phase)
    wave = (.8 + .15 * np.cos(2 * np.pi * 3 * t)) * (
        .35 * np.sin(2 * np.pi * cycles) +
        .12 * np.sin(4 * np.pi * cycles + phase) +
        .09 * np.sin(6 * np.pi * cycles + phase) +
        .05 * np.sin(16 * np.pi * cycles) +
        .03 * np.sin(32 * np.pi * cycles)
    )
    return np.rint(wave * 32768).astype("<i2").tobytes()


def wave(raw):
    return np.frombuffer(raw, dtype="<i2").astype(float) / 32768


def independent_metrics(source, rendered, target, target_buzz, rendered_buzz):
    a, b = (acoustic.features(wave(p), FS) for p in (source, target))
    output = acoustic.features(wave(rendered), FS)[0]
    idx = np.rint(align(a, (np.arange(len(b[0]))[:, None], b[1]))[:, 0]).astype(int)
    active = a[2] > .035 * a[2].max()
    adjacent = active[1:] & active[:-1]
    target = b[0][idx]
    return dict(zip(scorer.METRICS, (
        float(abs(output - target)[active].mean()),
        float(abs(np.diff(output, axis=0) - np.diff(target, axis=0))[adjacent].mean()),
        float(rendered_buzz[0]),
        float(abs(rendered_buzz[7] - target_buzz[7])),
        float(abs(rendered_buzz[8] - target_buzz[8])),
    )))


class ScorerTests(unittest.TestCase):
    def setUp(self):
        self.source = fixture(16000, 130, .1)
        self.rendered = fixture(16000, 190, .2)
        self.target = fixture(19200, 210, .4)

    def test_exact_alignment_and_five_metrics_with_different_target_length(self):
        # Actual envelope/STFT and DTW. Independent distinctive artifact
        # values isolate the historical band/index selection from pitch tracking.
        target_buzz = [float(i) for i in range(10)]
        rendered_buzz = [float(2*i-20) for i in range(10)]
        expected = independent_metrics(self.source, self.rendered, self.target,
                                       target_buzz, rendered_buzz)
        with patch.object(scorer, "buzz_measure", side_effect=(target_buzz, rendered_buzz)) as buzz:
            actual = scorer.score_pair(self.source, self.rendered, self.target)
        self.assertEqual(actual, expected)
        self.assertEqual(buzz.call_count, 2)
        np.testing.assert_array_equal(buzz.call_args_list[0].args[0], wave(self.target))
        np.testing.assert_array_equal(buzz.call_args_list[1].args[0], wave(self.rendered))

    def test_actual_historical_artifact_measurement(self):
        # Hosted pinned research environment: use the real WORLD-based
        # measurement, not a fake pitch tracker or identity claim.
        target_buzz = buzz_measure(np.ascontiguousarray(wave(self.target)))
        rendered_buzz = buzz_measure(np.ascontiguousarray(wave(self.rendered)))
        self.assertTrue(np.isfinite(target_buzz).all())
        self.assertTrue(np.isfinite(rendered_buzz).all())
        self.assertEqual(scorer.score_pair(self.source, self.rendered, self.target),
                         independent_metrics(self.source, self.rendered, self.target,
                                             target_buzz, rendered_buzz))

    def test_invalid_pcm_refused_before_feature_or_artifact_work(self):
        constant = np.ones(16000, dtype="<i2").tobytes()
        for source, rendered, target in (
            (bytearray(self.source), self.rendered, self.target),
            (self.source, self.rendered[:-2], self.target),
            (self.source, self.rendered, self.target+b"x"),
            (self.source, self.rendered, b"\0"*1280),
            (constant, self.rendered, self.target),
        ):
            with self.subTest(shape=tuple(len(x) for x in (source, rendered, target))):
                with patch.object(scorer.acoustic, "features") as features, \
                     patch.object(scorer, "buzz_measure") as buzz:
                    with self.assertRaises(ValueError):
                        scorer.score_pair(source, rendered, target)
                features.assert_not_called()
                buzz.assert_not_called()

    def test_bad_alignment_refused_before_artifact_work(self):
        n = len(acoustic.features(wave(self.source), FS)[0])
        for path in (np.zeros((n, 2)), np.full((n, 1), np.nan),
                     np.full((n, 1), 1e6), np.arange(n)[::-1, None]):
            with patch.object(scorer, "align", return_value=path), \
                 patch.object(scorer, "buzz_measure") as buzz:
                with self.assertRaisesRegex(ValueError, "alignment"):
                    scorer.score_pair(self.source, self.rendered, self.target)
            buzz.assert_not_called()

    def test_nonfinite_or_isolated_active_frames_refused(self):
        a = acoustic.features(wave(self.source), FS)
        bad = a[0].copy()
        bad[0, 0] = np.nan
        isolated = np.zeros_like(a[2])
        isolated[0] = 1
        for row in ((bad, a[1], a[2]), (a[0], a[1], isolated)):
            with patch.object(scorer.acoustic, "features", return_value=row), \
                 patch.object(scorer, "buzz_measure") as buzz:
                with self.assertRaises(ValueError):
                    scorer.score_pair(self.source, self.rendered, self.source)
            buzz.assert_not_called()

    def test_undefined_artifact_measurement_refused(self):
        for values in ([0.0]*9, [0.0]*9+[float("nan")], [float("inf")]*10):
            with patch.object(scorer, "buzz_measure", side_effect=([0.0]*10, values)):
                with self.assertRaisesRegex(ValueError, "undefined artifact"):
                    scorer.score_pair(self.source, self.rendered, self.target)


if __name__ == "__main__":
    unittest.main()
