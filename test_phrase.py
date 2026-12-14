"""Synthetic tests for local handoff timing, independent of model weights."""
import unittest

import numpy as np

from phrase import choose_cut


def drum_loop(bpm, phase):
    pcm = np.zeros((491040, 2), dtype=np.float32)
    t = np.arange(6000) / 48000
    kick = np.exp(-35 * t) * np.sin(2 * np.pi * 90 * t)
    for i, onset in enumerate(np.arange(phase, 10.22, 60 / bpm)):
        start = round(onset * 48000)
        part = pcm[start:start + len(kick), 0]
        part[:] = kick[:len(part)] * (1 if i % 4 == 0 else .36)
    # Averaging channels before detecting attacks would lose this signal.
    pcm[:, 1] = -pcm[:, 0]
    return pcm


class PhraseTests(unittest.TestCase):
    def test_cut_just_before_downbeat(self):
        for bpm in (60, 73, 88, 96, 113, 120, 139, 160):
            for phase in (0., .03, .1, .2, .52, 1.05):
                with self.subTest(bpm=bpm, phase=phase):
                    offset = choose_cut(drum_loop(bpm, phase), bpm)
                    self.assertIn(offset, range(80, 241, 2))
                    bar = 240 / bpm
                    beat = phase + round((offset/25 - phase) / bar) * bar
                    # An edit is quantized to 80 ms. Energy detection uses a 10 ms hop.
                    self.assertGreaterEqual(beat - offset/25, -.01)
                    self.assertLessEqual(beat - offset/25, .09)

    def test_tempo_drift(self):
        for actual in (93.12, 95.2, 99.36):
            point = choose_cut(drum_loop(actual, .2), 96) / 25
            nearest = .2 + round((point - .2) * actual/240) * 240/actual
            self.assertLessEqual(abs(point - nearest), .09)

    def test_low_confidence_prefers_rest(self):
        pcm = np.full((491040, 2), .1, np.float32)
        pcm[6*48000:7*48000] = 0
        point = choose_cut(pcm, 120) / 25
        self.assertGreaterEqual(point, 6.08)
        self.assertLess(point, 7.)

    def test_safe_fallback(self):
        for level in (0., .1, np.nan):
            pcm = np.full((491040, 2), level, np.float32)
            self.assertEqual(choose_cut(pcm, 120), 100)
            self.assertEqual(choose_cut(pcm, 60), 200)
            self.assertIn(choose_cut(pcm, 160), range(80, 241, 2))
        self.assertEqual(choose_cut(np.empty((0, 2)), 120), 100)


if __name__ == "__main__":
    unittest.main()
