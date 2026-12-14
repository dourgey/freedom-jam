"""No model or GPU required. A synthetic timeline is used only for this regression test."""
import hashlib
import unittest

import numpy as np
from acemusic.timeline import CODEC_TAIL, CONTEXT, HOP, SAMPLE_RATE, SAMPLES_PER_FRAME, Timeline

from jam import KEEP, MovementMixer, roll
from server import validate


def cursor(n):
    codes = list(range(n))
    ids = [100 + i for i in codes]
    ids.insert(n // 2, 99999)
    return dict(music_tokens=codes, ids=ids, music_id_range=[100, 10000], lm_complete=True)


def synthetic(rebase, windows=176):
    timeline = Timeline(fixed_window=True)
    base = samples = rolls = peak = 0
    digest = hashlib.sha256()
    for n in range(windows):
        end = CONTEXT + (n + 1) * HOP
        window = timeline.next_window(end - base, False)
        frame = base + window.start
        z = np.broadcast_to(np.arange(frame, end, dtype=np.float32)[:,None], (KEEP, 128)).copy()
        nums = np.arange(frame*SAMPLES_PER_FRAME, end*SAMPLES_PER_FRAME - CODEC_TAIL, dtype=np.int64)
        pcm = ((nums % 65537) / 65536.).astype(np.float32)[:,None]
        begin, data = timeline.accept(window, z, np.concatenate([pcm, -pcm], 1))
        assert begin + base*SAMPLES_PER_FRAME == samples
        assert len(data) == HOP*SAMPLES_PER_FRAME
        samples += len(data)
        digest.update(data)
        peak = max(peak, len(timeline.latent))
        if rebase and (n+1) % 3 == 0:
            size = len(timeline.latent)
            # Include speculative ids which have no corresponding rendered latent yet.
            state, timeline = roll(cursor(size + 21), timeline)
            assert state["music_tokens"] == list(range(size-KEEP, size))
            assert "lm_complete" not in state
            base += size - KEEP
            rolls += 1
    start, tail = timeline.finish()
    assert start + base*SAMPLES_PER_FRAME == samples
    digest.update(tail)
    return dict(seconds=(samples + len(tail)) / SAMPLE_RATE, digest=digest.hexdigest(), rolls=rolls, peak=peak)


class Tests(unittest.TestCase):
    def test_mix(self):
        pcm = []
        mixer = MovementMixer(lambda ch,x: pcm.append(x), 120)
        n = mixer.bar
        a = np.linspace(0, .4, n*5*2, dtype=np.float32).reshape(-1, 2)
        b = np.full((n*3, 2), .6, np.float32)
        mixer.push(1, a[:n//3])
        mixer.push(1, a[n//3:2*n])
        mixer.push(2, a[2*n:])
        mixer.fresh = True
        mixer.push(3, b)
        mixer.finish()
        output = np.concatenate(pcm)
        self.assertEqual(len(output), len(a)+len(b)-n)
        np.testing.assert_array_equal(output[:4*n + 1], a[:4*n + 1])
        np.testing.assert_allclose(output[5*n-1:], b[n-1:], atol=1e-6)

    def test_hour(self):
        full, rolling = synthetic(False), synthetic(True)
        print(full, rolling)
        self.assertEqual(full["digest"], rolling["digest"])
        self.assertEqual(full["seconds"], rolling["seconds"])
        self.assertEqual(rolling["peak"], KEEP+3*HOP)

    def test_integrity(self):
        timeline = Timeline(fixed_window=True)
        timeline.latent = np.zeros((KEEP, 128))
        timeline.committed = HOP * SAMPLES_PER_FRAME
        state = cursor(KEEP)
        state["ids"][0] += 1
        with self.assertRaises(ValueError):
            roll(state, timeline)

    def test_controls(self):
        self.assertEqual(validate(dict(theme="rain", key="F♯ minor"))["key"], "F# minor")
        for args in [dict(theme=" "), dict(theme="x", bpm=20), dict(theme="x", key="C")]:
            with self.assertRaises(ValueError):
                validate(args)


if __name__ == "__main__":
    unittest.main()
