"""Offline checks for short jam excerpts. Only PCM enters the estimators.

The pulse can be a subdivision or a multiple of the beat. Key correlations
and gaps are evidence for a tonal centre, not calibrated probabilities. The
spectral descriptors quantify timbre and activity, not membership in a genre.
"""
from math import gcd

import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.signal import correlate, find_peaks, resample_poly


def _spectrum(x, size, hop):
    """RMS across channels avoids cancellation when stereo channels disagree."""
    frames = np.lib.stride_tricks.sliding_window_view(x, size, axis=0)[::hop]
    win = np.hanning(size).astype(np.float32)
    power = np.abs(rfft(frames[:, 0] * win)) ** 2
    for channel in range(1, x.shape[1]):
        power += np.abs(rfft(frames[:, channel] * win)) ** 2
    return np.sqrt(power / x.shape[1])


def _pulse(mag, rate, hop):
    # Positive spectral flux on a log scale, frame interval about 10 ms.
    logmag = np.log1p(mag * (100 / max(mag.max(), 1e-8)))
    flux = np.maximum(np.diff(logmag, axis=0), 0).sum(axis=1)
    env = gaussian_filter1d(flux.astype(float), 1.5)
    env -= gaussian_filter1d(env, 40)
    missing = dict(bpm=None, bpm_strength=0., bpm_candidates=[], bpm_scores=[], onsets_per_s=0.)
    # Low-level beating in sustained chords can be very periodic.
    if env.std() < max(.01, .012 * logmag.sum(axis=1).mean()):
        return missing
    attacks, _ = find_peaks(env, distance=8, height=.5*env.std(), prominence=.6*env.std())
    missing["onsets_per_s"] = round(len(attacks) * rate / (hop * len(env)), 2)
    if len(attacks) < 5 or len(env) < 500:
        return missing
    ac = correlate(env, env, method="fft")[len(env)-1:]
    ac /= ac[0]
    # Seek coherent pulses across the first four beats, with no preferred BPM.
    bpm = np.arange(50., 200.01, .1)
    lag = 60 * rate / (hop * bpm)
    curve = CubicSpline(np.arange(len(ac)), ac)
    scores = sum(w * curve(n * lag)
                 for n, w in enumerate((.46, .27, .16, .11), 1))
    peaks = find_peaks(np.r_[-np.inf, scores, -np.inf])[0] - 1
    candidates, strengths = [], []
    best = float(scores.max())
    for i in peaks[np.argsort(-scores[peaks])]:
        if scores[i] < max(.1, .35 * best) or len(candidates) == 3:
            break
        if all(abs(bpm[i] - other) > .04 * other for other in candidates):
            candidates.append(round(float(bpm[i]), 1))
            strengths.append(round(float(scores[i]), 3))
    return dict(bpm=candidates[0] if candidates else None, bpm_strength=round(best, 3),
                bpm_candidates=candidates, bpm_scores=strengths, onsets_per_s=missing["onsets_per_s"])


# Krumhansl-Kessler major / minor profiles in ascending semitone order.
_PROFILES = (
    (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88),
    (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17),
)
_NOTES = "C C# D D# E F F# G G# A A# B".split()


def _tonality(x, rate):
    # Longer windows separate the lower semitones. Use spectral peaks with
    # parabolic interpolation, allowing a common detuning away from A440.
    g = gcd(rate, 6000)
    mag = _spectrum(resample_poly(x, 6000//g, rate//g, axis=0), 2048, 480)
    t, k = np.nonzero((mag[:, 1:-1] > mag[:, :-2]) & (mag[:, 1:-1] >= mag[:, 2:]))
    k += 1
    keep = (k >= 16) & (k < 620) & (mag[t, k] > .06 * mag.max(axis=1)[t])
    t, k = t[keep], k[keep]
    left, mid, right = mag[t, k-1], mag[t, k], mag[t, k+1]
    shift = .5 * (right-left) / np.maximum(2*mid-left-right, 1e-9)
    pitch = 69 + 12 * np.log2((k + shift) * 6000 / (2048 * 440))
    tuning_vector = np.sum(mid * np.exp(2j*np.pi*pitch))
    tuning = np.angle(tuning_vector) / (2*np.pi)
    midi = np.rint(pitch - tuning)
    weight = np.sqrt(mid) * np.exp(-.5 * ((pitch - tuning - midi) / .25) ** 2)
    frames = np.zeros((len(mag), 12))
    np.add.at(frames, (t, midi.astype(int) % 12), weight)
    # Keep one loud chord from drowning out the rest of the excerpt.
    frames /= np.maximum(frames.sum(axis=1, keepdims=True), 1e-8)
    chroma = frames.mean(axis=0)
    chroma /= max(chroma.sum(), 1e-8)
    result = dict(chroma=chroma.round(4).tolist(), key=None, key_correlation=0.,
                  key_margin=0., key_candidates=[])
    if (chroma.std() < .012 or np.count_nonzero(chroma > .055) < 3
            or abs(tuning_vector) < .08 * mid.sum()):
        return result
    profiles = [np.roll(p, i) for p in _PROFILES for i in range(12)]
    scores = np.corrcoef([chroma, *profiles])[0, 1:]
    order = np.argsort(-scores)[:3]
    names = [f"{_NOTES[i % 12]} {'major' if i < 12 else 'minor'}" for i in order]
    best, second = scores[order[:2]]
    result.update(key=names[0] if best >= .4 else None, key_correlation=round(float(best), 3),
                  key_margin=round(float(best - second), 3), key_candidates=names)
    return result


def measure(pcm, rate=48000):
    """Return JSON-safe metrics for a 14–28 s floating-point (samples, channels) excerpt.

    Centroid and 85% rolloff use summed magnitudes over 30 Hz to 16 kHz.
    Bass (<180 Hz) and treble (>=3 kHz) are percentages of power in this range.
    """
    x = np.asarray(pcm, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not x.shape[1] or rate < 8000 or len(x) < rate or not np.isfinite(x).all():
        raise ValueError("Expected at least one second of finite PCM at 8 kHz or above")
    hop = round(rate / 100)
    size = round(rate * 2048 / 48000)
    hz = rfftfreq(size, 1/rate)
    band = (hz >= 30) & (hz <= 16000)
    mag = _spectrum(x, size, hop)[:, band]
    hz = hz[band]
    rms = np.sqrt(np.mean(x*x, dtype=float))
    out = dict(rms_dbfs=round(float(20*np.log10(max(rms, 1e-10))), 2),
               centroid_hz=None, rolloff85_hz=None, bass_pct=None, treble_pct=None)
    if rms > 1e-6:
        summed = mag.sum(axis=0, dtype=float)
        power = np.sum(mag*mag, axis=0, dtype=float)
        if summed.sum() > 0:
            out.update(centroid_hz=round(float(np.average(hz, weights=summed)), 1),
                       rolloff85_hz=round(float(hz[np.searchsorted(summed.cumsum(), .85*summed.sum())]), 1),
                       bass_pct=round(float(100*power[hz < 180].sum()/power.sum()), 3),
                       treble_pct=round(float(100*power[hz >= 3000].sum()/power.sum()), 3))
    return {**out, **_pulse(mag, rate, hop), **_tonality(x, rate)}


def summarize(folder, dest):
    """Measure the same 16 s interval in each take, skipping each transition."""
    import json
    import soundfile as sf

    rate = 48000
    x = np.fromfile(folder/"stream.f32", dtype="<f4").reshape(-1, 2)
    rows = json.loads((folder/"events.json").read_text(encoding="utf8"))
    starts = [0.] + [c["target"] for c in rows["turns"]]
    ends = starts[1:] + [len(x)/rate]
    rows["seconds"] = ends[-1]
    rows["measurements"] = []
    for a, b in zip(starts, ends):
        if b-a < 18:
            raise ValueError("Need at least 18 seconds between commands")
        excerpt = x[round((a+2)*rate):round((a+18)*rate)]
        stats = measure(excerpt)
        rows["measurements"].append(dict(start=a, offset=2, duration=16, **stats))
        print(a, stats["bpm_candidates"], stats["key_candidates"], stats["key_margin"],
              stats["centroid_hz"], stats["bass_pct"])
    dest.mkdir(exist_ok=True, parents=True)
    (dest/(folder.name + ".json")).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8")
    x[-rate:] *= np.linspace(1., 0., rate)[:, None]
    sf.write(dest/(folder.name + ".mp3"), x, rate, format="MP3", compression_level=.14)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--dest", type=Path, default=Path("results"))
    args = parser.parse_args()
    summarize(args.folder, args.dest)
