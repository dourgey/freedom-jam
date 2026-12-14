"""Choose a musical handoff in ACE's uncommitted stereo tail, without a second model."""
import numpy as np

# 48 kHz -> 10 ms analysis hops. ACE edits on pairs of 40 ms music tokens.
HOP = 480
CUTS = np.arange(80, 241, 2)


def _beat(onsets, nominal):
    """Refine the requested tempo within 5% using repeated attack intervals."""
    centered = onsets - onsets.mean()
    ac = np.correlate(centered, centered, "full")[len(onsets) - 1:]
    if ac[0] < 1e-8:
        return None
    periods = nominal * np.linspace(.95, 1.05, 61)
    # Include backbeats and bar accents even if some beats have no clear attack.
    lags = np.arange(1, 5)[:, None] * periods
    support = np.interp(lags, np.arange(len(ac)), ac / ac[0]).mean(axis=0)
    best = np.argmax(support)
    return periods[best] if support[best] >= .12 else None


def choose_cut(pending, bpm, minimum=80):
    """Offset from the start of pending PCM, in even token frames (80 through 240).

    Prefer a quiet pickup into a repeating four-beat accent. This estimates a local
    downbeat, not the harmonic structure of the entire performance.
    """
    bpm = float(bpm)
    if not np.isfinite(bpm) or not 60 <= bpm <= 160:
        bpm = 96
    beat = 6000 / bpm  # 10 ms hops per quarter note
    cuts = CUTS[CUTS >= min(minimum, CUTS[-1])]
    # With no musical evidence, allow roughly two bars of existing material.
    bar_tokens = 240 / bpm * 25
    nominal_cut = 2 * bar_tokens if 2 * bar_tokens >= cuts[0] else 3 * bar_tokens
    fallback = int(cuts[np.argmin(abs(cuts - nominal_cut))])
    audio = np.asarray(pending, dtype=np.float32)
    if audio.ndim != 2 or audio.shape[1] != 2 or len(audio) < 1000 * HOP:
        return fallback
    blocks = audio[:min(1024, len(audio) // HOP) * HOP].reshape(-1, HOP, 2)
    # Independent channel energies also work for phase-inverted stereo.
    energy = np.sqrt(np.einsum("ijk,ijk->i", blocks, blocks) / (2 * HOP))
    peak = energy.max()
    if not np.isfinite(peak) or peak < 1e-4:
        return fallback
    energy /= peak
    # Positive energy changes locate attacks. Smoothing tolerates a few hops of swing.
    attack = np.maximum(0, np.diff(energy, prepend=energy[0]))
    smooth = np.convolve(attack, np.hanning(13), mode="same")
    if smooth.max() < .08:
        return fallback
    period = _beat(smooth, beat)
    positions = cuts * 4
    before = energy[positions[:, None] + np.arange(-8, 0)].mean(axis=1)
    quiet = 1 - np.clip(before / max(.05, np.percentile(energy, 80)), 0, 1)
    if period is None:
        # No reliable groove. Choose a pronounced rest, otherwise use the tempo prior.
        if np.ptp(quiet) < .2:
            return fallback
        return int(cuts[np.argmax(quiet - .15 * abs(cuts - fallback) / 160)])

    # Score every legal cut just *before* a possible attack. Pool evidence from
    # equally spaced beats and from every fourth beat in both directions.
    offsets = np.arange(-28, 29)
    grid = positions[:, None] + 4 + offsets * period
    # Each legal point represents an 80 ms interval. Take the strongest attack
    # in it so a perfectly quantized beat doesn't fall between candidate centers.
    envelope = np.lib.stride_tricks.sliding_window_view(smooth, 9).max(axis=-1)
    matches = np.interp(grid, np.arange(len(envelope))[6:] + 4, envelope[6:],
                        left=np.nan, right=np.nan)
    beats = np.nanmean(matches, axis=1)
    bars = np.nanmean(matches[:, offsets % 4 == 0], axis=1)
    local = matches[:, offsets == 0].ravel()
    score = (.3 * beats / max(beats.max(), 1e-6)
             + .4 * bars / max(bars.max(), 1e-6)
             + .1 * local / smooth.max() + .2 * quiet)
    # Prefer earlier equivalent opportunities to reduce control latency.
    return int(cuts[np.argmax(score - .06 * (cuts - 80) / 160)])
