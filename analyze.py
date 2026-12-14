"""Summarize a benchmark trace. Audio checks here do not rate musical quality."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, correlate

RATE = 48000


def pulse(pcm):
    """Approximate pulse, independent of the prompt. Half/double tempo errors are possible."""
    mono = resample_poly(pcm.mean(axis=1), 1, 4)
    windows = np.lib.stride_tricks.sliding_window_view(mono, 1024)[::120]
    spectrum = np.abs(np.fft.rfft(windows * np.hanning(1024), axis=1))
    onset = np.maximum(0, np.diff(np.log1p(10*spectrum), axis=0)).mean(axis=1)
    onset -= onset.mean()
    ac = correlate(onset, onset, method="fft")[len(onset)-1:]
    lags = np.arange(38, 101)
    score = ac[lags] + .5*ac[2*lags] + .25*ac[3*lags]
    i = int(np.argmax(score))
    frac = 0.
    if 0 < i < len(score)-1:
        a, b, c = score[i-1:i+2]
        if a+c != 2*b:
            frac = 0.5*(a-c)/(a+c-2*b)
    return round(float(6000 / (lags[i]+frac)), 1)


def fingerprints(pcm):
    # One 100 ms spectral slice, pooled over 32 approximately logarithmic bands.
    mono = pcm[:len(pcm)//4800*4800].mean(axis=1).reshape(-1,4800)
    spectrum = np.abs(np.fft.rfft(mono * np.hanning(4800), axis=1))
    edges = np.rint(np.geomspace(6, 800, num=33)).astype(int)
    bands = np.add.reduceat(spectrum, edges, axis=1)[:,:-1] / np.diff(edges)
    return np.log1p(bands)


def recurrence(features, length=100):
    # Every 10 s compare a 10 s excerpt to all non-overlapping 10 s windows,
    # on a 0.1 s grid. Center each frequency band to suppress persistent timbre.
    x = features - features.mean(axis=0)
    if len(x) < 2*length:
        return None
    windows = np.lib.stride_tricks.sliding_window_view(x, length, axis=0)
    flat = np.ascontiguousarray(windows.reshape(len(windows), -1), dtype="float32")
    flat /= np.maximum(np.linalg.norm(flat,axis=1,keepdims=True),1e-6)
    scores = flat[::length] @ flat.T
    positions = np.arange(len(scores))*length
    scores[np.abs(positions[:,None] - np.arange(len(flat))[None,:]) < length] = -np.inf
    usable = np.isfinite(scores.max(axis=1))
    i, j = np.unravel_index(scores.argmax(), scores.shape)
    return dict(excerpt_s=length/10, checked=int(usable.sum()), max_cosine=float(scores[i,j]),
                best_pair_s=[int(positions[i])/10,int(j)/10],
                median_best=float(np.median(scores.max(axis=1)[usable])))


def db(rms):
    return round(20 * np.log10(max(1e-10, float(rms))), 2)


def analyze(folder):
    rows = [json.loads(line) for line in (folder / "events.jsonl").read_text("utf8").splitlines()]
    packets = [r for r in rows if "packet" in r]
    chapters = [r for r in rows if "chapter" in r]
    starts = [p["start"] for i,p in enumerate(packets) if i == 0 or p["packet"] != packets[i-1]["packet"]]
    # With no queue limit, packet i must arrive before its first sample is due.
    start_time = next(p["t"] for p in packets if (p["start"]+p["frames"])/RATE >= 6)
    margins = [start_time + p["start"]/RATE - p["t"] for p in packets if p["t"] > start_time]
    arrivals = np.diff([p["t"] for p in packets])
    elapsed = np.diff([0]+[c["elapsed"] for c in chapters])
    stats = dict(model_load_s=rows[0]["load_s"], first_pcm_s=packets[0]["t"],
                 playable_after_s=start_time, count=len(packets),
                 generation_s=chapters[-1]["elapsed"], longest_packet_interval_s=max(arrivals),
                 smallest_unbounded_margin_s=min(margins), late_packets=sum(m < 0 for m in margins),
                 chapter_times_s=elapsed.round(3).tolist(),
                 rolled=sum(c["rollover"] for c in chapters))
    sections, joins, features = [], [], []
    with sf.SoundFile(str(folder / "jam.wav")) as f:
        assert f.samplerate == RATE and f.channels == 2
        assert len(f) == sum(p["frames"] for p in packets)
        stats["seconds"] = len(f)/RATE
        stats["rtf"] = stats["generation_s"]/stats["seconds"]
        for i, start in enumerate(starts):
            end = starts[i+1] if i+1 < len(starts) else len(f)
            f.seek(start)
            x = f.read(end-start, dtype="float32")
            if not np.isfinite(x).all():
                raise RuntimeError("Invalid audio")
            width = RATE//10
            levels = np.sqrt(np.mean(x[:len(x)//width*width].reshape(-1,width,2)**2, axis=(1,2)))
            low = np.flatnonzero(np.diff(np.r_[False, levels < 1e-3, False]))
            sections.append(dict(chapter=i+1, start=start/RATE, duration=len(x)/RATE,
                                 rms_dbfs=db(np.sqrt(np.mean(x**2))), peak_dbfs=db(np.abs(x).max()),
                                 longest_below_minus60_s=max((low[1::2]-low[::2]).tolist(),default=0)/10,
                                 estimated_bpm=pulse(x) if len(x) >= RATE*8 else None,
                                 recurrence=recurrence(fingerprints(x)),
                                 sha256=hashlib.sha256(x).hexdigest()))
            if i:
                # Compare the inter-packet sample step to ordinary steps in +/- 1 s.
                for label, offset in (("packet", 0), ("new_tokens", 256*1920)):
                    if start + offset < RATE or start + offset + RATE >= len(f):
                        continue
                    f.seek(start+offset-RATE)
                    y = f.read(2*RATE,dtype="float32")
                    steps = np.abs(np.diff(y, axis=0)).max(axis=1)
                    jump = steps[RATE-1]
                    joins.append(dict(kind=label, time=(start+offset)/RATE, sample_jump=float(jump),
                                      jump_percentile=round(100*float((steps <= jump).mean()), 2),
                                      level_before_dbfs=db(np.mean(y[:RATE]**2)**.5),
                                      level_after_dbfs=db(np.mean(y[RATE:]**2)**.5)))
        f.seek(0)
        for block in f.blocks(blocksize=RATE*30, dtype="float32"):
            if len(block) >= RATE//10:
                features.append(fingerprints(block))
    stats["recurrence"] = recurrence(np.concatenate(features))
    return dict(summary=stats, chapters=sections, joins=joins)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze Freedom Jam audio · ACE Music https://acemusic.ai")
    parser.add_argument("folder", nargs="?", type=Path, default=Path("runs/jazz"))
    args = parser.parse_args()
    result = analyze(args.folder)
    (args.folder/"metrics.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result["summary"], indent=2))
