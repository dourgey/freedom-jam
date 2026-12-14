"""Record actual PCM arrival times at unrestricted throughput, with no speaker output."""
import argparse
import json
import os
import threading
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf

from jam import DEFAULT_THEME, SAMPLE_RATE, load_pipeline, stream


def benchmark(pipe, opts, loaded):
    opts.out.mkdir(parents=True, exist_ok=True)
    with (opts.out / "events.jsonl").open("w", encoding="utf8", buffering=1) as log, sf.SoundFile(
        str(opts.out / "jam.wav"), "w", SAMPLE_RATE, 2, subtype="FLOAT"
    ) as audio:
        start = perf_counter()

        def report(data):
            line = json.dumps(data, ensure_ascii=False)
            print(line, flush=True)
            log.write(line + "\n")

        report(dict(load_s=loaded, theme=opts.theme, bpm=opts.bpm, key=opts.key,
                    backend=os.getenv("JAM_BACKEND", "vllm"), seed=opts.seed,
                    low_vram=os.getenv("ACEMUSIC_LOW_VRAM"), depth=os.getenv("ACEMUSIC_LOOP_DEPTH", "2")))

        def record(chapter, pcm):
            elapsed = perf_counter() - start
            if not np.isfinite(pcm).all():
                raise RuntimeError("Nonfinite PCM")
            report(dict(packet=chapter, t=elapsed, start=audio.tell(), frames=len(pcm),
                        peak=float(np.abs(pcm).max()), rms=float(np.mean(pcm**2)**0.5)))
            audio.write(pcm)
            audio.flush()

        stream(pipe, record, threading.Event(), theme=opts.theme, bpm=opts.bpm, key=opts.key,
               seed=opts.seed, chapters=opts.chapters, observe=report)
        seconds = audio.tell() / SAMPLE_RATE
        report(dict(total_audio=seconds, rtf=(perf_counter() - start) / seconds))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Freedom Jam · ACE Music https://acemusic.ai")
    parser.add_argument("--chapters", type=int, default=11)
    parser.add_argument("--seed", type=int, default=614)
    parser.add_argument("--theme", default=DEFAULT_THEME)
    parser.add_argument("--key", default="D minor")
    parser.add_argument("--bpm", type=int, default=96)
    parser.add_argument("--out", type=Path, default=Path("runs/jazz"))
    opts = parser.parse_args()
    begin = perf_counter()
    pipeline = load_pipeline()
    try:
        benchmark(pipeline, opts, perf_counter() - begin)
    finally:
        pipeline.close()
