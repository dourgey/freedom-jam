"""Create listening copies with one common gain. All measurements use the raw WAV."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf


def export(source, dest):
    dest.mkdir(parents=True, exist_ok=True)
    data = json.loads((source / "metrics.json").read_text("utf8"))
    peak = max(c["peak_dbfs"] for c in data["chapters"])
    gain = min(1., .93 / 10**(peak/20))
    with sf.SoundFile(str(source / "jam.wav")) as track:
        rate = track.samplerate
        def excerpt(filename, begin, end, fade):
            first, last = int(rate*begin), min(int(rate*end), len(track))
            if first >= last:
                return
            track.seek(first)
            with sf.SoundFile(str(dest / filename), "w", rate, 2, format="MP3",
                              bitrate_mode="VARIABLE", compression_level=.14) as output:
                while track.tell() < last:
                    offset = track.tell()
                    x = track.read(min(4*rate, last-offset), dtype="float32")
                    t = np.arange(offset, offset+len(x))
                    edge = np.minimum((t-first)/(.20*rate), (last-t-1)/(fade*rate))
                    x *= np.minimum(edge, 1)[:,None]*gain
                    output.write(x)
        excerpt("night-rain.mp3", 0, data["summary"]["seconds"], 3.)
        excerpt("first-handoff.mp3", 51, 83, .5)
        excerpt("after-ten-minutes.mp3", 591, 634, .5)
    for name in ["events.jsonl", "metrics.json"]:
        shutil.copyfile(source / name, dest / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local listening copies · ACE Music https://acemusic.ai")
    parser.add_argument("source", nargs="?", type=Path, default=Path("runs/jazz"))
    parser.add_argument("--dest", type=Path, default=Path("results"))
    args = parser.parse_args()
    export(args.source, args.dest)
