"""Rehearse successive musical changes through the loopback player, capturing its PCM."""
import argparse
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

RATE = 48_000
THEME = "小型爵士三重奏，钢琴即兴，清晰的步行贝斯，稳定的爵士鼓律动，钢琴为主奏"
CUES = ("转到 E 大调，保持速度和配器", "加速到 128 BPM，保持调性和配器",
        "换成 Techno 电子舞曲，四拍底鼓和合成器低音，保持速度和调性")


def fetch(route, data=None):
    req = Request("http://127.0.0.1:8765/" + route,
                  data=None if data is None else json.dumps(data).encode("utf8"),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=15) as res:
        return res.read() if route.startswith("next?") else json.load(res)


def run(out, seed, cues=CUES, theme=THEME):
    out.mkdir(parents=True, exist_ok=True)
    params = dict(theme=theme, bpm=96, key="D minor")
    if seed is not None:
        params["seed"] = seed
    job = fetch("start", params)["id"]
    log = dict(initial=params, turns=[], plans=[], packets=[])
    seen = set()
    start = time.monotonic()
    sent = 0
    try:
        with (out/"stream.f32").open("wb") as raw:
            while time.monotonic() - start < 480:
                pcm = fetch("next?id=" + job)
                if pcm:
                    raw.write(pcm)
                    raw.flush()
                    log["packets"].append([round(time.monotonic()-start, 3), raw.tell()/(8*RATE)])
                for f in Path(".local").glob("tmp*/*/events.jsonl"):
                    try:
                        events = [json.loads(line) for line in f.read_text(encoding="utf8").splitlines()]
                    except (ValueError, OSError):
                        continue
                    metadata = next((e["metadata"] for e in events if e["event"] == "metadata"), None)
                    if metadata and f.parent not in seen:
                        seen.add(f.parent)
                        seed = next((e["seed"] for e in events if "seed" in e), None)
                        log["plans"].append(dict(seed=seed, **metadata))
                        print("plan", seed, metadata["bpm"], metadata["keyscale"], flush=True)
                if not raw.tell():
                    continue
                turns = log["turns"] = fetch("status?id=" + job)["cues"]
                # Submit the next direction during sampling, before the next
                # window publishes. This test measures adherence, not latency.
                if sent < len(cues) and (not sent or turns[-1]["target"] is not None):
                    print(fetch("steer", {"id": job, "text": cues[sent]}), flush=True)
                    sent += 1
                if (len(turns) == len(cues) and turns[-1]["state"] == "scheduled"
                        and raw.tell() / (8*RATE) > turns[-1]["target"] + 24):
                    print([c["target"] for c in turns], flush=True)
                    break
            else:
                raise TimeoutError("Control test exceeded 480 s")
    finally:
        fetch("stop", {"id": job})
        (out/"events.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    run(args.out, args.seed)
