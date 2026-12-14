"""A bounded rolling cursor for ACE Music v1 Flash (pinned in setup.ps1)."""
import argparse
import copy
import json
import os
import secrets
import tempfile
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
from acemusic.backend import add_model_arguments, worker_commands
from acemusic.host.logging_setup import configure
from acemusic.options import validate_options
from acemusic.pipeline import Pipeline
from acemusic.session import Session
from acemusic.timeline import CONTEXT, HOP, SAMPLES_PER_FRAME, SAMPLE_RATE, Timeline

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / ".local"
DEFAULT_THEME = "夜雨中的爵士三重奏，温暖的电钢琴、拨弦贝斯和轻柔的刷鼓"
KEEP = HOP + CONTEXT
CHAPTER = 3 * HOP * SAMPLES_PER_FRAME


class MovementMixer:
    """Hold one bar for a possible new arrangement, never fade ordinary continuations."""
    def __init__(self, publish, bpm):
        self.publish = publish
        self.bar = round(SAMPLE_RATE * 240 / bpm)
        self.tail = None
        self.fresh = False
        self.chapter = 0

    def push(self, chapter, data):
        if self.tail is not None:
            if self.fresh:
                # One bar by the requested tempo. This cannot establish downbeat phase.
                n = min(len(data), len(self.tail))
                ramp = np.linspace(0, np.pi/2, n, dtype=np.float32)[:, None]
                mix = self.tail[-n:] * np.cos(ramp) + data[:n] * np.sin(ramp)
                data = np.concatenate([self.tail[:-n], mix, data[n:]])
            elif chapter != self.chapter:
                self.publish(self.chapter, self.tail)
            else:
                data = np.concatenate([self.tail, data])
        self.fresh = False
        self.chapter = chapter
        self.tail = data[-self.bar:].copy()
        if len(data) > self.bar:
            self.publish(chapter, data[:-self.bar])

    def finish(self):
        if self.tail is not None:
            self.publish(self.chapter, self.tail)
            self.tail = None


def load_pipeline():
    # Windows, single consumer GPU, no speculative drafter. Keep the two workers warm.
    configure("jam")
    os.environ.setdefault("ACEMUSIC_LOW_VRAM", "1")
    os.environ.setdefault("ACEMUSIC_AUDIO_VRAM_GIB", "4.8")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
    os.environ.setdefault("PYTHONUTF8", "1")
    parser = argparse.ArgumentParser()
    add_model_arguments(parser)
    models = LOCAL / "models"
    args = parser.parse_args([
        "--models", str(models), "--target", str(models / "lm-int8"),
        "--backend", "pytorch", "--lm-backend", os.getenv("JAM_BACKEND", "vllm"),
        "--kv-cache-memory-bytes", str(1024**3), "--gpu-memory-utilization", "0.4",
    ])
    pipe = Pipeline(worker_commands(args), LOCAL / "logs")
    try:
        for worker in set(pipe.workers.values()):
            worker.wait_ready()
        return pipe
    except BaseException:
        pipe.close()
        raise


def roll(state, timeline, cut=None, *, history=CONTEXT):
    """Discard LM look-ahead past the last rendered frame and rebase all three timelines."""
    end = len(timeline.latent)
    if end < KEEP or timeline.committed != (end - CONTEXT) * SAMPLES_PER_FRAME:
        raise ValueError("Expected a stable, non-final DiT boundary")
    skip = end - KEEP
    if cut is not None:
        if not 0 < cut <= CONTEXT or cut % 2:
            raise ValueError("A cue must start on a token pair inside the uncommitted tail")
        if not 0 < history <= CONTEXT or history % 2:
            raise ValueError("Invalid cue history")
        # A short musical pickup gives a new soloist more freedom. The caller
        # delivers the unedited part before the start of this pickup.
        end = end - CONTEXT + cut
        skip = end - history
    first, last = state["music_id_range"]
    positions = [i for i, t in enumerate(state["ids"]) if first <= t <= last]
    if len(positions) < end:
        raise ValueError("Rendered frames exceed music context")
    carry = copy.deepcopy(state)
    carry.pop("lm_complete", None)
    carry["ids"] = state["ids"][positions[skip]:positions[end - 1] + 1]
    carry["music_tokens"] = state["music_tokens"][skip:end]
    if [t - first for t in carry["ids"] if first <= t <= last] != carry["music_tokens"]:
        raise ValueError("Music ids do not match retained token codes")
    new = Timeline(timeline.redo, fixed_window=True)
    new.latent = timeline.latent[skip:end].copy()
    first_sample = max(0, skip * SAMPLES_PER_FRAME - timeline.committed)
    new.pending = timeline.pending[first_sample:(cut or CONTEXT)*SAMPLES_PER_FRAME].copy()
    new.committed = max(0, timeline.committed - skip * SAMPLES_PER_FRAME)
    new.retake = cut is not None
    return carry, new


@lru_cache(maxsize=1)
def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(LOCAL / "models/lm-int8/tokenizer.json"))


def redirect(session, caption):
    """Write one plan in ACE's no-ABC layout for both the LM and the DiT."""
    from acemusic.lm import contract
    o = session.options
    user = contract.prepare_user_prompt(o["caption"], "")
    chat = contract.build_chat_prompt(user + "\n\n# Reference\nnone\nuse_abc: false")
    plan = (f"<think>\nbpm: {o['bpm']:g}\ncaption: {json.dumps(caption, ensure_ascii=False)}"
            f"\nduration: {o['duration']:g}\nkeyscale: {o['keyscale']}"
            "\nlanguage: unknown\ntimesignature: 4\n</think>")
    meta = contract.parse_cot_metadata(plan)
    condition = dict(caption=caption, lyrics="", duration_seconds=o["duration"],
                     bpm=meta["bpm"], timesignature="4", keyscale=o["keyscale"],
                     vocal_language="unknown", caption_source="user_input")
    prefix = tokenizer().encode(chat + plan + "\n\n", add_special_tokens=False).ids
    # Sample from the retained music IDs exactly once, outside of the chat.
    if not session.state:
        session.state = dict(ids=[], music_tokens=[])
    session.state.update(stage="music", prefix=prefix, plan=plan, metadata=meta, condition=condition)
    session.emit("metadata", metadata=meta, condition=condition)


class StreamSession(Session):
    """Only publish newly committed frames. Do not persist a growing PCM or token archive."""

    def __init__(self, directory, options, cursor, deliver, directions=None):
        super().__init__(directory, options)
        if cursor:
            self.state, self.timeline = cursor
        self.base = self.timeline.committed
        self.deliver = deliver
        self.sent = 0
        self.boundary = False
        self.windows = 0
        self.directions = directions
        self.minimum_cut = None

    def try_steer(self, ahead):
        """Interrupt speculative LM work if a complete window can cover a new take."""
        if ahead < 13 or not self.lock.acquire(blocking=False):
            return
        try:
            if (not self.windows or self.cancelled.is_set() or not self.directions.pending()
                    or self.on_cancel is None or self.state.get("lm_complete")
                    or len(self.state["music_tokens"]) - len(self.timeline.latent) >= HOP
                    or self.timeline.committed != (len(self.timeline.latent)-CONTEXT)*SAMPLES_PER_FRAME):
                return
            # Budget ~21 s for a new render. Only jump back to the most recent
            # stable tail. Never withdraw a packet already sent to the browser.
            self.minimum_cut = max(80, int(np.ceil((21 - ahead) * SAMPLE_RATE / SAMPLES_PER_FRAME)))
            self.boundary = True
            self.request_cancel()
        finally:
            self.lock.release()

    def save(self):
        # Transient jobs are never loaded as library sessions.
        pass

    def append(self, start, values, *, retained=False):
        if not len(values):
            return
        if start != self.base + self.sent or retained:
            raise RuntimeError("Non-contiguous audio")
        self.sent += len(values)
        self.emit("audio", start=start, end=start + len(values), sample_rate=SAMPLE_RATE)
        stable = (len(self.timeline.latent) - CONTEXT) * SAMPLES_PER_FRAME
        whole = stable == start + len(values)
        if whole:
            self.windows += 1
        if whole and self.windows >= 3:
            self.boundary = True
            self.request_cancel()   # Stop LM speculation before any playback backpressure.
        self.deliver(np.asarray(values, dtype="<f4"))
        # Check *after* downstream backpressure as well. Never branch on the
        # decoder's first, partial packet, which has no complete latent yet.
        if whole and not self.boundary and self.directions and self.directions.pending():
            self.boundary = True
            self.request_cancel()


def stream(pipe, emit, stop, theme=DEFAULT_THEME, bpm=96, key="D minor", seed=None,
           chapters=None, observe=lambda event: None, register=lambda session: None,
           replan_every=0, directions=None):
    """One long-form instrumental, with a fresh sampling seed at every handoff."""
    seed = secrets.randbits(30) if seed is None else seed
    caption = (theme + ". Instrumental, no vocals. Live ensemble improvisation, "
               "a steady pulse, evolving variations on a recurring motif, "
               "musicians trading phrases. Continuous performance, no fade-out.")
    cursor = None
    published = 0
    batch = []
    target = 0
    def publish(chapter, pcm):
        nonlocal published, batch
        emit(chapter, pcm)
        published += len(pcm)
        if batch and published > target and not stop.is_set():
            directions.mark(batch, target/SAMPLE_RATE, ready=True)
            batch = []

    mixer = MovementMixer(publish, bpm) if replan_every or directions else None
    arrange = (
        "Lead with a memorable melodic phrase, leaving space between phrases.",
        "A new syncopated motif led by the rhythm section, with sparse melodic answers.",
        "A contrasting lyrical solo above softer accompaniment, gradually building.",
        "Playful call and response, a new harmonic progression with the same instrumentation.",
    )
    movement = age = 0
    index = 0
    started = perf_counter()
    previous = None
    opening = theme
    deliver = mixer.push if mixer else publish
    while not stop.is_set() and (chapters is None or index < chapters):
        index += 1
        old_lead = directions.parts.get("lead") if directions else None
        prior = directions.plan if directions else None
        batch = directions.take() if directions else []
        cut = None
        if batch:
            age = 0
            target = published
            if previous is not None and previous.boundary:
                from phrase import choose_cut
                cut = choose_cut(previous.timeline.pending, bpm, previous.minimum_cut or 80)
                target += len(mixer.tail) + cut * SAMPLES_PER_FRAME
                mixer.fresh = False
                if directions.plan != prior:
                    # A new tempo, key or genre fights a locked acoustic pickup.
                    # Finish the old phrase and bring in a new take over one beat.
                    fade = round(60 * SAMPLE_RATE / bpm)
                    target -= fade
                    mixer.finish()
                    end = cut * SAMPLES_PER_FRAME
                    publish(index - 1, previous.timeline.pending[:end-fade])
                    mixer.tail = previous.timeline.pending[end-fade:end].copy()
                    mixer.fresh = True
                    cursor = None
                else:
                    history = 64 if directions.parts.get("lead") != old_lead else 144
                    cursor = roll(previous.state, previous.timeline, cut, history=history)
                if cursor and previous.minimum_cut:
                    # Release old material through the pickup, reserving the final
                    # 640 ms to blend the two decodes of the same locked latents.
                    intro = (cut - 16) * SAMPLES_PER_FRAME
                    branch = cursor[1]
                    branch.committed += len(branch.pending) - 16 * SAMPLES_PER_FRAME
                    branch.pending = branch.pending[-16 * SAMPLES_PER_FRAME:].copy()
                    deliver(index - 1, previous.timeline.pending[:intro])
                    if mixer:
                        mixer.finish()
                elif cursor and cut > history:
                    deliver(index - 1, previous.timeline.pending[:(cut-history)*SAMPLES_PER_FRAME])
            bpm, key = directions.plan.bpm, directions.plan.key
            mixer.bar = round(SAMPLE_RATE * 240 / bpm)
            directions.mark(batch, target/SAMPLE_RATE)
        previous = None
        instruction = directions.describe(caption) if directions else caption
        if mixer and not batch:
            instruction += " " + arrange[movement % len(arrange)]
        options = validate_options(dict(
            caption=instruction, lyrics="", bpm=bpm, keyscale=key, timesignature=4,
            duration=240, abc=False, fixed_window=True, streaming=True,
            seed=(seed + index - 1) % (2**31),
        ))
        with tempfile.TemporaryDirectory(dir=LOCAL) as tmp:
            session = StreamSession(Path(tmp), options, cursor, lambda x: deliver(index, x), directions)
            if directions and (batch or cursor is None):
                focus = directions.condition(theme)
                if batch:
                    redirect(session, focus or opening)
                elif focus:
                    redirect(session, focus + " " + arrange[movement % len(arrange)])
            register(session)
            try:
                if stop.is_set():
                    break
                pipe.run(session)
            finally:
                register(None)
            if stop.is_set():
                break
            if session.status == "failed":
                errors = [e["message"] for e in session.events if e["event"] == "error"]
                raise RuntimeError(errors[-1] if errors else "Model generation failed")
            if not session.sent:
                raise RuntimeError("No new audio from model")
            if index == 1 and not batch:
                opening = session.state["condition"]["caption"]
            # Early EOS releases its tail through Timeline.finish. Re-plan the next
            # movement from the same theme instead of recycling a terminal token.
            cursor = roll(session.state, session.timeline) if session.boundary else None
            previous = session
            age += 1
            if mixer and ((replan_every and age >= replan_every) or cursor is None):
                movement += 1
                age = 0
                cursor = None
                mixer.fresh = True
            tokens = session.state["music_tokens"]
            observe(dict(chapter=index, seed=options["seed"], elapsed=perf_counter()-started,
                         seconds=session.sent/SAMPLE_RATE, rollover=bool(cursor),
                         plan=session.state["metadata"], rendered=len(session.timeline.latent),
                         sampled=len(tokens), kept=len(cursor[0]["music_tokens"]) if cursor else 0))
    if mixer and not stop.is_set():
        mixer.finish()
