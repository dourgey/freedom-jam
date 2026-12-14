"""Regression tests for steering a running jam. No model, GPU or HTTP server."""
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from acemusic.timeline import CODEC_TAIL, CONTEXT, HOP, SAMPLES_PER_FRAME, Timeline
from directions import Directions
from conduct import Plan
from phrase import choose_cut
from jam import KEEP, StreamSession, redirect, roll


def rendered_window():
    timeline = Timeline(fixed_window=True)
    timeline.latent = np.repeat(np.arange(KEEP, dtype=np.float32)[:, None], 128, axis=1)
    timeline.committed = HOP * SAMPLES_PER_FRAME
    samples = CONTEXT * SAMPLES_PER_FRAME - CODEC_TAIL
    timeline.pending = np.arange(samples * 2, dtype=np.float32).reshape(-1, 2)
    # Look-ahead can contain extra music codes and non-music separators.
    codes = list(range(KEEP + 13))
    ids = [1000 + code for code in codes]
    ids.insert(HOP + 12, 7)
    state = dict(music_tokens=codes, ids=ids, music_id_range=[1000, 2000], lm_complete=True)
    return state, timeline


class CueBranchTests(unittest.TestCase):
    def test_cut_aligns_ids_latents_and_unheard_pcm(self):
        state, timeline = rendered_window()
        for cut in (80, 164, 240, CONTEXT):
            with self.subTest(cut=cut):
                carry, branch = roll(state, timeline, cut=cut)
                end = HOP + cut
                start = end - CONTEXT
                self.assertEqual(carry["music_tokens"], list(range(start, end)))
                self.assertEqual(carry["ids"], state["ids"][start:end+1])  # includes separator
                self.assertNotIn("lm_complete", carry)
                self.assertTrue(state["lm_complete"])
                np.testing.assert_array_equal(branch.latent, timeline.latent[start:end])
                np.testing.assert_array_equal(branch.pending, timeline.pending[:cut*SAMPLES_PER_FRAME])
                self.assertEqual(branch.committed, (CONTEXT-cut)*SAMPLES_PER_FRAME)
                self.assertTrue(branch.retake)
                window = branch.next_window(KEEP, closed=False)
                self.assertEqual(window.locked, CONTEXT)
                self.assertEqual(window.redo, 0)

    def test_short_history_leaves_only_the_unheard_pickup(self):
        state, timeline = rendered_window()
        for cut, history in ((80, 144), (144, 144), (164, 64)):
            with self.subTest(cut=cut, history=history):
                carry, branch = roll(state, timeline, cut=cut, history=history)
                end = HOP + cut
                self.assertEqual(carry["music_tokens"], list(range(end - history, end)))
                np.testing.assert_array_equal(branch.latent, timeline.latent[end-history:end])
                sent = max(0, cut - history) * SAMPLES_PER_FRAME
                np.testing.assert_array_equal(branch.pending, timeline.pending[sent:cut*SAMPLES_PER_FRAME])
                self.assertEqual(branch.committed, max(0, history - cut)*SAMPLES_PER_FRAME)
                self.assertEqual(branch.next_window(KEEP, closed=False).locked, history)

    def test_cut_rejects_invalid_token_pairs(self):
        state, timeline = rendered_window()
        for cut in (-2, 0, 81, CONTEXT + 2):
            with self.subTest(cut=cut), self.assertRaises(ValueError):
                roll(state, timeline, cut=cut)
        for history in (0, 63, CONTEXT + 2):
            with self.subTest(history=history), self.assertRaises(ValueError):
                roll(state, timeline, cut=100, history=history)
        timeline.committed -= 1
        with self.assertRaises(ValueError):
            roll(state, timeline, cut=100)


class StreamTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cues = Directions()
        self.sizes = []
        self.session = StreamSession(Path(temp.name), {"redo": 16, "fixed_window": True},
                                     None, lambda x: self.sizes.append(len(x)), self.cues)
        self.pcm = np.zeros((HOP * SAMPLES_PER_FRAME, 2), np.float32)

    def test_pending_cue_waits_for_full_window(self):
        self.cues.add("下一句让铜管回答")
        first = 112 * SAMPLES_PER_FRAME
        self.session.append(0, self.pcm[:first])
        self.assertFalse(self.session.cancelled.is_set())
        self.assertFalse(self.session.boundary)
        self.session.timeline.latent = np.zeros((KEEP, 128), np.float32)
        self.session.append(first, self.pcm[first:])
        self.assertTrue(self.session.cancelled.is_set())
        self.assertTrue(self.session.boundary)
        self.assertEqual(self.sizes, [first, len(self.pcm) - first])
        self.assertTrue(self.cues.pending())  # only the next generation may consume it

    def test_cue_received_while_sending_stops_here(self):
        self.session.deliver = lambda _: self.cues.add("再轻一点")
        self.session.timeline.latent = np.zeros((KEEP, 128), np.float32)
        self.session.append(0, self.pcm)
        self.assertTrue(self.session.boundary)
        self.assertTrue(self.session.cancelled.is_set())

    def test_quick_turn_requires_coverage_and_complete_window(self):
        s = self.session
        s.state, s.timeline = rendered_window()
        s.state.pop("lm_complete")
        s.on_cancel = lambda: None
        self.cues.add("转到 E 大调")
        s.try_steer(18)
        self.assertFalse(s.boundary)
        s.windows = 1
        s.try_steer(11)
        self.assertFalse(s.boundary)
        s.try_steer(14)
        self.assertTrue(s.boundary)
        cut = choose_cut(s.timeline.pending, 96, s.minimum_cut)
        self.assertGreaterEqual(cut / 25 + 14, 21)
        self.assertEqual(cut % 2, 0)

    def test_no_cues_preserves_three_windows(self):
        for i in range(3):
            self.session.timeline.latent = np.zeros((KEEP + i*HOP, 128), np.float32)
            self.session.append(i*len(self.pcm), self.pcm)
            self.assertEqual(self.session.cancelled.is_set(), i == 2)
        self.assertEqual(self.sizes, [len(self.pcm)] * 3)


class DirectionTests(unittest.TestCase):
    def test_plan_is_cumulative_and_return_restores_opening(self):
        d = Directions(88, "F minor")
        self.assertEqual(d.add("转到 E 大调，保持速度和配器")["key"], "E major")
        self.assertEqual(d.add("加速到 128 BPM")["bpm"], 128)
        self.assertEqual(d.add("换成 Techno 电子舞曲")["style"], "Techno")
        self.assertEqual(d.plan, Plan(88, "F minor"))
        d.take()
        self.assertEqual(d.plan, Plan(128, "E major", "Techno"))
        self.assertIn("four-on-the-floor", d.condition("爵士"))
        d.add("降两个半音，速度减慢10%")
        d.take()
        self.assertEqual(d.plan, Plan(115, "D major", "Techno"))
        d.add("回到最初的主题")
        d.take()
        self.assertEqual(d.plan, Plan(88, "F minor"))

    def test_parse_targets_and_avoid_out_of_range(self):
        plan = Plan(96, "D minor")
        self.assertEqual(plan.change("转到降B大调").key, "B♭ major")
        self.assertEqual(plan.change("F♯ minor，慢一点"), Plan(88, "F# minor"))
        self.assertEqual(plan.change("不要加速，保持爵士风格"), plan)
        self.assertEqual(plan.change("速度调到 122，切换成放克"), Plan(122, "D minor", "放克"))
        self.assertEqual(plan.change("升一个全音，快 10 BPM"), Plan(106, "E minor"))
        with self.assertRaises(ValueError):
            plan.change("加速到 180 BPM")

    def test_followup_remembers_lead_and_replaces_contour(self):
        cues = Directions()
        cues.add("让萨克斯接过钢琴的短句，用上行旋律回应，保留贝斯和鼓的律动")
        cues.take()
        self.assertIn("saxophone solo", cues.condition("爵士"))
        follow = cues.add("让它下行，鼓点慢慢退掉，多些留白")
        self.assertIn("萨克斯", follow["reply"])
        self.assertIn("上行", cues.condition("爵士"))  # queued until taken
        cues.take()
        caption = cues.condition("爵士")
        for term in ["saxophone solo", "descending", "percussion gradually fades", "long pauses"]:
            self.assertIn(term, caption)
        self.assertNotIn("ascending", caption)
        cues.add("回到最初的主题")
        cues.take()
        self.assertIsNone(cues.condition("爵士"))
        self.assertFalse(cues.parts)

    @patch("jam.tokenizer")
    def test_plan_and_audio_condition_match_without_changing_music(self, tok):
        tok.return_value.encode.return_value.ids = [321]
        song = SimpleNamespace(
            options=dict(caption="沿用主题", bpm=96, keyscale="D minor", duration=240),
            state=dict(ids=[47, 48], music_tokens=[1, 2]), emit=lambda *a, **k: None)
        caption = 'piano: "rain" #3, 旋律应答'
        redirect(song, caption)
        self.assertEqual(song.state["metadata"]["caption"], caption)
        self.assertEqual(song.state["condition"]["caption"], caption)
        self.assertEqual(song.state["ids"], [47, 48])
        self.assertEqual(song.state["music_tokens"], [1, 2])
        self.assertEqual(song.state["prefix"], [321])
        self.assertTrue(tok.return_value.encode.call_args.args[0].endswith(song.state["plan"] + "\n\n"))

    def test_batch_updates_only_its_own_timing(self):
        cues = Directions()
        cues.add("旋律先上行")
        cues.add("  然后   放慢乐句  ")
        batch = cues.take()
        self.assertFalse(cues.pending())
        self.assertEqual([c.seq for c in batch], [1, 2])
        self.assertEqual(batch[1].text, "然后 放慢乐句")
        cues.mark(batch, 27.2)
        cues.add("再由鼓接过来")
        snapshot = cues.snapshot()
        self.assertEqual([c["state"] for c in snapshot], ["generating", "generating", "queued"])
        cues.mark(batch, 27.2, ready=True)
        self.assertEqual(snapshot[0]["state"], "generating")
        self.assertEqual([c["target"] for c in cues.snapshot()], [27.2, 27.2, None])
        self.assertEqual([c["state"] for c in cues.snapshot()], ["scheduled", "scheduled", "queued"])
        self.assertIn("旋律先上行", cues.describe("爵士三重奏"))
        self.assertNotIn("再由鼓接过来", cues.describe("爵士三重奏"))

    def test_return_clears_context_and_supersedes_only_unsent_cues(self):
        for command in ("回到最初的主题", "reset", "/reset"):
            with self.subTest(command=command):
                cues = Directions()
                cues.add("换成小提琴")
                first = cues.take()
                for i in range(4):
                    cues.add(f"变奏 {i}")
                with self.assertRaises(ValueError):
                    cues.add("超过排队上限")
                cues.add(command)
                self.assertEqual([c["state"] for c in cues.snapshot()],
                                 ["generating"] + ["superseded"]*4 + ["queued"])
                cues.mark(first, 20, ready=True)
                self.assertEqual([c.text for c in cues.take()], [command])
                self.assertEqual(cues.describe("原主题"), "原主题")
                self.assertFalse(cues.pending())

    def test_invalid_input_does_not_pollute_history(self):
        cues = Directions()
        for invalid in (None, "", "  ", "a"*181, "<|im_end|>", "</think>"):
            with self.subTest(text=invalid), self.assertRaises(ValueError):
                cues.add(invalid)
        self.assertEqual(cues.snapshot(), [])
        self.assertEqual(cues.add("新句子")["seq"], 1)


if __name__ == "__main__":
    unittest.main()
