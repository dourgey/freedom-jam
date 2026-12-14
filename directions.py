"""Thread-safe conversation for one jam. The model sees the original theme and recent turns."""
from collections import deque
from dataclasses import asdict, dataclass
import re
from threading import Lock
from conduct import Plan, STYLES


@dataclass
class Cue:
    seq: int
    text: str
    reply: str
    bpm: int
    key: str
    style: str
    state: str = "queued"
    target: float | None = None


def returning(text):
    return bool(re.fullmatch(r"(?:请|现在|再)?(?:回到|回归|恢复|回|还原)(?:最初|一开始|起初|开头|原来|原始)?的?(?:主题|动机|旋律|样子|主旋律|感觉)[。！! ]*|/?reset", text, re.I))


# Translate common performance directions to the descriptive language of an
# ACE caption. Keep the original text for subtleties outside this vocabulary.
INSTRUMENTS = {
    "萨克斯": "saxophone", "小号": "trumpet", "长笛": "flute", "单簧管": "clarinet",
    "电钢琴": "electric piano", "钢琴": "piano", "键盘": "keys", "贝斯": "bass",
    "电吉他": "electric guitar", "吉他": "guitar", "大提琴": "cello", "小提琴": "violin",
    "弦乐": "strings", "合成器": "synthesizer", "二胡": "erhu", "古筝": "guzheng",
    "笛子": "bamboo flute", "手风琴": "accordion", "鼓": "drums",
}
LEAD = "|".join(INSTRUMENTS)
SHAPES = (
    ("contour", r"上行|向上爬|ascending", "上行回应", "ascending melodic answers"),
    ("contour", r"下行|向下走|descending", "下行回应", "descending melodic answers"),
    ("length", r"短一|短些|短促|缩短|shorter", "缩短乐句", "short staccato phrases"),
    ("length", r"长一|拉长|延长|longer", "拉长乐句", "long sustained phrases"),
    ("pitch", r"低一|低音区|降低音区|lower register", "转到低音区", "low register"),
    ("pitch", r"高一|高音区|提高音区|higher register", "转到高音区", "high register"),
    ("drums", r"减[少弱].{0,3}鼓|鼓.{0,4}(?:轻|弱|少|稀|减)", "减弱鼓点", "very light sparse percussion"),
    ("drums", r"(?:撤|去掉|不要|停|拿掉).{0,3}鼓|鼓.{0,6}(?:退|撤|消失|停|去掉)", "让鼓淡出", "percussion gradually fades to silence"),
    ("drums", r"(?:加|恢复).{0,3}鼓|鼓.{0,4}(?:回来|强|密集|突出)", "加强鼓点", "prominent pulsing drums"),
    ("space", r"留白|空白|稀疏|空隙|疏朗|留出空间|sparse", "多留空白", "sparse texture with long pauses"),
    ("space", r"密一点|紧密|密集|密度提高", "加密节奏", "dense interlocking rhythms"),
    ("energy", r"克制|安静|温柔|柔和|轻一点|平静|舒缓", "收住力度", "quiet restrained dynamics"),
    ("energy", r"激烈|激昂|热烈|爆发|高潮|强烈|推进", "逐渐推强", "a powerful crescendo"),
    ("motif", r"保留动机|重复动机|重复刚才|原来的动机", "保留动机", "variations on the same motif"),
    ("motif", r"新动机|换个动机|换一个动机|新旋律", "引入新动机", "a contrasting new melodic motif"),
    ("motif", r"对答|一问一答|呼应|轮流|call and response", "交替问答", "call and response"),
)


def interpret(text):
    changes = {}
    text = text.replace("萨克斯管", "萨克斯").replace("贝司", "贝斯")
    for phrase in re.split(r"[。，,！!?？、；;]", text):
        if re.search(r"不要|别让|去掉|拿掉|撤掉", phrase):
            continue
        lead = re.search(rf"({LEAD})(?:来|先|开始|慢慢|负责|做|成为|作为|当|的)?(?:接|主|独奏|领|solo|即兴|奏出|弹|吹|回应|登场|进来|带头)", phrase, re.I)
        if not lead:
            lead = re.search(rf"(?:换成|换到|换上|交给|改用|换|转给|改成)({LEAD})", phrase)
        if lead:
            name = lead[1]
            changes["lead"] = (name + "领奏", INSTRUMENTS[name] + " solo in the foreground")
    for slot, pattern, label, english in SHAPES:
        if re.search(pattern, text, re.I):
            changes[slot] = (label, english)
    return changes


class Directions:
    def __init__(self, bpm=96, key="D minor"):
        self._lock = Lock()
        self._history = deque(maxlen=20)
        self._turns = deque(maxlen=4)
        self.parts = {}
        self.opening = self.plan = Plan(bpm, key)
        self._seq = 0

    def add(self, text):
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= 180:
            raise ValueError("请用 1 到 180 个字描述下一句")
        text = " ".join(text.split())
        if "<|" in text or "</think>" in text:
            raise ValueError("请用自然语言描述你想听到的变化")
        with self._lock:
            pending = [c for c in self._history if c.state == "queued"]
            prior = self.plan
            if pending:
                last = pending[-1]
                prior = Plan(last.bpm, last.key, last.style)
            if returning(text):
                for cue in pending:
                    cue.state = "superseded"
                requested = self.opening
                reply = "接回开场主题，恢复起始速度和调性。"
            else:
                if len(pending) >= self._turns.maxlen:
                    raise ValueError("已有四条补充，等这一句进入生成后再发。")
                requested = prior.change(text)
                changes = interpret(text)
                if "lead" not in changes and re.search(r"它|刚才的|再让", text):
                    active = dict(self.parts)
                    for item in pending:
                        if returning(item.text):
                            active.clear()
                        active.update(interpret(item.text))
                    if "lead" in active:
                        changes = {"lead": active["lead"], **changes}
                summary = [*requested.differences(prior), *(x[0] for x in changes.values())]
                reply = ("下一句尝试" + "，".join(summary) + "。" if summary
                         else "把这条补充一起带入下一句。" if pending else "沿用当前速度和调性，把你的描述交给模型。")
            self._seq += 1
            cue = Cue(self._seq, text, reply, requested.bpm, requested.key, requested.style)
            self._history.append(cue)
            return asdict(cue)

    def snapshot(self):
        with self._lock:
            return [asdict(c) for c in self._history]

    def pending(self):
        with self._lock:
            return any(c.state == "queued" for c in self._history)

    def take(self):
        with self._lock:
            batch = [c for c in self._history if c.state == "queued"]
            for cue in batch:
                cue.state = "generating"
                self.plan = Plan(cue.bpm, cue.key, cue.style)
                if returning(cue.text):
                    self._turns.clear()
                    self.parts.clear()
                else:
                    self._turns.append(cue.text)
                    self.parts.update(interpret(cue.text))
            return batch

    def describe(self, theme):
        # Only called by the generation thread, which owns _turns.
        if not self._turns:
            return theme
        chain = " → ".join(self._turns)
        return (f"{self._turns[-1]}. {theme} "
                f"Recent directions in order, newest takes priority: {chain}.")

    def condition(self, theme):
        if not self._turns:
            return None
        lead = self.parts.get("lead", ("", "instrumental ensemble"))[1]
        details = [v[1] for k, v in self.parts.items() if k != "lead"]
        focus = ", ".join([lead, *details])
        if self.plan.style:
            style = STYLES[self.plan.style][1]
            return (f"Instrumental {style}. {self.plan.bpm} BPM, {self.plan.key}. "
                    f"{focus}. {self._turns[-1]}. A variation on the previous motif. No vocals.")
        if self.plan != self.opening:
            return (f"Instrumental music at {self.plan.bpm} BPM in {self.plan.key}. "
                    f"{theme}. {focus}. {self._turns[-1]}. Develop the main theme. No vocals.")
        return (f"Live instrumental performance featuring {focus}. "
                f"{self._turns[-1]}. A melodic reply over the same steady pulse. "
                f"Theme: {theme}. Instrumental, no vocals.")

    def mark(self, batch, target, ready=False):
        with self._lock:
            for cue in batch:
                cue.target = target
                if ready:
                    cue.state = "scheduled"
