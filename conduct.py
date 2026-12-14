"""Interpret common absolute and relative changes to the current musical plan."""
from dataclasses import dataclass
import re


NOTES = ("C", "C#", "D", "E♭", "E", "F", "F#", "G", "A♭", "A", "B♭", "B")
STYLES = {
    "Techno": (r"techno|科技舞曲", "driving techno, four-on-the-floor electronic kick, pulsing synth bass, hi-hats"),
    "House": (r"house|浩室", "house dance music, four-on-the-floor kick, bright synth chords"),
    "电子舞曲": (r"电子舞曲|edm", "electronic dance music with punchy drums and synths"),
    "放克": (r"放克|funk", "syncopated funk groove with slap bass and choppy electric guitar"),
    "摇滚": (r"摇滚|rock", "rock band with distorted electric guitar, bass and live drums"),
    "巴萨诺瓦": (r"巴萨诺瓦|波萨诺瓦|bossa\s*nova", "bossa nova with nylon guitar and syncopated percussion"),
    "爵士": (r"爵士|jazz", "acoustic jazz ensemble with swinging drums, upright bass and piano"),
    "嘻哈": (r"嘻哈|hip[ -]?hop", "hip hop instrumental with a broken beat and deep bass"),
    "Lo-fi": (r"lo[ -]?fi|低保真", "lo-fi beats with warm keys and dusty drums"),
    "古典": (r"古典|classical", "classical chamber music with lyrical strings"),
    "雷鬼": (r"雷鬼|reggae", "reggae with offbeat guitar and deep bass"),
    "氛围": (r"氛围音乐|氛围乐|ambient", "ambient instrumental, slow evolving pads and spacious textures"),
}


@dataclass(frozen=True)
class Plan:
    bpm: int
    key: str
    style: str = ""

    def change(self, text):
        bpm, key, style = self.bpm, self.key, self.style
        for fragment in re.split(r"[,，。;；]", text):
            phrase = re.sub(r"\s+", "", fragment)
            if re.search(r"(?:别|不必|不要)(?:再)?(?:转调|变速|变|换|转|加速|减速|提速)", phrase):
                continue
            tempo = re.search(r"(加快|加速|提速|提高|快|减慢|减速|降速|降低|放慢|慢)(\d{1,3})(%|bpm|拍)", phrase, re.I)
            absolute = re.search(r"(?:速度|调到|升到|调至|加速到|减速到|提速到|降速到|放慢到|加快到|bpm)[为改到至:=：]*(\d{1,3})(?!\d|个?半音)|(\d{1,3})(?:bpm|拍每分钟)", phrase, re.I)
            if tempo:
                sign = -1 if re.search("减|慢|降", tempo[1]) else 1
                n = int(tempo[2])
                bpm += sign * (round(bpm * n / 100) if tempo[3] == "%" else n)
            elif absolute:
                bpm = int(absolute[1] or absolute[2])
            elif re.search("快一点|快点|快一些|提速|加速|加快|慢一点|慢点|慢一些|减速|放慢|降速", phrase):
                bpm += -8 if re.search("慢|减速|降速", phrase) else 8
            if not 60 <= bpm <= 160:
                raise ValueError("目标速度需在 60 到 160 BPM 之间")
            pitch = re.search(r"(升|降)?([A-Ga-g])([#♯♭b]?)(大调|小调|major|minor)", phrase, re.I)
            relative = re.search(r"(升高?|降低?|上移|下移)([一两二三四五六七八九十\d]+)?个?(半音|全音|半个调|半调)", phrase)
            if pitch:
                accidental = {"升": "#", "降": "♭", "♯": "#", "b": "♭"}.get(pitch[1] or pitch[3], pitch[3])
                key = pitch[2].upper() + accidental + (" major" if pitch[4].lower() in ("大调", "major") else " minor")
            elif relative:
                letter, mode = key.split()
                step = relative[2] or "1"
                n = int(step) if step.isnumeric() and step.isascii() else "零一二三四五六七八九十".find(step.replace("两", "二"))
                if n < 0:
                    raise ValueError("请用数字指定升降几个半音")
                semitones = n * (2 if relative[3] == "全音" else 1)
                base = NOTES.index(letter[0]) + {"#": 1, "♭": -1}.get(letter[1:], 0)
                key = NOTES[(base + (-semitones if relative[1][0] in "降下" else semitones)) % 12] + " " + mode
            if re.search("保持|保留|不要|别换", phrase) and not re.search("换成|转为|改成", phrase):
                continue
            for name, (pattern, _) in STYLES.items():
                if re.search(pattern, fragment, re.I):
                    style = name
                    break
        return Plan(bpm, key, style)

    def differences(self, previous):
        if self.key != previous.key:
            yield "转到 " + self.key.replace(" major", " 大调").replace(" minor", " 小调")
        if self.bpm != previous.bpm:
            yield f"速度改为 {self.bpm} BPM"
        if self.style != previous.style and self.style:
            yield "切换到" + self.style
