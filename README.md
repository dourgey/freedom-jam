# Freedom Jam

一台可以边听边指挥的本地即兴播放器。给 [ACE Music](https://acemusic.ai) V1 Flash 一个主题，浏览器会持续播放新生成的纯音乐。想换个方向时，输入「让萨克斯接过钢琴的短句」，听到回应后再说「让它短一点，多留些空白」。

**Windows x64 · 本地 GPU 推理 · 48 kHz 立体声 · 中文对话控制**

[听一段转调、加速与换风格](results/controls.mp3) · [快速开始](#快速开始) · [对话控制实验](DIALOGUE.md) · [长时间续写实验](REPORT.md)

![Freedom Jam 播放中的波形、当前目标调性与下一次变速的倒计时](results/dialogue-live.png)

## 先听一段

下面的录音均由本地模型生成。时间对应各自文件里的播放位置。若 GitHub 未显示播放器，可在文件页点击 **Download raw file** 下载试听。

| 录音 | 值得听的几个位置 |
| --- | --- |
| [爵士到 Techno，约 99 秒](results/controls.mp3) | 0:24 尝试转到 E 大调，0:47 加速到 128 BPM，1:12 换成电子舞曲 |
| [慢下来，换成放克，约 145 秒](results/slow-funk.mp3) | 1:13 放慢到 80 BPM，2:00 听切分吉他和贝斯进场 |
| [萨克斯接句，约 122 秒](results/dialogue.mp3) | 0:29 萨克斯接过旋律，1:10 尝试缩短回应，1:49 要求回到最初的主题 |
| [夜雨爵士，11 分 16 秒](results/night-rain.mp3) | 纯续写实验，后半段能听出短句逐渐重复。[只听跨过十分钟的片段](results/after-ten-minutes.mp3) |

## 快速开始

安装脚本在 **Windows x64、RTX 4060 Ti 16 GB** 上验证过。需要 PowerShell、[Git](https://git-scm.com/)、[uv](https://docs.astral.sh/uv/) 和可运行 CUDA 13 版 PyTorch 的 NVIDIA 驱动。模型权重约 9.27 GB，另需为 Python 环境和编译缓存预留空间。其他平台和显存配置尚未验证。

首次安装前请阅读 [ACE Music 权重社区许可](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/24af681c6be59f85cca8213a898de2e0b854ea04/LICENSE)。在 PowerShell 中运行以下命令。

```powershell
git clone https://github.com/dourgey/freedom-jam.git
Set-Location freedom-jam
.\setup.ps1
.\start.ps1
```

1. 打开 [http://127.0.0.1:8765/](http://127.0.0.1:8765/)，输入音乐主题，例如「夜雨中的爵士三重奏，温暖的电钢琴、拨弦贝斯和轻柔的刷鼓」。
2. 选择速度和调性，点击 **开始即兴**。首次加载模型和编译可能需要几分钟。播放时保持终端和网页打开。
3. 在 **即兴对话** 输入下一句要求，按回车发送。等倒计时结束再发下一句，方便分辨每次变化。
4. 点击 **停止即兴** 结束播放。服务空闲约两分钟后释放模型，按 `Ctrl+C` 可退出服务。

以后从项目目录运行 `.\start.ps1` 即可。端口被占用时可以运行 `.\start.ps1 -Port 8766` 并打开相应地址。

首次安装会从 GitHub、PyPI、PyTorch 和 Hugging Face 下载依赖。脚本把固定版本的上游源码和权重放在项目的 `.local\` 目录，用 uv 在 `$HOME\.cache\freedom-jam\env` 创建 Python 3.13 环境。播放器仅监听本机回环地址，一次支持一场演奏，生成时无需云端 API。

## 怎么指挥

| 想做什么 | 可以这样说 |
| --- | --- |
| 改变领奏 | 让萨克斯接过钢琴的短句，用上行旋律回应 |
| 接着追问 | 让它的回应再短一点，音区低一些，鼓点慢慢退掉 |
| 改变调性 | 转到 E 大调 / 升两个半音 |
| 改变速度 | 加速到 128 BPM / 放慢到 80 BPM / 快一点 / 减慢 10% |
| 切换风格 | 换成放克 / 换成 Techno 电子舞曲，四拍底鼓和合成器低音 |
| 恢复开场设置 | 回到最初的主题 |

支持 60 至 160 BPM，拍号固定为 4/4。「快一点」和「慢一点」默认调整 8 BPM。同一切换点最多合并四条待处理指令。最近四次对话和当前演奏要求会进入后续生成。回到主题会恢复初始提示、目标速度与调性，模型会重新演奏。

### 多久能听到变化

播放器会保留已经排进播放队列的音乐。在 [一次浏览器实测](results/slow-funk.json) 中，三次指令分别等待 **25、44、47 秒**，观察到的 133 秒播放中没有耗尽缓冲。倒计时依照实际播放进度更新，缓冲耗尽时暂停。

界面显示的是**目标速度和调性**。两次加速到 128 BPM 后，录音估计值分别为 128.0 和 127.8 BPM。两次要求转到 E 大调，只有一次把 E 大调检出为首选。大幅改编可能连旋律一起改变，单个乐器也可能继续演奏。更多结果见[对照录音和测量方法](DIALOGUE.md)。

## 工作原理

- [对话与音乐参数](directions.py)结合[本地解析规则](conduct.py)识别乐器、音区、速度、调性和风格。原文也会送给音乐模型。
- [生成引擎](jam.py)滚动保留最近的音乐 token、音频隐变量和波形。在没有新指令时，每个乐章约 61 秒，每两个乐章重新编曲一次，缓解长时间重复。
- [衔接算法](phrase.py)在尚未发出的音频里寻找起音前的低谷和重拍。普通变奏沿用前一句的声音，转调、变速或换风格会重新起段，用原速度的一拍交叉淡化。
- [本地服务](server.py)串行使用 GPU，[浏览器播放器](web/player.js)通过 Web Audio 调度双声道音频。初次播放至少预缓冲 6 秒，网页缓冲超过 24 秒时暂停拉取，降至 18 秒后继续。

## 测试与复现

完成安装后，在项目目录运行单元测试。测试不加载模型权重。

```powershell
$bin = Join-Path $HOME '.cache\freedom-jam\env\Scripts'
$env:Path = "$bin;$env:Path"
$env:PYTHONUTF8 = '1'
$python = Join-Path $bin 'python.exe'
& $python -m unittest discover -v
```

要复现[长时间续写基准](REPORT.md)，先关闭播放器服务以释放显存，再在同一终端运行以下命令。请为每次实验选择新的输出目录。

```powershell
& $python benchmark.py --seed 614 --chapters 11 --out runs/repeat
& $python analyze.py runs/repeat
& $python export_audio.py runs/repeat --dest runs/repeat/listen
```

基准直接保存音频和到达时间，默认关闭定期重新编曲与浏览器限流。原始 WAV 每小时约占 1.38 GB。要复测转调、变速和风格切换，请按[对话实验的复测步骤](DIALOGUE.md#复测)启动本地服务。

## 上游项目

Freedom Jam 使用 [ACE Music](https://acemusic.ai) 的 [V1 Flash 源码](https://github.com/ACE-Music/ACE-Music-V1-Flash/tree/f2a5da7254dd8721c67af88935448150e75cb853) 与 [Hugging Face 权重](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/tree/24af681c6be59f85cca8213a898de2e0b854ea04)。仓库只包含播放器、实验代码、测量记录与试听材料。上游代码和权重分别适用各自的许可，计划对外提供服务时请先查阅[权重许可](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/24af681c6be59f85cca8213a898de2e0b854ea04/LICENSE)。
