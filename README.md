# 声阐 ShengChan

> “声”=语音声纹，“阐”=清晰呈现——把混杂的会议声音阐释成清楚的发言记录。

一个**完全离线**的桌面端会议应用：实时语音识别 + 说话人分离 + 声纹注册命名。
可同时采集**麦克风**（本地说话人）与**远程会议系统音**（远端参会人），自动识别
"谁在什么时候说了什么"，并把已注册的说话人显示为真实姓名。

---

## 目录

- [功能特性](#功能特性)
- [快速开始](#快速开始)
- [系统设计](#系统设计)
- [目录结构](#目录结构)
- [使用指南](#使用指南)
- [配置说明](#配置说明)
- [模型说明](#模型说明)
- [数据与安全](#数据与安全)
- [故障排查](#故障排查)
- [已知限制](#已知限制)
- [后续扩展](#后续扩展)

---

## 功能特性

| 能力 | 实现 | 说明 |
|------|------|------|
| 麦克风采集 | sounddevice (PortAudio) | Windows / macOS / Linux 通用 |
| 远程会议音采集 | soundcard 回环 | Windows WASAPI 直连；macOS 需 BlackHole；Linux 用 PulseAudio monitor |
| 语音识别 | FunASR Paraformer-large | 中文优化，含 VAD 端点检测 |
| 标点 | CT-Transformer **large**（升级） | 更大的标点模型，断句更准（首次下载约 1.1GB）|
| 说话人分离 | **ERes2NetV2**（升级）逐句声纹 + 跨窗口追踪 | 比 CAM++ 更新的声纹模型；自实现追踪器稳定区分说话人 |
| 声纹注册/命名 | 自研声纹库 | 新说话人**自动入库**；双向改名同步；误识别可冻结/移除/转移样本纠正 |
| 双轨显示 | 本地 / 远端 | 麦克风与系统音分开转写、分开录音 |
| 设备自适应 | CUDA → MPS → CPU | 有显卡用显卡，无显卡自动回退 CPU，UI 可手动切换 |
| 配置驱动 | `config.yaml` | 模型/设备/声纹阈值/分块参数均从单一配置文件读取 |
| 完全离线 | 首次下载一次，之后零联网 | 启动校验模型，缺失才下载；下载后不再检查更新（启动约 8 秒）|
| 记录留存 | WAV + 日志 | `recordings/` 存双轨录音，`meeting_*.log` 存转写（改名时同步更新） |

---

## 快速开始

### 环境要求

- **Python 3.10+**（本项目实测 Python 3.14）
- 麦克风；抓远程会议音还需系统回环支持（见下）
- 硬盘预留约 2 GB（依赖 + 模型）

### 1. 创建虚拟环境

```bash
python -m venv .venv
```

激活：
- Windows：`.venv\Scripts\activate`
- macOS/Linux：`source .venv/bin/activate`

下文所有 `pip` / `python` 命令均在**已激活的虚拟环境**中执行；也可不激活，
直接用 `.venv\Scripts\python.exe`（Windows）或 `.venv/bin/python`（macOS/Linux）。

> 本项目已附一个创建好的 `.venv`。`.venv` 是虚拟环境，`src` 是源码包，两者作用不同。

### 2. 安装 PyTorch（务必先单独装）

按你的硬件**选一条**：

```bash
# NVIDIA GPU（CUDA 12.1）
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Apple Silicon（macOS，官方 wheel 自带 MPS 支持）
pip install torch

# 纯 CPU
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

> ⚠️ **必须先单独装 torch**，再装 requirements。否则 pip 可能把 GPU 版 torch
> 替换成 CPU 版，导致显卡加速失效。

### 3. 安装其余依赖

```bash
pip install --no-cache-dir -r requirements.txt
```

`--no-cache-dir` 可规避部分 Windows 机器上 pip 缓存目录的 `WinError 5 拒绝访问`。
`requirements.txt` 含：PySide6、numpy、sounddevice、soundcard、funasr、modelscope、
kaldi-native-fbank、soundfile。其中 `kaldi-native-fbank` 是轻量特征提取后端，
**无需安装体积庞大的 torchaudio 或 ffmpeg**。

### 4. 系统依赖（仅影响"系统音"采集）

- **Windows**：WASAPI 回环通常开箱即用，无需额外驱动
- **macOS**：需安装 [BlackHole](https://existential.audio/blackhole/) 虚拟声卡，
  并把会议软件/系统输出设为该设备
- **Linux**：需 PulseAudio（使用其 monitor source）
- 麦克风本身无需额外驱动（PortAudio 已随 sounddevice wheel 提供）

### 5. 运行

```bash
python main.py
```

启动时程序会校验模型；**首次运行**会弹出下载窗口，下载 4 个模型（约 2.1 GB）
后即可使用。**下载只做一次**，之后运行零联网、零检查、零更新，点击「开始会议」
约 8 秒即可转写（主要是加载权重的时间）。

### 打包成独立程序（不含模型，安装包小）

```bash
pip install -r requirements-build.txt
pyinstaller shengchan.spec
```

产物在 `dist/shengchan/`，**不含模型**（安装包小）。首次运行会提示下载模型到
exe 同目录的 `models/`，之后整个目录可离线运行。

---

## 系统设计

### 数据流

```
```
麦克风 ─┐
        ├─ AudioCapture ── PCM(16k/mono/f32) ──> Session 滚动缓冲(每轨)
系统音 ─┘                                            │
                                                     │ 每 6 秒取一个窗口
                                                     │ (保留 1 秒重叠)
                                                     ▼
                                          ASREngine.generate()
                                     ┌───────────────┴───────────────┐
                                   VAD+ASR+标点                  逐句时间戳
                                   sentence_info                (start/end)
                                     └───────────────┬───────────────┘
                                                     ▼
                                   按时间戳切片 → ERes2NetV2 提每句声纹
                                                     ▼
                                    SpeakerTracker：
                                    ├ 优先匹配声纹库 → 真实姓名
                                    └ 新人自动入库 → 占位名（可改名）
                                                     ▼
                                     [本地·张三] 我们开始开会吧。
```

### 为什么不用 FunASR 自带的说话人聚类？

FunASR 的 CAM++ 聚类后端有一行硬编码（`cluster_backend.py`）：
`if X.shape[0] < 20: return zeros(...)` —— 片段数少于 20 时直接把所有人标成
说话人 0。我们每个识别窗口只有几句话，永远触发它，结果就是"所有人都被当成
同一个人"。因此本项目自己实现逐句声纹 + 跨窗口追踪（`src/speaker_tracker.py`）：
对每句话按时间戳切片、提 192 维声纹，与已见过的说话人质心做余弦匹配，命中就
复用标签并累积质心，未命中才新建说话人。实测已能正确区分不同人，并让同一人
跨窗口保持同一个标签。短句（如"嗯"，<1.5 秒）声纹不稳，只做弱匹配、不用于
新建或更新质心。

### 线程模型

所有耗时操作都放在后台线程，避免 UI 卡顿：

- **采集线程**（`AudioCapture`）：麦克风用 PortAudio 回调线程；系统音用独立守护线程。
- **推理线程**（`Session._loop`）：每秒检查缓冲，够一个窗口就调 ASR。
- **Qt 工作线程**（`_SessionWorker` / `_RegisterWorker`）：承载整个会话 / 声纹注册，
  通过信号（Signal）把文本结果送回 GUI 线程更新控件。

线程间对音频缓冲的访问由 `threading.Lock` 保护；跨线程只传递字符串 / numpy 数组。

### 配置流转

启动时 `MainWindow` 调用 `load_config()` 读取 `config.yaml`，之后：
- `voiceprint` 节点 → 构造 `VoiceprintStore`（库路径 + 阈值）
- `speaker` 节点 → 构造 `SpeakerTracker`（跨窗口说话人匹配阈值）
- `session` 节点 → 构造 `SessionOptions`（窗口/重叠/录音目录）
- `asr` / `audio` 节点 → 传给 `ASREngine` 与 `AudioCapture`
- 界面上的设备/音源选择在运行时覆盖配置中的对应值，保证各模块读到同一份设置

### 关键设计取舍

- **离线识别而非逐字流式**：每 6 秒做一次离线识别，相邻窗口保留 1 秒重叠。
  这比手写 FunASR 流式状态更稳定，说话人分离也更准；代价是约数秒延迟。
- **双轨独立**：本地与远端各自缓冲、识别、录音，避免串音。
- **声纹库为唯一事实来源**：新说话人自动入库（占位名），之后一律优先匹配库中
  声纹；用户改名后跨会话稳定显示为真实姓名。

---

## 目录结构

```
shengchan/
├── main.py                  # 程序入口（薄封装，实际逻辑在 src.ui.main）
├── config.yaml              # 配置文件（启动时由 src/config.py 读取，单一事实来源）
├── requirements.txt         # Python 依赖清单
├── .gitignore               # 忽略 venv、模型、录音、声纹库等
├── .venv/                   # 虚拟环境（隔离的 Python + 依赖）
├── models/                  # 本地模型（首次运行下载；打包时不收录）
├── recordings/              # 双轨录音 WAV（运行时生成，已忽略）
├── voiceprints.json         # 声纹库（运行时生成，含生物特征，已忽略）
└── src/                     # 源代码包
    ├── __init__.py
    ├── config.py            # 配置层：读取 config.yaml、与默认值合并、路径解析
    ├── device.py            # 设备层：CUDA/MPS/CPU 探测、选择、回退
    ├── audio.py             # 采集层：麦克风 + 系统回环
    ├── asr_engine.py        # 推理层：FunASR 装配、转写、声纹提取、结果解析
    ├── voiceprint.py        # 声纹库：注册/自动入库/匹配/改名/JSON 持久化
    ├── speaker_tracker.py   # 说话人追踪：优先匹配声纹库，新人自动入库
    ├── session.py           # 编排层：缓冲 + 定时推理 + 录音落盘
    └── ui.py                # 界面层：主窗口、声纹库对话框、后台工作线程
```

---

## 使用指南

### 开始一场会议

1. 顶栏「设备」选 `auto`（自动优先 GPU），或手动指定 `cuda` / `cpu` / `mps`
2. 勾选音源：`麦克风（本地）`、`系统音（远端会议）`
3. 点「开始会议」。会从本地加载模型（约 8 秒，日志面板显示进度），随后开始转写
4. 转写结果实时显示，格式如 `[本地·张三] 我们开始开会吧。`
5. 点「停止」结束；录音保存在 `recordings/`，转写同时写入 `meeting_*.log`

> 远程会议（腾讯会议/飞书/Zoom）请让对方声音**从本机扬声器播放**，回环才能抓到；
> 戴耳机时系统音仍可被回环采集，不受影响。

### 说话人命名（让转写显示真实姓名）

系统采用「**识别即入库 + 库优先匹配**」的工作流：

1. **开会时自动入库**：识别到新说话人，自动以占位名「说话人1/2…」存入声纹库
   （可在 `config.yaml` 把 `speaker.auto_register` 设为 `false` 关闭）。
2. **改名（两个入口，双向同步）**：
   - **库侧**：点顶栏「**声纹库 / 说话人管理**」，打开列表管理界面——每人一张卡片
     （头像 / 姓名 / 状态徽标 / 样本数 / 行内「改名」「删除」按钮），支持**搜索过滤**。
     带「待确认姓名」黄色徽标的是自动入库的占位名，点该行「改名」即可确认真实姓名
   - **转写侧**：实时转写区每一行，鼠标**移上去**会浮现「命名」「修正」两个按钮
     - 「命名」：给该说话人改名（全局改名，历史同步）
     - 「修正」：这句话其实不是此人 → 输入正确姓名，**把这句的声纹从当前人转移到正确的人**
       （正确的人不存在则新建），显示、声纹库、历史日志同步更新
   - 任一入口改名都会**同时更新**：声纹库 + 当前界面转写 + 所有 `meeting_*.log`
     历史文件，两处保持一致
3. **之后的会议**：优先按声纹库匹配，直接显示真实姓名，跨会话稳定。
4. 会话中每次命中都会把新样本并入库中质心，同一个人听得越多越准。

也可以**手动注册**：在声纹库管理窗口的「＋ 新增说话人」区输入姓名，选
「从 WAV 文件注册」或「用麦克风录制注册」（建议 3–10 秒清晰单人语音）。
列表支持行内改名、删除与搜索。

### 误识别纠正（A 的声音被认成 B 怎么办）

系统为每个说话人保存**每一条样本向量**，质心由这些样本算出，因此可以精确纠正：

- **转写里直接修正（最方便）**：实时转写每一行鼠标移上去会浮现「命名」「修正」按钮。
  某句被错认成 B 时，点该行「修正」输入正确姓名 A——这句的声纹会从 B 的库条目
  转移到 A（不存在则新建），B 的质心立即还原，该行显示和历史日志同步改成 A。
- **冻结**：声纹库列表卡片点「冻结」，该人不再并入新样本——发现某人常被误认时先冻结，
  防止错误声纹继续污染质心（再点「解冻」恢复学习）。
- **纠正**：声纹库卡片点「纠正」打开样本管理：
  - 选中误并入的样本 →「移除选中样本」，质心立即重算还原
  - 或填入正确姓名 →「转给上框姓名」，把该样本转移给真正的说话人
    （不存在则自动新建），双方质心都会重算
- 也可以直接调高 `speaker.threshold`（如 0.65）让匹配更严格，减少误认。

> 例：B 的库里混进了 A 的声音 → 冻结 B → 打开 B 的「纠正」→ 选中那条样本 →
> 填 "A" 转给它 → B 的质心恢复、A 新建完成，下次开会就能正确区分。

### 提升识别效果的技巧

- 注册样本尽量安静、单人、吐字清晰
- 同一人用不同时间段的多段样本注册（3 段以上效果明显提升）
- **同一个人被拆成多个"说话人N"** → 调低 `speaker.threshold`（如 0.45）
- **不同人被合并成一个** → 调高 `speaker.threshold`（如 0.65）
- **注册姓名认不出来** → 调低 `voiceprint.threshold`（如 0.45）；认错人则调高
- 调完重启程序生效。短促的语气词（"嗯""啊"）不会被当作独立说话人，
  这是由 `speaker.min_reliable_seconds` 控制的（默认 1.5 秒）

---

## 配置说明

`config.yaml` 是**单一事实来源**：程序启动时由 `src/config.py:load_config()` 读取一次，
合并内置默认值后分发给各模块。文件缺失、YAML 语法错误或字段写错时会用默认值兜底，
不会导致启动失败（日志里会打印警告）。相对路径按项目根目录解释。

各节点含义：

| 节点 | 字段 | 默认值 | 说明 |
|------|------|--------|------|
| `asr` | `model` | `auto` | ASR 模型 id；`auto` = paraformer-large |
| | `vad_model` / `punctuation_model` | `auto` | 用内置 VAD / 标点模型 |
| | `spk_model` | `auto` | `auto` = ERes2NetV2；`none` 关闭说话人分离 |
| | `device` | `auto` | 初始值；**会被界面顶栏下拉框覆盖** |
| | `hub` / `disable_update` | `ms` / `true` | 离线发布版中这两项被忽略：引擎强制本地加载 + 禁用更新 |
| `audio` | `sample_rate` / `channels` | `16000` / `1` | 需与模型匹配（16k 单声道） |
| | `chunk_ms` | `200` | 每次从设备读取的块大小 |
| | `separate_tracks` | `true` | 分轨（当前实现始终分轨） |
| `voiceprint` | `path` | `voiceprints.json` | 声纹库文件（相对项目根目录） |
| | `threshold` | `0.5` | 匹配**注册姓名**的余弦阈值 |
| `speaker` | `threshold` | `0.55` | 跨窗口判断两句是否同一人的阈值（谁是谁的核心旋钮）|
| | `min_reliable_seconds` | `1.5` | 短于此的片段声纹不可靠，不用于新建/更新说话人 |
| | `auto_register` | `true` | 识别到的新说话人是否自动入库（占位名，可改名） |
| `session` | `chunk_seconds` / `overlap_seconds` | `6.0` / `1.0` | 识别窗口长度与重叠 |
| | `output_dir` | `recordings` | 录音输出目录 |

**覆盖优先级**：`config.yaml` < 界面选择。即设备、音源开关等界面上能改的项，
以界面为准；其余项改配置文件后重启程序即可生效。

> 例：想让同一人更容易被匹配 → 把 `voiceprint.threshold` 调低到 `0.45`；
> 想减少延迟 → 把 `session.chunk_seconds` 调到 `4.0`（可能牺牲说话人分离效果）。
> 模型相关项恒为本地加载，改 `hub` 不生效。

---

## 模型说明

模型**首次运行时下载一次**（总计约 2.1 GB），下载到 `models/` 后由
`src/local_models.py` 把模型 id 解析为本地快照路径，直接传给 FunASR：

- 启动校验：缺模型则弹下载窗口；下载完成后设置 `HF_HUB_OFFLINE` /
  `TRANSFORMERS_OFFLINE` 等环境变量，**之后运行零联网、零检查**
- `AutoModel` 传本地路径 + `hub='ms'`：FunASR 检测到路径存在就跳过下载，
  直接读本地 `configuration.json`（实测加载从 12.7 秒降到 ~8 秒）
- 下载用 ModelScope 的 `snapshot_download`，结果落在 `models/`，与查找路径一致

| 用途 | 模型 id | 大小 |
|------|---------|------|
| ASR | `iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch` | ~881 MB |
| VAD | `iic/speech_fsmn_vad_zh-cn-16k-common-pytorch` | ~2 MB |
| 标点 | `iic/punc_ct-transformer_cn-en-common-vocab471067-large` | ~1.13 GB |
| 声纹 | `iic/speech_eres2netv2_sv_zh-cn_16k-common` | ~72 MB |

> 声纹模型从 CAM++ 升级到 ERes2NetV2（同为 192 维但向量空间不同）。首次升级时，
> 旧的 `voiceprints.json` 会自动备份为 `voiceprints_campp_backup.json`，并新建空库；
> 旧注册人需要在会议中重新自动入库或手动注册。新库记录 `model_id`，换模型时
> 会检测并提示，避免跨模型误匹配。

FunASR 调用要点（与 1.4.x 对齐）：

- `generate(..., sentence_timestamp=True)` 输出 `sentence_info`（逐句文本 + 毫秒时间戳）
- 说话人分离不用 FunASR 自带聚类（有 <20 片段全标同一人的硬编码），而是自己
  逐句提声纹 + `SpeakerTracker` 跨窗口匹配
- 注册时直接调 `spk_model.inference(pcm)` 取单条 192 维向量

> 默认阈值 0.5（在 `config.yaml:voiceprint.threshold` 调整）的依据：实测 ERes2NetV2
> 中文模型同一人余弦相似度约 0.69–0.98，不同人约 0.0，0.5 可清晰区分。

---

## 数据与安全

- `voiceprints.json` 保存声纹向量（**生物特征数据**），已加入 `.gitignore`，
  请勿随项目外传或上传公开仓库。
- 录音 `recordings/*.wav` 与转写日志 `meeting_*.log` 均保存在本地。
- 下载模型时会访问 ModelScope；下载完成后全程零联网，不再访问任何服务。

---

## 故障排查

| 现象 | 原因 / 处理 |
|------|-------------|
| 启动时报 `No module named funasr` | 虚拟环境未装依赖；激活 venv 后 `pip install --no-cache-dir -r requirements.txt` |
| 推理报缺少 fbank 后端 | 安装 `kaldi-native-fbank`（已在 requirements 中） |
| 启动弹出下载窗口 | 正常：首次运行需下载 4 个模型（约 2.1GB），下载一次后不再出现 |
| 下载失败 | 检查网络；可重试。部分模型较大需耐心等待 |
| `WinError 5 拒绝访问`（pip 安装时） | pip 用 `--no-cache-dir`；运行时已不写用户缓存目录 |
| 设备下拉选了 cuda 却仍在 CPU | 本机无可用 NVIDIA 驱动时会自动回退 CPU，看日志提示 |
| "系统音"探测失败 | Windows 正常应可用；macOS 装 BlackHole；Linux 配 PulseAudio monitor |
| 转写为空 | 确认音源有声音；回环在无任何音频播放时可能读不到数据 |
| 所有人都被标成同一个人 | 已修复：改用逐句声纹+跨窗口追踪；若仍出现，调低 `speaker.threshold` |
| 同一人被拆成多个说话人 | 调低 `speaker.threshold`（如 0.45） |
| 注册姓名认不出来 | 调低 `voiceprint.threshold`（如 0.45），或补注册几段样本 |
| 改了 `config.yaml` 没生效 | 需重启程序；界面选择的设备/音源优先级高于配置文件 |
| 日志出现 `[config] ... 使用默认值` | 配置文件路径不对或 YAML 写错；检查缩进与冒号后空格 |
| 启动慢（约 8 秒） | 主要是加载 880MB 模型权重，离线版已省去网络检查；属正常 |

控制台出现 `ffmpeg is not installed` / `torchaudio` 提示可忽略：本项目用
`kaldi-native-fbank` 做特征提取，无需 ffmpeg/torchaudio。

---

## 已知限制（MVP）

- 采用"缓冲 6 秒 + 离线识别"而非逐字流式，延迟约数秒；换来更稳的识别与更准的说话人分离。
- 说话人分离依赖逐句声纹质量：音量过低、强背景噪声、严重混响会拉低准确率；
  嘈杂环境建议注册声纹并适当调整 `speaker.threshold`。
- 短于 1.5 秒的语气词不参与新建说话人，个别情况下可能被并入相邻说话人。
- 系统音回环在"没有任何音频播放"时可能读不到数据，属正常现象。
- 流式识别、UI 主题切换、会议纪要等尚未实现（配置文件中已标注为规划项）。
- 说话人标签在单次会话内稳定；声纹库让注册用户跨会话也显示相同姓名。

---

## 后续扩展

- 会议纪要 / 摘要（接本地或云端 LLM）
- 导出 SRT / Word / PDF
- 实时流式识别（FunASR 2pass streaming，降低延迟）
- 启动时后台预加载模型（把 8 秒等待藏到启动过程中）
- 配置热加载（改配置无需重启）
