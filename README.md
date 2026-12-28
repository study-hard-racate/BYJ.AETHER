# AETHER Windows 实时手势粒子场

本工程使用 **MSVC 2022 + Qt 6.8.3 + OpenCV 4.10.0 + Windows D3D11**，把摄像头、双手 21 点识别、个人手势校准与前后景粒子场连成一套可实时体验的 Windows 应用：

- 本地 ONNX 自拍分割生成软人体遮罩，新的边缘引导细化器让遮罩贴合人物颜色边缘；粒子按三维深度进入前景/后景发射层，后景粒子与其光晕会被身体挡住。
- 默认“自动”渲染后端优先使用 D3D11 GPU：实例化粒子、连续弯曲 Ribbon、多尺度软 Bloom、视频曝光/肤色保护/景深和最终合成都可在 GPU 完成；CPU 软件后端完整保留并可手动选择或自动回退。
- 墨烟、冷色烟壳、暖色能量核心、方向性墨羽和连续拖尾取代单一白点；局部抓取改为具有核心/光雾分层、弹性滞后、拉伸和卷曲的星云团，松手停在当前位置。
- 星云纵深：环境粒子拆成远景尘埃、中层雾气与近景大光斑三层；聚集时中心有独立亮核、冷色壳与外层光晕，拖尾带涡流弯曲；爆炸加入柔和双层冲击波、中心闪光和短暂 Bloom/曝光脉冲。
- 两个后端共用 `src/particles/NebulaLook.h` 的角色配色/能量/尺寸表，同一参数在 CPU 与 D3D11 上得到同色同尺寸同能量；`coreGlow`、`impactStrength`、近景光斑上限 `nearBokehRadiusPx` 与既有 Bloom/拖尾参数一起写入本机配置。
- 默认 `Ink Cinema + Clean` 沉浸画面：无边框全屏，隐藏骨架、跟踪框和常驻状态条；按 `H` 呼出调校，按 `D` 查看诊断层。
- “体验调校”可实时调整粒子密度、球体大小、粒子大小、甩出灵敏度、Bloom、拖尾、墨影景深、视频校正和 GPU/CPU 后端，并自动保存；默认收起的“高级参数”区提供亮核能量、冲击波强度、近景光斑上限滑杆及“恢复画面默认”。
- “个人手势校准”分别采集握拳、张掌、捏合样本，保守微调特征阈值并持久化到本机。

工程不依赖 ONNX Runtime 和 OpenGL；D3D11、DXGI 与 d3dcompiler 来自 Windows。构建依赖已放在 `third_party/`，模型已放在 `assets/models/`。

## 目录

```text
src/vision/   摄像头回退、手部估计、人物分割、MaskRefiner 与 VideoEnhancer
src/gesture/  状态机、姿态特征、三段式采集与个人阈值校准
src/interaction/ 冻结时的局部抓取、抛动、相机环绕
src/particles/ 三维粒子世界、局部弹性场、D3D11/CPU 前后景渲染、Bloom/拖尾与手感参数
src/probe/    无界面摄像头与模型探针，输出 JSON 报告和标注图
src/app/      Qt 6 Widgets 全屏/沉浸舞台、调校侧栏、GPU 回退与校准档案读写
tests/        模型、手势、局部场、视频、GPU、遮挡/光晕/拖尾与交互测试
scripts/      构建脚本、分割模型兼容性补丁与 Windows 便携发布脚本
```

Git 仓库保留源码、测试、脚本、模型/测试素材和优化记录。`third_party/`、`build/`、`work/`、个人运行日志及实验截图因体积或隐私原因不进入版本库；克隆后需按本机位置准备 Qt 6.8.3 与 OpenCV 4.10.0，或把现有依赖目录放回相同位置。三个 ONNX 模型与素材许可说明已随 `assets/` 提交，不需要从网络重新下载。

## 构建

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build.ps1
```

需要运行摄像头探针时：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build.ps1 -RunProbe
```

## 在 Qt Creator 中打开

新版 **Qt Creator 21.0.1** 已安装在 `third_party\QtCreator`。可用 Kit 和 CMake 配置已写入当前用户的 Qt Creator 默认设置，并创建了桌面与开始菜单快捷方式 `Qt Creator 21.0.1`。以后直接打开快捷方式或 `third_party\QtCreator\bin\qtcreator.exe` 即可，不再需要 `Launch-QtCreator.cmd`。

`third_party\QtCreator\bin` 中已补充 `jom.exe`，启动脚本也会把该目录加入 `PATH`，供 Qt Creator 的默认 `NMake Makefiles JOM` 生成器使用。若之前已经打开 Qt Creator，请先完全关闭旧窗口，再重新双击启动脚本。

1. 等待 CMake 首次配置完成。
2. 选择 64 位 MSVC 2022 Kit：`Desktop Qt 6.8.3 MSVC2022 64bit`，或只带 MSVC 2022 编译器的 Desktop Kit。
3. 构建配置选择 `Release`，构建目标选择 `aether_app`，然后运行。
4. CMake 会自动定位 `third_party` 中的 Qt 6 与 OpenCV，并在构建后自动部署 Qt DLL，因此不需要手工填写 `CMAKE_PREFIX_PATH` 或复制 DLL。

旧版 Qt Creator 4.11.1 仍保留在原 Qt 5 安装目录中，但本工程应使用新安装的 Qt Creator 21.0.1。

如果新窗口中仍看不到可用 Kit，可在“首选项 > Kits”中确认 Desktop Kit 使用 MSVC 2022 x64 的 C/C++ 编译器；Qt 版本可手工添加 `third_party\Qt\6.8.3\msvc2022_64\bin\qmake.exe`。即使不添加 Qt 版本，工程的 CMake 也会自动定位同一目录下的 Qt 6。

构建产物位于 `build\Release`：

- `aether_app.exe`：Qt 实时预览窗口。
- `aether_probe.exe`：命令行验证工具。
- `aether_model_tests.exe`：模型加载与形状冒烟测试。

生成只包含运行时的 Windows 便携目录（先运行全部 CTest，且不会携带个人设置、日志或截图）：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\package_windows.ps1 -NoZip
# 去掉 -NoZip 同时生成 dist\AETHER-0.3.1-win64.zip
```

## 验证摄像头和模型

直接运行完整探针：

```powershell
.\build\Release\aether_probe.exe --camera 0 --width 1280 --height 720 --fps 30 --capture-seconds 3 --inference-seconds 6
```

探针先只测 3 秒摄像头采集，再运行 6 秒“采集 + 双手模型”管线，并把结果写到：

- `outputs\probe\probe_report.json`
- `outputs\probe\latest_annotated.jpg`

`latest_annotated.jpg` 保存本次运行中检出最多手部的一帧，避免最后一帧恰好放下手而看不到骨架。

### 已实测结果

当前笔记本的内置摄像头在 `DirectShow 1280×720 MJPG 30fps` 下已经验证：

- 仅摄像头采集：约 29.0 fps。
- 采集与模型完整管线：约 29.8 fps。
- 推理期间持续取流：约 30.2 fps。
- 手掌模型均值约 9.8 ms，手部模型均值约 4.8 ms。
- 6 秒内 44 帧检出手部，共 70 个有效 21 点结果。

因此默认配置固定为 `1280×720 MJPG`，完整数据见 `outputs/week1_verified_report.md`。

如果不打开摄像头，也可以单独验证模型正向链路：

```powershell
.\build\Release\aether_probe.exe --image .\assets\testdata\two_open_hands_pexels_2281768.jpg --no-mirror
```

正常应输出 `palms=2 hands=2`。自动测试 `aether_model_shapes` 也包含该双手图片与镜像左右手标签校验。

可用参数：

```text
--backend auto|msmf|dshow|any
--models DIR
--palm-threshold 0.5
--hand-threshold 0.8
--no-inference
--no-mirror
--image path-to-hand-image.jpg
```

## 运行 Qt 预览窗口

最省事的方式是双击根目录的 `Launch-AETHER-Release.cmd`，它只启动已构建的 Release 程序；找不到时才会自动调用构建脚本。

```powershell
.\build\Release\aether_app.exe
```

自动运行 5 秒并退出（适合冒烟测试）：

```powershell
.\build\Release\aether_app.exe --duration 5
```

运行时操作者面向屏幕，双手放在画面中下部。交互模式默认进入无边框全屏的 Clean 画面，不常驻骨架、跟踪框和状态条；按 `H` 显示实时调校与个人校准，按 `D` 显示 21 点骨架、确认环和性能诊断。自动渲染后端优先 D3D11，失败时回退 CPU。

实时体验应使用 **Release** 构建。工程内的 Qt Creator 项目配置已把活动构建切到 Release；如果 Qt Creator 之前一直开着，请关闭并重新打开一次。Debug 使用未优化的 Qt/OpenCV 调试库，模型推理会慢很多，仅用于断点调试；v0.2.1 起 Debug 窗口标题、侧栏和状态栏都会明确显示调试构建标记。v0.2.1 还修复了 Debug 下追踪手掌轨迹反复进出画面时，`cv::polylines(std::vector<cv::Point>)` 偶发抛出 `vector too long` / `bad allocation` 并只在状态栏留下“异常结束”的问题：轨迹叠加改为固定 10 点栈数组与指针重载，工作线程异常日志会记录具体阶段、类型和原始原因，错误文本也不再被结束摘要覆盖。

### 0.3.0：水墨层次、弹性局部抓取与 D3D11 快路径

- **局部抓取**：`LocalGrabField` 保留核心/光雾两类句柄，分别用锚点滞后、临界阻尼弹簧、受限拉伸和卷曲力跟随；松手只继承受限速度，不回原点、不瞬移。Particle 槽加入代次，组爆炸、密度缩减和迟到的旧句柄不会写入新粒子。
- **视觉分层**：环境由低亮墨烟、冷星尘和小面积暖尘构成；能量球分成暖核、冷烟壳、倾斜 Ribbon 带和游离光雾；慢张掌会生成主方向墨羽、低速烟团和少量快速余烬。CPU 与 GPU 都使用连续 Bezier Ribbon，而不是等间距圆点尾迹。
- **视频底图**：`MaskRefiner` 在低分辨率用当前摄像头亮度引导自回归遮罩，再做运动自适应时序融合；`VideoEnhancer` 提供闭式软肩曝光、肤色/高光保护、轻度白平衡、清晰度、背景景深与暗角。零强度保持输入像素不变，显示处理不反写手势识别使用的原始帧。
- **GPU 优先、CPU 完整保留**：`D3D11Renderer` 实例化粒子与 Ring，一次上传当前帧快照后在 GPU 上完成前景/后景 HDR、只读发光源的软 Bloom、视频曝光和最终色调映射；回读仍走既有 `QImage`/Qt 边界。`自动` 初始化失败或运行中失败时只回退一次到 CPU；选择 `CPU · 软件参考` 不创建 GPU 设备。
- **沉浸呈现**：首次交互默认无边框全屏并收起侧栏；`H` 召回调校，`D` 开关诊断，`F11` 独立控制全屏。校准进行时仍自动显示必要叠加，不会因为 Clean 默认看不到反馈。
- **可复现调校**：新增视频校正、墨影景深、后端选择和沉浸界面均写入 `QSettings`；音频/画面处理仍只在本机。新增 `aether_local_grab_field`、`aether_video_enhancement`、`aether_d3d11_backend` 自动测试，当前 CTest 为 **18／18 通过**。

### 0.3.1：双后端一致性与软件路径性能

- **半径语义统一**：`radiusPx` 在 CPU 与 D3D11 上都表示精灵核的外支持半径；CPU 查表直径改为 `2r+1`，GPU 方片直接使用同一半径，最小半径、Ribbon 宽度与 14 px 近景光斑上限同步对齐，消除了 CPU 约 4 倍的无谓填充。
- **暖核不再漂白**：冷色壳改为共享 `innerRatio` 的中空环壳，最终合成统一用最大通道 tone map 等比缩放 RGB。聚集中心 20 px 内白像素由 CPU 83.4%／GPU 65.3% 降到双端 0%，暖像素恢复到 38.8%／36.8%。
- **软件路径加速**：清屏与合成改为行带并行，冲击波掩码只处理环带 ROI 并复用像素列表，`bloomStrength ≤ 0.002` 时完全跳过 Bloom 写入与清屏。gather 从 18.2 ms 降到 9.8 ms，环境从 1.35 ms 降到 1.1 ms，explode/launch 也从 15.6/17.5 ms 降到 8.1/8.3 ms。
- **爆炸中心双端收敛**：宽幅闪光半径统一夹到 128 px，爆炸中心白像素差从 10 个百分点收到 0.9 个百分点，同帧模糊平均绝对差从 2.58 降到 1.99。
- **健壮性**：`VisualTuning` 增加有限性与范围检查（面板、配置、IPC 都经过同一入口），GPU 实例 `push_back` 全部加上容量上界，删除未使用的 `buildBloom` 与相关离屏目标。
- **测试**：新增同帧 CPU/GPU 一致性、中心暖色/白像素、双带冲击波、`impactPulse` 衰减与 `QSettings` 重载用例，CTest 为 **19／19 通过**。

本机（i7-13700H、RTX 4060 Laptop、1280×720）基准结果：

- 默认 4100 粒的 CPU 软件渲染：gather、explode、launch 平均约 12.7～13.8 ms，P95 约 13.9～18.7 ms；D3D11 约 4000 粒并含 1100 余条弯曲 Ribbon 的对应场景 P95 约 2.7～2.8 ms（包含提交与回读）。
- 实机 8 秒持续摄像头冒烟（双手跟踪、未触发确认手势）：D3D11 路径绘制约 30 FPS，捕获到绘制 P95 约 57 ms、单帧工作 P95 约 38 ms；这是冒烟结果，不替代正式 5 人／30 分钟验收。
- CPU 回退的视频校正参考实现单独测量约 7 ms／720p；GPU 路径只做小尺寸曝光统计，整幅曝光、锐化、背景柔化与暗角由最终合成着色器完成。

### 低延迟优化（v0.2.2）

- 相机帧复制移出取流锁，并复用工作线程的 `cv::Mat/rgb` 缓冲，减少每帧临时分配。
- `latest_ui.jpg` 仍由后台单线程落盘，但主程序默认不启用；只有用户勾选“本次运行保存截图”时才克隆并提交图像。
- Qt 显示增加单帧背压：界面尚未消费上一帧时，工作线程跳过该次 RGB 转换和信号排队，只继续处理最新相机帧，因此迟滞不会越积越多。
- 人体遮罩改为隔两帧推理并复用缓存，新推理权重提高到 0.62，平均分割开销从约 5–6 ms 降到约 2.5 ms。
- Palm 全图检测不再每帧执行：根据摄像头实测帧率把刷新频率稳定在约 8～12 Hz（30 FPS 时每 3 帧一次），中间帧用 Hand 输出的 7 个掌部点更新跟踪框并继续运行 Hand 模型；跟踪手估计失败时同帧回退全图 Palm 重检。稳定双手基准中视觉平均耗时从 33.26 ms 降到 27.19 ms，Palm 开销从 9.14 ms 降到 3.21 ms，360/360 个结果仍保持张掌分类。`perf` 同时记录 `palm_runs`、`palm_reuse_frames` 与 `track_fallbacks`。
- 相机开启后先预热，只在取流稳定达到 24 fps 以上（最长等待 6.5 秒）后把画面交给实时管线和自动退出计时；本机约 3 秒完成预热，避免开头几秒以 15 fps 明显卡顿。
- 掌心/捏合点平滑从 0.25 起步提高到 0.42，动态加速上限 0.92；甩动判定窗口缩短到 0.12 秒，净位移门槛从 0.50 调到 0.30 个掌宽，甩出更跟手。
- 滑块拖动时粒子仍即时更新，但设置文件写入合并为停止操作 280 ms 后的一次落盘，避免拖动时 UI 线程抖动。
- `ui_run.log` 每秒写入一条 `perf` 记录，包含平均耗时以及 `work/vision/render/seg`、仅在实际执行时采样的 Palm/Hand 模型、握拳确认、界面排队和首次绘制延迟的 P50/P95，同时按帧号去重统计实际绘制 FPS；退出时另有整轮 `perf_summary`。
- 高密度预设（超过 5000 粒）会按粒子压力把每条拖尾的采样上限最多收紧 28%，保持相同的持续时间和渐隐曲线；默认 4100 粒画质不变。7500 粒基准中 gather/explode/launch 的动态 P95 约下降 10%～12%。

### 现场可靠性、隐私与校准质量

- 右侧设备卡片提供“操作指南 · 查看全部功能”按钮，运行中可随时打开可滚动的非模态指南窗口；重复点击会复用同一窗口，正文按当前实现说明解锁、全部手势、调校、校准、截图隐私、摄像头异常与快捷键。
- 右侧“现场演示与设备”中的“本次运行保存截图”默认关闭，不写入 QSettings，所以每次启动都会恢复关闭。开启时持续显示保存目录；关闭时先取消待写截图，再等待已经开始的 JPEG 编码结束，界面显示“已停止 · 无待写任务”后才算完成。`aether_probe` 仍按探针用途保存标注图，不属于主程序隐私开关。
- 截图与最佳帧共用 `ScreenshotSession` 的开启时段和采集时间边界：开启前的帧、关闭后再开启的旧候选、被合并的快速关开周期都不会混入新会话；没有合格新帧时退出不会补写旧图。
- 启动解锁要求双手当帧 `observed`、连续采样间隔不超过 100 ms，并重新满足 250 ms；丢手后的 300 ms `active` 容错只用于已解锁手势，不能继续累计解锁进度。手势速度与甩动历史改用 `capturedAtSec` 的相对采集时间。
- `S` 现在只提交职责切换请求，由 `GestureEngine` 在物理手身份跟踪完成后映射控制手/聚集手；空闲或未解锁时成功并清空动作、要求重新解锁，正在聚集、冻结、捏合交互或校准时拒绝，避免标签翻转与位置抗抖互相冲突。
- 摄像头首次被占用时不会终止程序：设备卡片显示原因并启用“重试摄像头”，同时每 2 秒自动重试。运行中断流会暂停动作并自动重连；重连建立新的状态机、轨迹和交互对象，因此必须重新中性解锁，不会沿用旧抓取或自动发射。
- 关窗不再用 `wait(3000)` 后强行销毁线程。窗口先停止接帧并继续响应，显示当前阻塞阶段；只有工作线程真正返回后才接受关闭和释放对象，因此慢推理、慢写图或驱动阻塞不会被 `QThread` 析构强制终止。
- `GestureEngine` 现在直接输出解锁失败原因：缺哪一侧、哪只手未放松、双手距离、中性保持进度、握拳确认进度和冻结恢复提示。`OverlayRenderer` 根据同一只读状态画确认环和提示，Qt 层不重复判定手势。
- 个人校准先锁定采集手并排除身份不明、离框、关键点不可靠的帧；归一化特征连续稳定 3 帧后才收样，历史达到 5 帧后使用带最小容差的 3×MAD 离群门。界面分别显示有效/拒绝帧，失败只重采该姿势并保留此前有效样本；持久化校验失败也不会替换当前配置。

启动后先让双手放松并分开，等待画面左上状态从“等待中性解锁”变为“已解锁 · 空闲”。标准职责下：画面右侧手张合负责聚集/爆炸或甩出，画面左侧手张掌冻结、握拳恢复；冻结时左手捏合环绕，右手捏合抓取局部粒子。`S` 可交换左右职责。

### 画面与手感调校

右侧滑块即时生效，下一次启动会自动恢复：

| 控件 | 作用 | 默认 |
| --- | --- | --- |
| 粒子密度 | 活动粒子池大小（5000 粒为 100%） | 82%，4100 粒 |
| 球体大小 | 握拳聚集后的轨道半径、爆发与冲击波尺度 | 94% |
| 粒子大小 | 屏幕上的单颗精灵半径 | 82% |
| 甩出灵敏度 | 同时降低甩出判定门槛，并提高能量球/局部抛动初速度 | 100% |
| Bloom 光晕 | 聚集、飞行、爆发和冲击波的三级软件光晕 | 62% |
| 爆发拖尾 | 渐隐、渐细的速度拖尾强度 | 90% |

“人体遮挡”开关可即时比较开启/关闭效果。空闲画面走直接 8 位绘制快速路径（保留逐像素人体遮挡）；能量球、爆发和冲击波出现时才进入浮点 HDR 前后景与 Bloom 路径，保证日常预览帧率。

### 个人手势校准

在右侧“个人手势校准”中依次点击握拳、张掌、捏合的“采集”。每次只让一只手做出目标姿势并保持约 1.5 秒，界面会显示有效/拒绝帧数、进度和具体暂停原因。采集手一旦锁定，另一只手的干扰不会切换样本来源；三种姿势各至少 8 帧有效样本后“应用个人阈值”才会启用。

校准只微调分类器中的个人数值边界：握拳/张掌的指尖到掌心均值与拇指比例、捏合的进入/退出距离以及食指/拇指下限；手指数量、伸直度结构和 300 ms 丢手保持不被样本覆盖。结果相对默认值的移动被限制在安全范围内，并保留捏合回差。原始样本和阈值保存在 `%APPDATA%` 的本机 `gesture_calibration.json`，不会上传；可随时“恢复默认”。

快捷键：`S` 左右职责互换；`F11` 全屏/恢复；`H` 收起/展开调校侧栏；冻结时 `← → ↑ ↓` 微调观察角度。

### 自动测试

构建后可直接运行全部 18 组 CTest；`aether_fling_rate_replay` 覆盖 15/16/17/22/24/30 Hz 快甩、提前停手、静止、反向和断帧，新增局部场、视频增强与 D3D11 遮挡/光晕/曝光用例。也可单独运行无界面性能基准、视觉跟踪对照与合成手势确认实验：

```powershell
ctest --test-dir build -C Release --output-on-failure
.\build\Release\aether_particle_benchmark.exe outputs\experience_preview
.\build\Release\aether_gesture_timing_experiment.exe --output outputs\optimization\gesture_timing_experiment.csv
.\build\Release\aether_vision_tracking_benchmark.exe --frames 180 --output outputs\optimization\vision_tracking_benchmark.csv
```

本轮优化、隐私开关验收、实机延迟和合成实验数据见 `outputs/optimization/optimization_report.md`；早期功能实现见 `outputs/experience_improvement_report.md`。

## 当前实现说明

- 摄像头优先尝试 `DirectShow 1280×720 MJPG`，再回退到无压缩格式、`640×480` 和 `MSMF`。
- 采集由独立线程持续读取，只把最新帧交给推理，避免模型耗时降低摄像头取流频率。
- 手掌模型采用 192×192 NHWC 输入、2016 个 anchors、sigmoid 分数与 NMS。
- 手部模型采用 224×224 NHWC 输入，移植了 OpenCV Zoo 的裁剪、旋转、坐标反变换和四输出解码。
- 手掌、手部与自拍分割均使用本地 ONNX 模型和 OpenCV DNN CPU 后端，不依赖 ONNX Runtime、OpenGL 或网络。
- 已接入掌心轨迹平滑、掌宽中位数归一化、握拳/张掌/捏合分类、中性姿势解锁、300 ms 丢手保持和左右手身份保持。
- 实时窗口会显示解锁进度、左右手姿态、掌心平滑点和短轨迹；完整规则见 `outputs/gesture_state_machine_report.md`。
- 粒子世界最大容量 8000、默认激活 4100，60 Hz 固定步长；密度改变时动态增删活动池，正在聚集的能量球会安全移除被关闭的成员。
- 自拍分割输入 `256×144`，输出 `144×256` 概率图；AETHER 做概率区间平滑、时间混合、软边羽化并放大到摄像头分辨率。`selfie_segmentation_landscape.onnx` 仅修正了 OpenCV 4.10 不识别的旧式 `Upsample` 模式属性，权重未变，来源与哈希见 `assets/models/NOTICE.md`。
- CPU `SoftwareRenderer` 与 D3D11 `D3D11Renderer` 都把负相机深度粒子写入后景、正深度写入前景；后景基色与只读发光源产生的光晕统一乘以 `1 - personAlpha`，所以边缘是连续的软遮挡。`Auto` 优先 GPU，设备不可用或运行中断时回退 CPU。
- Bloom 使用 1/4、1/8、1/16 三个尺度的浮点 Gaussian 模糊后重建；拖尾对每颗粒子沿速度反向采样 3–14 个渐淡、渐细的软精灵，不再使用固定长度粗拖尾。
- 模型目录标注 Apache 2.0；手掌 anchors 与预处理/后处理逻辑改编自 OpenCV Zoo，自拍分割来自 Google MediaPipe Selfie Segmentation 的 Apache-2.0 ONNX 转换并做了 OpenCV 兼容补丁。
