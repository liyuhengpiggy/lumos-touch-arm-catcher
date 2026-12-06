# Lumos Touch 投球仿真交接

这套代码在 MuJoCo 中模拟 Lumos Touch 从六轴零位出发，把直径 83 mm 的软球投过空中的竖直圆环。仓库带有已训练的 30 cm 圆环策略，拿到同一份机械臂 URDF 压缩包后即可试投。

## 1. 准备环境

需要 Python 3.12，以及队内共享的 `URDF(1).zip`。压缩包应包含 `LumosTouch/urdf/FastTouchV3.SLDASM.urdf` 和配套的 `LumosTouch/meshes/`。该压缩包随设备资料另行共享。训练时使用的 ZIP 的 SHA-256 为 `205abc46ddd281f86d36eadbad60fc9efd462f1338ad54aaf62485f0ce9dd8b2`。

在仓库根目录打开 PowerShell。把示例中的 ZIP 路径改成你本机的路径。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install mujoco==3.17.0 numpy==2.5.5
.\.venv\Scripts\python.exe arm_throw.py prepare --urdf-zip 'C:\path\to\URDF(1).zip'
```

如果使用 Linux，将 Python 命令换成 `python3.12 -m venv .venv` 和 `./.venv/bin/python`。生成 MP4 时还需要让 `ffmpeg` 可在终端中调用。

## 2. 给一个环位试投

```powershell
.\.venv\Scripts\python.exe arm_hoops.py --eval-only --resume models/lumos-throw/air_hoop_policy.npz --results runs/teammate-demo --ring-diameter-cm 30 --target 1.50 0.20 0.80 --video
```

- `--target X Y Z` 是圆心相对机械臂底座原点的坐标，单位是米，`+Z` 向上。模型地面与底座原点等高。预计投掷区域位于 `+X` 一侧。
- 圆环平面垂直地面，法向沿圆心与底座之间的水平方向。示例圆环的 **净内径是 30 cm**。策略根据圆心选择已有动作，并在仿真里检查候选轨迹能否完整穿环且不擦边。
- 成功时输出 `runs/teammate-demo/target_throw.json` 和录像 `target_throw.mp4`。JSON 里的 `release.time_s` 从摆臂开始计时，`release_from_zero_s` 从零位准备动作开始计时。没有通过检查的候选时，命令会返回错误。省略 `--video` 可仅运行仿真检查。

## 3. 跑评估或继续训练

重新评估 30 cm 圆环的 120 个环位。使用已公布结果对应的随机种子 `2531`。

```powershell
.\.venv\Scripts\python.exe arm_hoops.py --eval-only --resume models/lumos-throw/air_hoop_policy.npz --results runs/team-eval --ring-diameter-cm 30 --eval-seed 2531 --eval-episodes 120 --video
```

继续训练前，复制随仓库提供的最远投掷参数作为初始化参考。

```powershell
Copy-Item models/lumos-throw/best.json runs/lumos-throw/best.json
.\.venv\Scripts\python.exe arm_hoops.py --resume models/lumos-throw/air_hoop_policy.npz --results runs/team-train --ring-diameter-cm 30 --seed 190 --episodes 400 --eval-seed 2532 --eval-episodes 120 --compare --video
```

`air_hoop_policy.npz` 保存了轨迹库。续训会把新策略写到 `--results` 指定的目录。评估汇总和逐次记录分别保存在 `air_hoop_evaluation.json` 和 `air_hoop_evaluation.csv`，开启 `--compare` 时续训前的成绩保存在 `baseline/`。

## 4. 仿真成绩与实机衔接

30 cm 圆环在 120 个留出环位上通过了 **109 次**。测试覆盖水平距离 **0.85–3.10 m**、圆心高度 **0.50–1.15 m**、相对前方方位 **±75°**。11 次未命中都发生在距底座至少 2.5 m 的位置。测试时球质量设为 50 g，释放由解除虚拟持球约束实现。

当前命令只生成并验证仿真轨迹。实机接入需要测得圆环位姿、对齐机械臂零位和坐标系，并标定动态跟踪与开爪到软球实际脱手的延迟。先在近距离固定环位验证这些量，再考虑自动识别和变换环位。
