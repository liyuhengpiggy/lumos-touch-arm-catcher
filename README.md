# Microban 的 MuJoCo 强化学习环境

Lumos Touch 投球仿真、30 cm 穿环策略和队友上手命令见 [投球仿真交接](README_THROW.md)。

## 在 Windows PowerShell 中运行

当前工作区已配置 Python 3.12 虚拟环境。以下命令在项目根目录执行。

```powershell
# 校验 URDF、MJCF、Gymnasium 接口和无窗口仿真
.\.venv\Scripts\python.exe run.py check

# 打开 MuJoCo 窗口查看零动作下的站立姿态
.\.venv\Scripts\python.exe run.py eval --render --episodes 1

# 从头训练 PPO，策略和 CSV 日志保存到 runs/ppo
.\.venv\Scripts\python.exe run.py train --steps 1000000 --output runs/ppo

# 加载策略并查看回放。去掉 --render 可无窗口评估
.\.venv\Scripts\python.exe run.py eval --policy runs/ppo/policy.zip --render
```

`runs/smoke/policy.zip` 是随本次验证保存的 32,768 步试跑策略，可用同一条回放命令加载。它主要维持站立，尚未形成持续前进的步态。

`run.py check --render` 还会检查 640×480 的 OpenGL 离屏渲染。训练使用 CPU，默认 4 个环境。PPO 每次收集 `512 × 环境数` 个时间步，实际训练步数向上取整到整批。训练和评估都可以用 `--target-speed` 指定目标速度，站立任务设为 `0`。

在另一台机器上重建环境时，用 Python 3.12 创建虚拟环境，再安装固定版本的依赖。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://pypi.org/simple -r requirements.txt
```

本机可用 `py -V:Astral/CPython3.12.16 -m venv .venv` 创建环境。

## 广播体操模仿训练

`MicrobanDance-v0` 取第九套广播体操的伸展运动和扩胸运动，各改编八拍。双脚留在地面，用浅屈膝代替迈步和弓步，保留前举、绕臂上举、扩胸和左右交替。每拍 0.64 秒，16 拍一轮。关节关键帧由动作说明手工映射到 Microban，再平滑插值。 [国家体育总局演示](https://www.sport.gov.cn/n322/n382/c918227/content.html) · [南京邮电大学动作说明](https://lxy.njupt.edu.cn/_s33/2014/1013/c2196a29917/page.psp)

参考轨迹驱动关节，PPO 学习叠加修正，奖励同时衡量手臂跟踪、躯干姿态和原地稳定性。训练回合加入短时水平扰动，便于练习修正失衡。

```powershell
# 预览参考动作
.\.venv\Scripts\python.exe run.py eval --task dance --render --episodes 1

# 重新训练时使用新的输出目录
.\.venv\Scripts\python.exe run.py train --task dance --steps 500000 --checkpoint-every 32768 --output runs/dance-new

# 本次后台训练结束后，回放训练策略
.\.venv\Scripts\python.exe run.py eval --task dance --policy runs/dance/policy.zip --render --episodes 1
```

本次后台训练目录为 `runs/dance`。`progress.csv` 记录 PPO 进度，`checkpoints/` 保存中途策略，`policy.zip` 为训练结束时保存的策略。

## ITZY《WANNABE》动作改编

`MicrobanKpop-v0` 参考《WANNABE》开头的交替甩肩，接上适合 Microban 的斜上出臂、左右重心切换和屈膝重拍。节奏为 125 BPM，16 拍一轮，每轮 7.68 秒。机器人以双脚支撑完成单人改编。 [ITZY 官方练习室](https://www.youtube.com/watch?v=G_Lhkhxl8BU) · [STEEZY 甩肩分解](https://www.steezy.co/fr/posts/how-to-do-the-dance-move-from-wannabe-by-itzy)

```powershell
# 预览参考动作
.\.venv\Scripts\python.exe run.py eval --task kpop --render --episodes 1

# 重新训练时使用新的输出目录
.\.venv\Scripts\python.exe run.py train --task kpop --seed 73 --steps 500000 --checkpoint-every 32768 --output runs/kpop-wannabe-new

# 后台训练完成后回放本次策略
.\.venv\Scripts\python.exe run.py eval --task kpop --policy runs/kpop-wannabe/policy.zip --render --episodes 1
```

本次训练日志和策略保存在 `runs/kpop-wannabe/`。

## ITZY《Motto》全身动作重定向

`MicrobanMotto-v0` 使用公开的 3D 骨架估计，来源是《Motto》现场直拍 1:52.750 至 1:56.083 的连续片段。采用 `02_reference` 的第 3 号轨迹，完整读取 80 帧，按原时间轴插值到 50 Hz。重定向保留手臂方向、双脚位移和离地、躯干转向以及重心移动。19 轴机构通过关节限位和足底几何约束跟踪参考动作。 [KBS 舞台直拍](https://www.youtube.com/watch?v=5jz_IvhyK94&t=113s) · [骨架数据及许可](https://huggingface.co/datasets/chien90190/worldhmr-fastcam#terms)

数据作者为 Hao-Jen Chien、Wei-Lun Chao 和 Yu-Lun Liu，骨架标注采用 CC BY-NC 4.0。此处从公开 3D 标注作重定向，未使用原视频或音乐文件。训练使用虚拟骨盆辅助，`--assist 0` 可以评估无辅助仿真。

```powershell
.\.venv\Scripts\python.exe run.py check --task motto --render
.\.venv\Scripts\python.exe run.py eval --task motto --assist 1 --policy runs/kpop-motto-mocap/policy.zip --render --episodes 1
```

`MicrobanMottoLong-v0` 将同一场演出的三个完整标注区间接成 14.30 秒的长版。区间为 0:15.583–0:21.000、1:52.750–1:56.083 和 2:10.667–2:14.333，各自保留原节拍，中间两处各加 1 秒脚步衔接。长版从短版 PPO 权重及优化器状态续训。 [KBS 舞台直拍](https://www.youtube.com/watch?v=5jz_IvhyK94) · [骨架数据](https://huggingface.co/datasets/chien90190/worldhmr-fastcam)

```powershell
.\.venv\Scripts\python.exe run.py eval --task motto-long --assist 1 --policy runs/kpop-motto-long/policy.zip --render --episodes 1
```

## 模型文件与训练接口

- [`models/urdf/robot.urdf`](models/urdf/robot.urdf) 是上游原始 URDF，包含连杆、惯量、关节和坐标系。上游把可视网格和碰撞体定义放在 MJCF 中。
- [`models/mjcf/scene.xml`](models/mjcf/scene.xml) 是负责编译地面与机器人的仿真入口，引用同级的 `robot.xml` 和 `assets/` 中的 25 个 STL。三个模型文件及网格与上游提交一致。 [Rhoban/microban 源文件](https://github.com/Rhoban/microban/tree/d0a128d180ecfce69eaaf31b295a0fce31280bfd/src/model) · [上游许可文件](models/UPSTREAM-LICENSE)
- `MicrobanWalk-v0` 默认训练机器人在平地沿世界坐标 `+X` 跟踪 `0.18 m/s`。奖励结合速度跟踪、姿态、朝向、横向漂移、动作平滑和执行器力矩。回合持续 10 秒，躯干过低或倾倒时提前结束。
- 动作为 19 维 `[-1, 1]` 的关节位置偏移，按执行器顺序排列。目标以中立姿势为基准，乘以 `0.50 rad` 后裁剪到关节限位。物理步长为 2 ms，策略控制频率为 50 Hz。观测包含 70 个值，包括姿态、速度、关节状态、目标速度和上一动作。
- 关节控制采用带力矩限幅的 PD 近似。增益和力矩上限供仿真训练使用，尚未做实机标定。

```python
import gymnasium as gym
import microban_env

env = gym.make("MicrobanWalk-v0", target_speed=0.18)
try:
    observation, info = env.reset(seed=42)
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)
    print(env.unwrapped.joint_names)
finally:
    env.close()
```
