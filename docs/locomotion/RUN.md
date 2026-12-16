# RL-0001 基线与 RL-0002 转向

在独立的仓库工作目录运行。训练无需校园数据、渲染或 MuJoCo。使用官方 S10 rough 任务和同一份程序化地形，两组训练只改变转向命令采样与奖励。两阶段沿用相同的 57 维观测与 16 维动作。

## 4090 首次准备

从仓库根目录执行。安装脚本会在当前工作目录的 third_party/repos 下检出依赖，固定 rl_training 到 704ebfaa，并初始化其模型子模块。使用独立的 Conda 环境和 Isaac Lab 目录，避免改动现有重建环境。安装需要能访问 NVIDIA 软件源与 GitHub。按 Isaac Sim 的提示阅读并决定是否接受许可。

```bash
bash envs/deeprobotics_s10/setup_4090_env.sh isaac_s10_rl "$HOME/IsaacLab-s10-rl"
conda activate isaac_s10_rl
source scripts/env_workspace.sh
bash scripts/s10_rl.sh smoke 1
```

末位 1 为物理 GPU 编号，进程内映射为 cuda:0。smoke 使用 32 个环境，两轮基线更新后在新进程恢复并执行两轮转向更新。输出在独立的 rl_smoke_* 目录。确认两个阶段均有 export/policy.onnx、恢复日志与新策略的 params/env.yaml 中的 turn_reward。短训仅检查链路。

## 正式训练

```bash
ENVS=2048 BASE_ITERS=5000 TURN_ITERS=3000 bash scripts/s10_rl.sh all 1
```

也可以按顺序单独运行 base 和 turn。迭代次数为每次新增的更新预算，首次实验用于验证趋势，不能据此推定收敛。显存不足可将 ENVS 下调至 1024。正式目录已存在时拒绝覆盖。脚本只从可信的本地 PPO 检查点恢复，官方部署 ONNX 仅用于评测。

- `$WM_DATA_ROOT/02_runs/rl_0001` 保存官方配置从头训练的结果。
- `$WM_DATA_ROOT/02_runs/rl_0002` 从上一阶段最后的训练检查点继续，包含优化器状态。纯转向采样比例参数从 0.10 提至 0.35。线速度指令模长低于 0.10 m/s 且角速度指令绝对值超过 0.20 rad/s 时启用新奖励。
- 新奖励按 5 N 判定承重，要求对侧两轮支撑，按抬起组中较低轮的相对高度连续给分，到 5.5 cm 饱和。用 0.25 s 平滑历史鼓励另一组接替，惩罚承重轮沿水平轮轴的运动。训练使用轮心横向速度近似，物理评测用接触点速度。地形倾斜时相对高度存在偏差，先看平地复测。
- 每组保留 train.log、run.json、logs/rsl_rl 下的训练检查点与配置、checkpoint.txt、export 目录。run.json 中的吞吐含启动耗时，进程显存根据日志输出间隔约 30 秒采样，无法取得时省略。导出仅支持此版本未归一化的 ELU actor，使用 32 组输入对比 PyTorch 与 ONNX Runtime。验证通过后才生成 policy.onnx。

若训练中断，选择完整的 model_*.pt，在新目录继续。以下示例从已完成的基线继续转向训练。若要恢复中断的转向训练，将 ck 改成该次转向训练的实际检查点路径。单独导出时使用 export 子命令。自定义目录的评测也需指定对应权重。

```bash
runs="$WM_DATA_ROOT/02_runs"
ck=$(cat "$runs/rl_0001/checkpoint.txt")
python scripts/s10_rl.py turn --resume "$ck" --out "$runs/rl_0002_retry" --gpu 1 --iterations 3000
python scripts/s10_rl.py export --resume "$ck" --out "$runs/rl_0001_reexport"
```

## 独立复测

在装有 MuJoCo、ONNX Runtime 与本项目的 CPU 环境运行。默认使用 deep_robotics_model 的 S10.xml 和 sdk_deploy 的原版 ONNX。可用 S10_MJCF_XML 和 S10_POLICY_ONNX 指向其他基线文件。

```bash
conda activate world
source scripts/env_workspace.sh
bash scripts/s10_rl.sh audit
python scripts/bench_s10_physics.py --xml third_party/repos/deep_robotics_model/S10/mjcf/S10.xml \
  --policy "$WM_DATA_ROOT/02_runs/rl_0002/export/policy.onnx"
```

audit 将官方、基线、转向三组结果写入 rl_0002/turn_audit.json。独立使用 scripts/s10_turn_audit.py 时可重复传 --policy。每档 12 s，前 0.6 s 不计入轮地统计。轮序 FL、FR、HL、HR。A 表示 FL 和 HR 同时卸载且另一组承重，B 相反。其余时刻不计入任一组。switches 仅计算持续至少 20 ms 的有效对角状态切换。侧滑按接触法向力加权，抬升幅度以轮心高度 P95 减 P5 估计。

### 官方基准实测

2026-12-14，MuJoCo 4.1.0、ONNX Runtime 1.32.0，模型 b428a57，SDK aebe93a，平地摩擦 1.0，物理步长 1 ms。下表为官方部署策略的独立测试，与校园演示分开记录。

| 指令 rad/s | 平均角速度 rad/s | A 占比 | B 占比 |
| ---: | ---: | ---: | ---: |
| +0.6 | 0.442 | 15.8% | 1.6% |
| −0.6 | −0.531 | 3.1% | 22.1% |
| +0.8 | 0.558 | 15.7% | 3.7% |
| −0.8 | −0.747 | 4.9% | 28.2% |
| +1.0 | 0.800 | 19.7% | 7.7% |
| −1.0 | −1.084 | 9.0% | 39.4% |

各档均未形成满足上述持续时间的交替。验收先检查转速跟踪、倾角与平地回归，再比较每档两组占比差、有效切换次数和四轮承重侧滑。停转、腾空或整体抬升不能判为改善。若要单独归因于奖励修改，应从同一检查点按 base 配置继续相同更新次数作为额外对照。

## RL-0003 同预算对照与逐轮复测

在 RL checkout 内执行。先激活 isaac_s10_rl。选空闲的物理卡，下面以 0 为例。

```bash
bash scripts/s10_rl.sh control-check 0
bash scripts/s10_rl.sh control 0
```

control-check 仅读取训练记录和检查点，不占 GPU，不检查可用显存。control 从 rl_0001/checkpoint.txt 指向的 PPO 文件恢复，校验其 SHA256 与 rl_0002/run.json 中父检查点一致，复用后者实际的环境数、迭代预算和种子，保留官方任务默认采样和奖励。输出到新的 rl_0003，拒绝覆盖。不使用 ENVS 和 TURN_ITERS 覆盖对照预算。比较 0002 与 0003 只能评估采样和奖励的合并效应。

在 world 环境执行。需要 MuJoCo、ONNX Runtime、matplotlib、Pillow、支持 libx264 的 ffmpeg 和可用的离屏渲染后端。官方策略先读取 S10_POLICY_ONNX，否则依次查当前 checkout 和同级 urban-world-factory 下的 sdk_deploy。可用 S10_MJCF_XML 指定 S10 模型。普通 audit 保持原有汇总模式。

```bash
source scripts/env_workspace.sh
bash scripts/s10_rl.sh diagnose
# 等 rl_0003 完成后可直接运行四策略评测，也可跳过上面的三策略评测
bash scripts/s10_rl.sh compare
```

diagnose 的目录是 $WM_DATA_ROOT/02_runs/rl_0002/report/turn_0002，compare 是 rl_0003/report/turn_0003。两个命令都要求新目录，可用 TURN_REPORT 指定其他路径。每档 12 秒、逐毫秒记录。turn_review.zip 包含 JSON、六张图及正负 1 rad/s 两段同步视频。逐轮 NPZ 留在本机，p 和 c 分别是 JSON 策略与工况的零起始下标。视频上方为俯视，下方为侧视，镜头跟随机身平移，方位固定。每段先正常播放，随后以 0.25 倍回放第 1 到 3 秒。浅绿色为承重，橙色为卸载。

若生成图表或视频失败，保留已写出的 JSON 和 NPZ。修复环境后用已有记录回放，无需重复仿真。回放需保持原始 XML 和引用的网格可用。

```bash
export TURN_REPORT="$WM_DATA_ROOT/02_runs/rl_0002/report/turn_0002"
python scripts/s10_turn_report.py "$TURN_REPORT" --plots-only
bash scripts/s10_rl.sh replay
unset TURN_REPORT
```

- sensitivity 以 2、5、10 N 和 5、10、20、40 ms 重算对角切换。占比包含短暂卸载，持续时间只筛选切换计数。主判据保持 5 N 和 20 ms。
- clearance_mm 是碰撞体与地平面的有符号最小距离，轻微负数表示接触穿透。lift_p95_mm 仍为轮心高度分位差。xy_peak_m 和 xy_end_m 从首个物理采样点算起，覆盖启动段。
- slip_distance_m 对每毫秒四轮承重横向速率的算术均值积分，未承重轮贡献零。slip_m_per_rad 除以同期绝对角速度积分，接近零转角时为 null。两项与原有按力加权的 lateral_mps 分开读。与速度、轮地统计一样跳过前 0.6 秒。先判断是否按指令转动，再比较侧滑和交替。
