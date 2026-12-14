# Urban World Factory

> **面向轮足/四足具身智能体（首期：云深处 DEEP Robotics Lynx S10 Pro）的可核验 4D 城市世界数据工厂**

本项目基于 **「标准数据工件（Artifact）+ 插件化算子（Operator）+ YAML 配方（DAG）+ 单卡串行断点接力」** 架构设计，解决具身世界模型研发中的五大工程痛点：
- **自由插层 / 删层**：通过修改 `recipes/*.yaml` 增删或跳过任意步骤，零代码侵入；
- **同层多库选优**：同类开源库（如 `gs2d` vs `pgsr`）并列实现统一工件契约，一键横向评测；
- **跨层端到端库友好**：不好拆层的库（如 `OmniRe`、`QuadVerse`、`UniScene`）按库名封装为复合插件，不强行拆解；
- **第三方源码改动可控**：严格采用 **外部扩展 (`ext/`) → 补丁 (`third_party/patches/`) → Fork** 三档管理；
- **适配间歇可用的单张 RTX 4090（24GB）**：每步子进程跑完立刻退出 100% 释放显存，基于 `manifest.json` 哈希缓存支持跨机 `--resume` 断点续跑。

---

## 目录导航

```text
urban-world-factory/
├── src/wf/
│   ├── core/              # 纯 CPU 微内核（5 大工件契约、注册表、单卡串行调度器、HDF5 存储）
│   ├── native/            # 纯自研算法（物理硬规则校验、Pearl 因果投影、FVScore 编译器、横向评测）
│   └── integrations/      # 「一库一舱」第三方库适配（每库固定 op.py + worker.py + 可选 ext/）
│       ├── deeprobotics_s10/
│       ├── gs2d/
│       ├── pgsr/
│       ├── nvidia_fixer/
│       ├── qwen_vl/
│       └── omnire/        # 跨层端到端复合插件示例
├── third_party/           # 外部库版本锁 (manifest.yaml) + 小改补丁 (patches/) + 源码区 (repos/, 忽略)
├── envs/                  # 按库隔离的运行环境说明与脚本（core_cpu / deeprobotics_s10 / gs2d / nvidia_fixer / qwen_vl / omnire）
├── configs/               # 静态配置（robots/lynx_s10.yaml、scenes/、integrations/）
├── recipes/               # YAML 实验配方（插层/删层/换库/A-B 基准对比）
├── scripts/               # 第三方库拉取/补丁快照脚本、本地 Git 保护钩子安装脚本
├── docs/                  # 按方向分轨的文档（公共规范 + locomotion/ 运动训练 + navigation/ 导航 + physics/ 物理仿真 + rendering/ 场景渲染 + capture/ 真机采集）
└── tests/                 # 纯 CPU 自动化测试（契约、DAG 插删、核验规则、端到端冒烟）
```

---

## 5 分钟纯 CPU 快速验证（Week 1 冒烟测试）

不需要 GPU、不需要借机器狗，在任意 Linux / macOS 机器上即可验证整个内核、Pearl 反事实投影与物理核验闭环：

```bash
# 1. 安装核心 CPU 环境（推荐新建 venv 或 conda 环境）
pip install -e ".[dev]"

# 2. 初始化输出数据盘根目录（默认可设为本地 /tmp/wm_data 或服务器 /data/urban-world-factory）
export WM_DATA_ROOT=/tmp/wm_data
wf init-data-root

# 3. 查看全部已注册的原子插件与跨层插件
wf list-ops

# 4. 校验所有 YAML 配方是否类型自洽（包含插层/删层/跨层配方）
wf validate recipes/w1_cpu_smoke.yaml
wf validate recipes/mvp_s10_static.yaml
wf validate recipes/full_verifiable.yaml

# 5. 跑通端到端纯 CPU 冒烟测试（生成模拟 S10 轨迹 -> 反事实干预 -> 物理硬规则质检 -> 生成周报）
wf run recipes/w1_cpu_smoke.yaml --resume

# 6. 运行全部自动化测试与代码规范检查
pytest
ruff check src tests scripts
```

## Week 2：官方 Lynx S10 仿真与多传感器录制（双后端）

- **单张 RTX 4090（主线：Isaac Sim 5.1.0 + Isaac Lab 2.3.2）**：
  ```bash
  bash envs/deeprobotics_s10/setup_4090_env.sh
  export WF_ENV_CMD_DEEPROBOTICS_S10="conda run --no-capture-output -n isaac_s10 python"
  wf run recipes/w2_s10_isaac_rough.yaml --gpu 0 --run-id W02_s10_isaac --resume
  ```
- **纯 CPU / EGL 轻量实跑验证（官方 `S10.xml` / `S10_track.xml` + 预训练 `policy.onnx`）**：
  ```bash
  bash envs/deeprobotics_s10_mujoco/setup_mujoco_env.sh
  export WF_ENV_CMD_DEEPROBOTICS_S10_MUJOCO="$(pwd)/.venv_s10_mujoco/bin/python"
  wf run recipes/w2_s10_mujoco_cpu.yaml --run-id W02_s10_mujoco --resume
  .venv_s10_mujoco/bin/python scripts/render_episode_report.py "$WM_DATA_ROOT/02_runs/W02_s10_mujoco"
  ```

---

## 核心约定与分方向文档索引（新成员 / 跨机器必读）

总导航见 [docs/README.md](docs/README.md)。

### 公共内核、规范与运维

| 文档 | 内容说明 |
| :--- | :--- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | 总体架构设计、工件驱动 DAG 原理、「一库一舱」与单卡进程隔离机制 |
| [docs/CONVENTIONS.md](docs/CONVENTIONS.md) | **开发硬约定**：防乱铁律、插件编写规范、第三方库修改三档管理、Git 分支与 PR 合并规范 |
| [docs/DATA_CONTRACT.md](docs/DATA_CONTRACT.md) | `$WM_DATA_ROOT` 输出四区结构、5 大工件目录清单、`telemetry.h5` + `qa.json` 字段定义 |
| [docs/SERVER_SINGLE_GPU_GUIDE.md](docs/SERVER_SINGLE_GPU_GUIDE.md) | 间歇可用双 4090 服务器单卡运行手册、显存账本与跨机 `rsync --resume` 指南 |
| [docs/WEEKLY_ROADMAP.md](docs/WEEKLY_ROADMAP.md) | 当前并行路线与原 8 周计划 |

### 按研发方向分轨文档

| 方向 | 入口文档 | 核心内容 |
| :--- | :--- | :--- |
| **运动策略训练** | [S10 通用运动策略 V1](docs/locomotion/README.md) | 程序化地形、转向和上下楼训练、ONNX 交付 |
| **导航与巡游** | [校园巡游计划](docs/navigation/README.md) | 多路点跟踪、独立地图测试与联合演示 |
| **物理仿真与动力学** | [docs/physics/README.md](docs/physics/README.md) | [S10 物理诊断与参数标定矩阵](docs/physics/S10_PHYSICS_DIAGNOSIS.md)、[真机 SysID 标定清单](docs/physics/S10_CALIBRATION_AND_SYSID.md)（独立追踪 [Issue #4](https://github.com/forlwow/urban-world-factory/issues/4)） |
| **场景重建与视觉渲染** | [docs/rendering/README.md](docs/rendering/README.md) | 当前 2DGS 实验（[PR #3](https://github.com/forlwow/urban-world-factory/pull/3)）与下一阶段 **3DGS + LiDAR** 切换规划及接口契约 |
| **真机采集与传感器对齐** | [docs/capture/README.md](docs/capture/README.md) | [云深处 Lynx S10 Pro 校园 10 分钟实采 SOP](docs/capture/S10_CAPTURE_SOP.md) 与传感器标定回填入口 |
