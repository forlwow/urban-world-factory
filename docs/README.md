# 项目文档总索引（按研发方向分轨）

为避免物理仿真、场景渲染与真机采集三大并行工作流的文档和 PR 相互混杂，本仓库 `docs/` 采用 **「公共内核与规范 + 三条独立方向子目录」** 结构，各方向仅通过 [`DATA_CONTRACT.md`](DATA_CONTRACT.md) 中定义的标准工件（`RawCapture` / `SceneAsset` / `RolloutEpisode`）交互。

---

## 一、公共内核、规范与运维（所有方向共用）

| 文档 | 职责说明 |
| :--- | :--- |
| [ARCHITECTURE.md](ARCHITECTURE.md) | 总体架构设计、工件驱动 DAG、「一库一舱」与单卡进程隔离机制 |
| [CONVENTIONS.md](CONVENTIONS.md) | **仓库开发硬约定**：防乱铁律、第三方库三档管理、Git 分支与 PR 合并规范 |
| [DATA_CONTRACT.md](DATA_CONTRACT.md) | `$WM_DATA_ROOT` 四区结构、5 大标准工件目录清单与 `telemetry.h5` / `qa.json` 定义 |
| [SERVER_SINGLE_GPU_GUIDE.md](SERVER_SINGLE_GPU_GUIDE.md) | 间歇可用单张 RTX 4090 运维手册、显存账本与跨机 `--resume` 接力指南 |
| [WEEKLY_ROADMAP.md](WEEKLY_ROADMAP.md) | 8 周总体里程碑与每周组会汇报产出清单 |
| [weekly_log/TEMPLATE.md](weekly_log/TEMPLATE.md) | 周报记录模板 |

---

## 二、按方向分轨文档

### 1. 物理仿真与机器人动力学（`docs/physics/` · 追踪 [Issue #4](https://github.com/forlwow/urban-world-factory/issues/4)）
> 负责 MuJoCo / Isaac Lab 动力学仿真、通用点云碰撞地形（`hfield + box` / 3D 网格）、RL 步态策略与真机 SysID 对齐；**不依赖具体视觉渲染后端**（2DGS 或后续 3DGS + LiDAR 均可直接复用）。

| 文档 | 内容说明 |
| :--- | :--- |
| [physics/README.md](physics/README.md) | 物理线总索引、与渲染线的契约边界、通用 LiDAR 碰撞接口规划与分阶段落地清单 |
| [physics/S10_PHYSICS_DIAGNOSIS.md](physics/S10_PHYSICS_DIAGNOSIS.md) | 前进/后退抖动与原地旋转抽动/半踏步根因诊断报告、MuJoCo 4.1.0 受控 A/B 实测、参数三层标定矩阵与引擎选型 |
| [physics/S10_CALIBRATION_AND_SYSID.md](physics/S10_CALIBRATION_AND_SYSID.md) | 真机可合法导出资产边界、2 分钟 ROS 2 SysID 标定录包协议与四目外参对齐清单 |

### 2. 场景重建与视觉渲染（`docs/rendering/` · 当前实验在 [Issue #2](https://github.com/forlwow/urban-world-factory/issues/2) / [PR #3](https://github.com/forlwow/urban-world-factory/pull/3)）
> 负责实景视觉重建（当前 Oxford Keble 04 2DGS 实验，后续规划切换 **3DGS + LiDAR** 匹配 S10 传感器）、深度合成与视角修复。

| 文档 | 内容说明 |
| :--- | :--- |
| [rendering/README.md](rendering/README.md) | 渲染线总索引、2DGS 实验边界、未来 **3DGS + LiDAR** 迁移路线与同位姿合成契约 |

### 3. 真机采集与硬件对齐（`docs/capture/`）
> 负责云深处 Lynx S10 Pro 四目广角 + 双多线雷达 + IMU 实采流程、标定与 ROS 2 数据导出。

| 文档 | 内容说明 |
| :--- | :--- |
| [capture/README.md](capture/README.md) | 真机采集线索引、传感器规格入口与数据流衔接说明 |
| [capture/S10_CAPTURE_SOP.md](capture/S10_CAPTURE_SOP.md) | S10 Pro 校园 10 分钟实采检查清单、双步态安全切换规范与手机兜底方案 |
