# 物理仿真与机器人动力学方向（Physics & Locomotion Track）

> **追踪 Issue**：[#4](https://github.com/forlwow/urban-world-factory/issues/4)  
> **特性分支**：`fix/s10-mujoco-physics-stability`（基于 `main` 独立演进）  
> **设计原则**：通过 `SceneAsset`（碰撞地形）与 `RolloutEpisode`（位姿/关节/接触/前景深度）两大契约与视觉渲染线解耦；无论上游场景视觉采用 2DGS 还是后续切换为 **3DGS + LiDAR**，本方向产出的物理引擎修复、通用点云碰撞地形和动力学回归均 100% 复用。

---

## 文档清单

| 文档 | 用途 |
| :--- | :--- |
| [S10_PHYSICS_DIAGNOSIS.md](S10_PHYSICS_DIAGNOSIS.md) | 完整问题定位报告：前进/后退抖动与原地旋转抽动/半踏步根因证据、MuJoCo 4.1.0 受控 A/B 实测表、三层参数分类矩阵与仿真引擎选型 |
| [S10_CALIBRATION_AND_SYSID.md](S10_CALIBRATION_AND_SYSID.md) | 真机可导出资产边界、2 分钟 ROS 2 SysID 标定录包协议与四目相机外参对齐清单 |

---

## 与渲染线的接口契约（为什么两者完全平行）

1. **输入契约（`SceneAsset` 碰撞侧）**：
   - MuJoCo 后端消费通用点云生成的 `physics/terrain_spec.json` + 16-bit `hfield` PNG + 分块 `box`（后续规划抽成独立通用模块 `src/wf/native/terrain_hfield.py`，统一服务 Oxford TLS 与 S10 实采双多线 LiDAR 点云）；
   - Isaac Lab 后端消费任意非凸 3D 碰撞网格 USD。
2. **输出契约（`RolloutEpisode`）**：
   - 导出 `telemetry.h5`（6-DoF 基座位姿、16 关节状态与力矩、四轮接触力、IMU、双 LiDAR 点云、逐帧 OpenCV `cameras/*_c2w` 外参及前景深度 `sensors/fg_depth_third_person`）与旁路 `videos/*.mp4`、`qa.json`。
   - 任意视觉渲染后端（2DGS、3DGS + LiDAR、PGSR、NuRec）直接消费同一套 `RolloutEpisode` 即可完成同位姿背景渲染与前景合成。

---

## 分阶段落地路线

- **Phase 1（CPU 离线回归基准）**：建立涵盖 `平地 + 噪声 hfield + 8/10 cm 台阶 + 12° 坡 + 原地/弧线转向` 的自动化物理回归测试，自动检测 `z_std`、帧间 `dz`、力矩饱和率、轮速翻号次数、爬阶完成度与转向收敛。
- **Phase 2（MuJoCo 底座修复与参数标定）**：
  - 解耦 MuJoCo 步长（`0.001 / 0.002 s`）与 Isaac Lab 200 Hz 常量，补齐四轮 `dof_armature = 0.0005`；
  - 抽取通用点云碰撞地形生成器 `src/wf/native/terrain_hfield.py`（低分位数 + 保边平滑去噪）；
  - 增加出生静置预热、速度指令加减速斜坡与第三人称相机 Z 轴平滑；
  - 在多场景基准上标定轮-地摩擦系数（兼顾 8/10 cm 台阶爬升与转向）及闭环转向参数。
- **Phase 3（真机 SysID 与中期升级）**：
  - 采集真机 2 分钟标定包完成质量/摩擦/延迟对齐；
  - 在 4090 上收口 `Isaac Sim 5.1.0 + Isaac Lab 2.3.2` 后端并补齐前景导出；
  - 在 `DeepRoboticsLab/rl_training` 上按需重训高抬腿对称旋转与 12–20 cm 楼梯策略权重。
