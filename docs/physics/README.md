# 物理仿真与机器人动力学方向（Physics Track）

> **追踪 Issue**：[#4](https://github.com/forlwow/urban-world-factory/issues/4)  
> **基线**：物理稳定性修复已通过 [PR #5](https://github.com/forlwow/urban-world-factory/pull/5) 合入主线。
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

- **Phase 1（CPU 离线回归基准 — 已完成）**：
  - 独立基准脚本 [`scripts/bench_s10_physics.py`](../../scripts/bench_s10_physics.py) 与自动化回归测试 [`tests/test_s10_physics_regression.py`](../../tests/test_s10_physics_regression.py)，覆盖 `flat_cruise`、`noisy_hfield_raw` vs `noisy_hfield_smoothed`（含 8 cm 路缘保边检验）、`stairs_8cm`、`stairs_10cm`、`spin_ccw`/`spin_cw`、`arc_turn` 以及端到端 `external_scene` + L4a 校验。
- **Phase 2（MuJoCo 底座修复与参数标定 — 已完成）**：
  - 解耦 MuJoCo 步长（`MUJOCO_SIM_DT_SEC = 0.001 s` / `MUJOCO_POLICY_DECIMATION = 20`）与 Isaac Lab 200 Hz 常量，补齐四轮 `dof_armature = 0.0005`（[`s10_campus_cfg.py`](../../src/wf/integrations/deeprobotics_s10/ext/s10_campus_cfg.py)、[`worker.py`](../../src/wf/integrations/deeprobotics_s10/worker.py)）；
  - 抽取通用点云碰撞地形生成器 [`src/wf/native/terrain_hfield.py`](../../src/wf/native/terrain_hfield.py)（逐格 15% 分位数 + 3×3 中值 + `4 cm` 保边平滑，噪声 hfield `z_std` 由 `11.08 mm → 0.79 mm`，8 cm 路缘高度保留 `100.2%`）；
  - 落地 `0.425 m` 稳态出生高度 + `0.4 s` 零速静置预热、`CommandSlewLimiter` 加减速斜坡、`2.0°` 航向保持死区、世界系 `third_person` 相机 Z 轴低通平滑（`tau = 0.25 s`），并将程序化楼梯默认摩擦标定为 `S10_DEFAULT_STAIR_FRICTION = 1.45`（平地/外部点云保持 `1.0`），兼顾 8 cm 与 10 cm 垂直台阶爬升。
  - **实测回归结果（MuJoCo 4.1.0 + 官方 `S10.xml` + `policy.onnx`）**：7/7 物理稳定门禁全过（旧 `dt=0.005 s` 基线 0/7）；`w2_s10_mujoco_cpu.yaml` 端到端 3/3 轨迹（含 5 路渲染视频、深度与双 LiDAR）100% 通过 L4a 物理核验。
- **Phase 3（真机 SysID 与中期升级 — 待进行）**：
  - 采集真机 2 分钟标定包完成质量/摩擦/延迟对齐；
  - 在 4090 上收口 `Isaac Sim 5.1.0 + Isaac Lab 2.3.2` 后端并补齐前景导出；
  - 用官方基线独立维护物理回归。收到[运动训练线](../locomotion/README.md)的冻结策略后，另测双向转弯侧滑、连续上楼与下楼，分别记录结果。

## 快速复现验证

```bash
# 纯 CPU 单元测试（CI 等价）
pytest -v

# 含真 MuJoCo + ONNX 全量物理回归
S10_MJCF_XML=/path/to/S10.xml S10_POLICY_ONNX=/path/to/policy.onnx pytest -v

# 7 场景离线物理稳定性基准
python scripts/bench_s10_physics.py --xml /path/to/S10.xml --policy /path/to/policy.onnx
```
