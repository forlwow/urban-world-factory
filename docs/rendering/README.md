# 场景重建与视觉渲染方向（Scene Reconstruction & Rendering Track）

> **定位**：负责从多视角图像 + 激光雷达点云构建可渲染的 3D/4D 城市场景资产（`SceneAsset`），并在给定仿真轨迹（`RolloutEpisode`）下完成同位姿视角渲染、Z-buffer 前景合成与视角伪影修复。  
> **与物理线解耦**：渲染后端的替换（2DGS → **3DGS + LiDAR** / PGSR / NuRec）不影响 `deeprobotics_s10` 物理仿真内核，只需保持 `SceneAsset` 与 `RolloutEpisode` 契约不变（见 [`../DATA_CONTRACT.md`](../DATA_CONTRACT.md)）。

---

## 一、当前路线与后续切换规划

### 1. 现有基线：Oxford Spires Keble 04 + 2DGS（追踪 [Issue #2](https://github.com/forlwow/urban-world-factory/issues/2) / [PR #3](https://github.com/forlwow/urban-world-factory/pull/3)）
- 现阶段验证了 `Oxford Spires` 鱼眼去畸变、TLS 米制配准、2DGS 训练、TLS 深度监督、实拍地面重投影融合、四向/偏航深度审计与 1 cm 局部地面图集。
- 4090 运行命令与消融步骤详见 [`../SERVER_SINGLE_GPU_GUIDE.md`](../SERVER_SINGLE_GPU_GUIDE.md)。

### 2. 下一阶段目标：**3DGS + LiDAR**（直接匹配 S10 Pro 采集器）

Keble 04 的同步移动 LiDAR 下载、A/B 训练和回放命令见 [3DGS + LiDAR 运行手册](KEBLE04_GSPLAT_LIDAR.md)。
- **动机**：云深处 Lynx S10 Pro 实机标配 **四向广角相机 + 前后双多线 LiDAR + IMU**，切向 **3DGS + LiDAR**（高密度雷达点云初始化与几何先验 + 3DGS 快速高质量渲染）能与真机采集器天然对齐，同时规避纯单视角/稀疏视角 2DGS 在远楼和草地边界的拖影退化。
- **拟对接接口（遵循「一库一舱」规范 [`../CONVENTIONS.md`](../CONVENTIONS.md)）**：
  - **输入（`RawCapture`）**：由真机采集线（[`../capture/README.md`](../capture/README.md)）或公开数据集经 LiDAR SLAM（如 `lightning-lm-deep-robotics`）生成的无漂移米制点云 + 标定去畸变后的四目图像与精确 6-DoF 位姿。
  - **输出（`SceneAsset`）**：
    - 视觉侧：3DGS 高斯资产（`.ply` / NuRec `.usd`）与相机渲染参数；
    - 物理侧：复用已落地的[通用地形模块](../../src/wf/native/terrain_hfield.py)，从同一份米制 LiDAR 点云生成保边平滑的 `hfield + box`，保证视觉与物理 1:1 米制对齐。
  - **合成与验收**：复用 `RolloutEpisode` 导出的 `cameras/*_c2w`、内参和 `sensors/fg_depth_third_person`，支持与 2DGS / PGSR 在相同轨迹和留出视角下做 A/B 横向评测（PSNR / SSIM / LPIPS / 分距离深度 P95 / 遮挡误差）。

---

## 二、相关文档

- 总体架构与同层多库选优机制：[`../ARCHITECTURE.md`](../ARCHITECTURE.md)
- 4090 单卡显存账本与运行手册：[`../SERVER_SINGLE_GPU_GUIDE.md`](../SERVER_SINGLE_GPU_GUIDE.md)
- 物理线解耦说明与碰撞地形契约：[`../physics/README.md`](../physics/README.md)
- 真机传感器采集 SOP：[`../capture/S10_CAPTURE_SOP.md`](../capture/S10_CAPTURE_SOP.md)

## 物理与视觉工件各自运行

Keble04 的仿真从 TLS 碰撞场景开始。2DGS 重建输出视觉场景，两条路径在合成步骤汇合。新 MuJoCo 轨迹在 `artifact.json` 的 `summary.physics_scene_asset_id` 记录实际碰撞场景。重放读取该工件，并核对它和视觉工件的场景 ID 及米制变换。旧轨迹沿用原来的组合场景。

CPU 短测与 2DGS demo 使用相同的米制对齐参数（出生偏移 4.5 m、ROI 边距 6.0 m）。两套配方的新 TLS 工件共用保边地形模块。已有闭环和 `side_ab` 模型时，用新 run ID 生成物理轨迹并合成：

```bash
source scripts/env_workspace.sh
run_id="W03_keble04_splitcheck_$(date +%Y%m%d_%H%M%S)"
MUJOCO_GL=egl wf run recipes/w3_oxford_keble_cpu_sim.yaml --run-id "$run_id"

runs="$WM_DATA_ROOT/02_runs"
base="$runs/W03_keble04_demo_closed_loop"
python -m wf.integrations.gs2d.replay "$base" --gpu 1 \
  --rollout-run "$runs/$run_id" --visual-run "$runs/W03_keble04_side_ab" \
  --ground-texture --ground-photo-weight 1 --video \
  --output "$runs/$run_id/report/diagnostics/side_ab_sync"
```

检查输出中的 `summary.json` 及两列合成视频。此 CPU 配方是 7 秒直行、转弯和停车。完整 26 秒闭环使用 `recipes/w3_oxford_keble_demo.yaml`。要比较 2DGS 提取的碰撞地形，在配方里设置 `collision_source: gs2d_tsdf`，同时将 `sim_s10.inputs_from` 显式设为 `[recon_gs2d]`。
