# 场景重建与视觉渲染方向（Scene Reconstruction & Rendering Track）

> **定位**：负责从多视角图像 + 激光雷达点云构建可渲染的 3D/4D 城市场景资产（`SceneAsset`），并在给定仿真轨迹（`RolloutEpisode`）下完成同位姿视角渲染、Z-buffer 前景合成与视角伪影修复。  
> **与物理线解耦**：渲染后端的替换（2DGS → **3DGS + LiDAR** / PGSR / NuRec）不影响 `deeprobotics_s10` 物理仿真内核，只需保持 `SceneAsset` 与 `RolloutEpisode` 契约不变（见 [`../DATA_CONTRACT.md`](../DATA_CONTRACT.md)）。

---

## 一、当前路线与后续切换规划

### 1. 现有基线：Oxford Spires Keble 04 + 2DGS（追踪 [Issue #2](https://github.com/forlwow/urban-world-factory/issues/2) / [PR #3](https://github.com/forlwow/urban-world-factory/pull/3)）
- 现阶段验证了 `Oxford Spires` 鱼眼去畸变、TLS 米制配准、2DGS 训练、TLS 深度监督、实拍地面重投影融合、四向/偏航深度审计与 1 cm 局部地面图集。
- 4090 运行命令与消融步骤详见 [`../SERVER_SINGLE_GPU_GUIDE.md`](../SERVER_SINGLE_GPU_GUIDE.md)。

### 2. 下一阶段目标：**3DGS + LiDAR**（直接匹配 S10 Pro 采集器）
- **动机**：云深处 Lynx S10 Pro 实机标配 **四向广角相机 + 前后双多线 LiDAR + IMU**，切向 **3DGS + LiDAR**（高密度雷达点云初始化与几何先验 + 3DGS 快速高质量渲染）能与真机采集器天然对齐，同时规避纯单视角/稀疏视角 2DGS 在远楼和草地边界的拖影退化。
- **拟对接接口（遵循「一库一舱」规范 [`../CONVENTIONS.md`](../CONVENTIONS.md)）**：
  - **输入（`RawCapture`）**：由真机采集线（[`../capture/README.md`](../capture/README.md)）或公开数据集经 LiDAR SLAM（如 `lightning-lm-deep-robotics`）生成的无漂移米制点云 + 标定去畸变后的四目图像与精确 6-DoF 位姿。
  - **输出（`SceneAsset`）**：
    - 视觉侧：3DGS 高斯资产（`.ply` / NuRec `.usd`）与相机渲染参数；
    - 物理侧：复用物理线通用模块（规划 `src/wf/native/terrain_hfield.py`）从同一份米制 LiDAR 点云生成平滑 `hfield + box` 或 3D 碰撞网格，保证视觉与物理 1:1 米制对齐。
  - **合成与验收**：复用 `RolloutEpisode` 导出的 `cameras/*_c2w`、内参和 `sensors/fg_depth_third_person`，支持与 2DGS / PGSR 在相同轨迹和留出视角下做 A/B 横向评测（PSNR / SSIM / LPIPS / 分距离深度 P95 / 遮挡误差）。

---

## 二、相关文档

- 总体架构与同层多库选优机制：[`../ARCHITECTURE.md`](../ARCHITECTURE.md)
- 4090 单卡显存账本与运行手册：[`../SERVER_SINGLE_GPU_GUIDE.md`](../SERVER_SINGLE_GPU_GUIDE.md)
- 物理线解耦说明与碰撞地形契约：[`../physics/README.md`](../physics/README.md)
- 真机传感器采集 SOP：[`../capture/S10_CAPTURE_SOP.md`](../capture/S10_CAPTURE_SOP.md)
