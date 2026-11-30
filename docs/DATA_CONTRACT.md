# 输出目录结构与数据契约规范（DATA_CONTRACT）

所有运行期数据统一存放在环境变量 `WM_DATA_ROOT` 指定的服务器数据盘目录下，**严禁放进 Git 仓库**。

---

## 一、`$WM_DATA_ROOT` 四区顶层布局

```text
$WM_DATA_ROOT/
├── 00_weights/                 # 只读模型权重缓存（S10 policy.onnx、Fixer、Qwen2.5-VL-7B）
├── 01_artifacts/               # 【内容寻址共享工件库】只增不改、跨实验零拷贝复用
│   ├── raw_captures/           #   <name>__<op>__<hash>/
│   ├── scenes/                 #   <name>__<op>__<hash>/
│   ├── episodes/
│   │   ├── sim_raw/            #   原始仿真录制轨迹
│   │   ├── fixed/              #   经 NVIDIA Fixer 修复后的轨迹
│   │   └── counterfactual/     #   经 Pearl 因果反事实干预的轨迹
│   ├── datasets/               #   经核验汇总的 VerifiedDataset 索引
│   └── eval/                   #   横向评测结果
├── 02_runs/                    # 【按实验/周次归档】每次 wf run 独立目录（轻引用，不拷贝大文件）
│   └── <YYYYMMDD_HHMMSS>_<recipe>/
│       ├── recipe_snapshot.yaml
│       ├── config_snapshot/
│       ├── git_info.json
│       ├── manifest.json       # ★ 单卡断点续跑清单（每步状态、配置哈希、产物路径）
│       ├── logs/               # 每步完整 stdout/stderr 日志与请求响应 JSON
│       └── report/             # ★ 周会汇报专用包（summary.md / charts / demos / rejected_cases）
└── 03_releases/                # 【冻结版本化数据集】v0.1 / v1.0，直接对接下游 RL/VLA 训练
```

---

## 二、五大标准工件内部结构

每个工件目录根部**必须包含 `artifact.json`**（由 `wf.core.artifacts.ArtifactMeta` 生成），记录 `artifact_id`、`kind`、`producer_op`、`parent_artifacts`、`config_hash` 与 `git_commit`。

### 1. `RawCapture`（原始解包素材）
- `artifact.json`
- `calibration.json`：S10 四目广角原始内参/畸变 + 去畸变后针孔内参 + 双雷达/IMU 固定外参
- `poses_traj.parquet`：时间对齐的 6-DoF SLAM/LIO 轨迹
- `frames/{front,back,left,right}/*.png`：去畸变后对齐帧
- `lidar/{front,back}/*.npy`：前后双雷达点云

### 2. `SceneAsset`（3D/4D 场景资产）
- `artifact.json`
- `scene_graph.json`：符合 `SceneGraphContract`（世界坐标系 `world_enu`、边界、摩擦先验、动态实体列表）
- `visual/splat.ply` + `visual/scene_nurec.usd`
- `physics/collision.obj` + `physics/collision.usd`
- `preview/orbit_rgb.mp4` + `preview/mesh_wireframe.png`

### 3. `RolloutEpisode`（单条多模态轨迹目录 `ep_xxxxx/`）
采用 **「数值/深度/雷达进 `telemetry.h5` + 四目视频旁路 `videos/*.mp4` + 核验结果旁路 `qa.json`」** 结构，兼顾存储效率、肉眼双击预览与重跑核验不重写大文件：

| 文件 / HDF5 路径 | 形状与类型 | 说明 |
| :--- | :--- | :--- |
| `meta.json` | JSON (`EpisodeMetaContract`) | `episode_id`、`scene_id`、`robot_model`、`agent_id`、`is_counterfactual`、`parent_episode_id` |
| `videos/cam_{front,back,left,right}.mp4` | MP4 | 四向去畸变针孔视角视频（可直接双击预览） |
| `telemetry.h5:/timestamps` | `[T]` `float64` | 严格单调递增时间戳（秒） |
| `telemetry.h5:/robot/base_pose` | `[T, 7]` `float32` | 世界系位姿 `(x, y, z, qw, qx, qy, qz)` |
| `telemetry.h5:/robot/base_vel` | `[T, 6]` `float32` | 线速度 + 角速度 |
| `telemetry.h5:/robot/joint_pos` | `[T, 16]` `float32` | S10 12 腿关节 + 4 轮关节位置 |
| `telemetry.h5:/robot/joint_vel` | `[T, 16]` `float32` | 16 关节速度 |
| `telemetry.h5:/robot/joint_torque` | `[T, 16]` `float32` | 16 关节力矩 |
| `telemetry.h5:/robot/wheel_contact` | `[T, 4, 3]` `float32` | 四轮足端 3D 接触力 |
| `telemetry.h5:/robot/imu` | `[T, 6]` `float32` | 线加速度 + 角速度 |
| `telemetry.h5:/robot/action_cmd` | `[T, 3]` `float32` | 速度/导航指令 `(vx, vy, wz)` |
| `telemetry.h5:/sensors/depth_front` | `[T, H, W]` `float16` | 米制深度图（按需扩展四向） |
| `telemetry.h5:/sensors/lidar_{front,back}` | `[T, N, 4]` `float32` | 前后双多线雷达点云 `(x, y, z, intensity)` |
| `telemetry.h5:/world/dynamic_actors` | `[T, M, 8]` `float32` | 外生动态行人/障碍物轨迹（Pearl 反事实时锁死不变） |
| `qa.json` | JSON (`EpisodeQAReport`) | L4a 物理规则违规、L4b VLM/FVScore 得分、WIMLE 样本权重 |

### 4. `VerifiedDataset` & `EvalResult`
- `dataset_index.json`（及发布时导出的 `index.parquet` + `lerobot_export/`）：仅引用合格轨迹路径并附带 `wimle_weight`。
- 周会汇报材料统一同步生成到 `02_runs/<run_id>/report/summary.md` 与 `metrics.json`。
