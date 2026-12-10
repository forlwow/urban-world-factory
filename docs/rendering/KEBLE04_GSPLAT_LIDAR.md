# Keble 04 3DGS + 移动 LiDAR

[Issue #10](https://github.com/forlwow/urban-world-factory/issues/10) 的第一阶段使用现有 `side_ab` 针孔图、固定留出集和米制位姿训练静态 3DGS。A、B 共用移动 LiDAR 种子和 MCMC，B 加实测深度监督。两组可以接同一条已录制的 S10 MuJoCo 轨迹，通过 TLS 评估原始渲染并合成机器人。

## 1. 下载数据

从仓库根目录在 4090 服务器执行。已有 `WM_DATA_ROOT` 时保留原值。没有设置时，默认使用代码仓库的同级 `data/`。

```bash
source scripts/env_workspace.sh
printf '%s\n' "$WM_DATA_ROOT"
python scripts/fetch_oxford_spires_keble04.py --mobile-lidar --dry-run
python scripts/fetch_oxford_spires_keble04.py --mobile-lidar
```

脚本跳过已有下载并支持从 `.part` 断点续传。默认目录如下。

```text
$WM_DATA_ROOT/01_artifacts/raw_captures/oxford_spires_keble_04_source/
├── nvs_keble_04.zip
├── nvs_keble_04/                          # 自动解压，保留原始帧名和相机元数据
├── gt_cloud_merged.pcd                    # TLS 参考与已有碰撞地形的来源
├── gt-tum.txt                             # 参考基座位姿
└── mobile_lidar/
    ├── undist-clouds-image-synced.zip     # 6.17 GB，用于初始化与轴向深度投影
    └── depths_euc.zip                    # 1.12 GB，官方沿射线深度，供人工交叉核对
```

移动 ZIP 直接按成员读取。正式监督从同步点云投影到现有针孔内参，输出单位为米的相机轴向深度。官方 `depths_euc.zip` 的 PNG 保留原始鱼眼投影，可人工核对时间戳和深度类型。若已通过 `hf download` 把官方目录树下载在 `mobile_lidar/` 里，本流程识别原目录树，无需移动或重新下载 ZIP。若用 `--out-dir` 改了数据位置，运行入口相应传 `--source-dir <目录>`。

这次新增下载约 7.29 GB。数据来源是 [Oxford Spires Keble 04 processed](https://huggingface.co/datasets/ori-drs/oxford_spires_dataset/tree/3ec40ae603cdabd68ddb9f2c574550791cbb561a/sequences/2024-03-12-keble-college-04/processed)。首阶段复用现有 `side_ab` 与物理 rollout，保留它们的工件和 `manifest.json`。

## 2. CPU 预处理

```bash
python -m pip install -e . 'opencv-python-headless>=4.8'
runs="$WM_DATA_ROOT/02_runs"
side="$runs/W03_keble04_side_ab"

python -m wf.integrations.gsplat.run \
  --capture-run "$side" --run-id gsplat_0001 --prepare-only
```

如果 `side_ab` 的 run 路径有变化，可传 `--capture-dir "$WM_DATA_ROOT/01_artifacts/raw_captures/<实际工件名>"`。它应包含 `artifact.json`、针孔 COLMAP 文本、图像、`alignment.json` 和原固定留出集。旧工件没有 `frame_sources.json` 时，入口使用原 NVS 位姿及原 Sim(3) 找回时间戳，匹配含歧义时会报错。

检查控制台打印的 `diagnostics/` 路径。先看 `projection_summary.json` 的三路匹配数，再看 `cam0_*.jpg`、`cam1_*.jpg`、`cam2_*.jpg` 中投影是否贴合地面、墙脚和台阶。图像和扫描的频率不同。代码允许 60 ms 内的邻近扫描，使用扫描自身的参考位姿把点变到米制世界，再用图像自身的相机位姿投影。报告单独记录完全同时间戳的帧数和每帧的时间差。训练帧匹配率低于 80% 或某一路无匹配时，入口报错并写出匹配统计。阈值配置在 `recipes/w3_oxford_keble_gsplat.yaml`。

## 3. 安装并冒烟

```bash
PIP_INDEX_URL=https://pypi.org/simple CUDA_VISIBLE_DEVICES=1 \
  bash envs/gsplat/setup_4090_env.sh
source scripts/env_workspace.sh

python -m wf.integrations.gsplat.run \
  --capture-run "$side" --gpu 1 --run-id gsplat_0000 --smoke
```

脚本使用独立的 Conda `gsplat` 环境，锁定 Python 3.10、PyTorch 2.4.0/cu124 和官方 gsplat 1.5.3 wheel，并在选定 GPU 上验证光栅化的前向及反向。服务器只有 GPU 0 可用时，两处都改为 `0`。冒烟使用短迭代、四分之一分辨率和 PSNR/SSIM，验证训练、两组权重导出与留出图评估。

脚本先校验 wheel 的 SHA-256，再交给 pip 安装。GitHub Releases 返回空文件或无效内容时，会改用官方 Release Asset API。若服务器两条下载路径都失败，可从 [gsplat v1.5.3](https://github.com/nerfstudio-project/gsplat/releases/tag/v1.5.3) 下载 `gsplat-1.5.3+pt24cu124-cp310-cp310-linux_x86_64.whl`，复制到服务器并指定本地文件。

```bash
WF_GSPLAT_WHEEL="$PWD/gsplat-1.5.3+pt24cu124-cp310-cp310-linux_x86_64.whl" \
  PIP_INDEX_URL=https://pypi.org/simple CUDA_VISIBLE_DEVICES=1 \
  bash envs/gsplat/setup_4090_env.sh
```

## 4. 正式训练并回放 26 秒

验收归档 `0002` 自带 `01_artifacts/` 和 `02_runs/0002/`。下面把 `acceptance_root` 指向实际解压根目录；若已经把归档直接并入数据根，则设成 `"$WM_DATA_ROOT"`。请保留归档里的 rollout、TLS 物理 SceneAsset 及其原始裁剪点云工件，回放会依照 rollout 记录的工件 ID 查找并核对米制坐标。

```bash
acceptance_root="$WM_DATA_ROOT/data_acceptance"  # 如归档另存，换为实际解压根目录
rollout="$acceptance_root/02_runs/0002"
test -f "$rollout/manifest.json"

python -m wf.integrations.gsplat.run \
  --capture-run "$side" --rollout-run "$rollout" \
  --gpu 1 --run-id gsplat_0001 --resume
```

也可用 `--rollout-dir <01_artifacts/episodes/sim_raw/工件目录>` 直接指定工件。暂时只训练时省略 rollout 参数，随后用同一个 run ID 加 rollout 参数与 `--resume`，会复用已完成的准备和训练。`--resume` 的粒度是已完成的阶段，训练中途退出时会重训该组。

`undist-clouds-image-synced.zip` 为雷达坐标系（`cloud_frame: lidar`），预处理会先通过官方 `T_base_lidar`（绕 Z 轴 180° + Z 平移 0.124 m）转到 `base` 系后，再以 `gt-tum.txt` 的线性/SLERP 连续插值位姿投影，并对 `0.5–20 m` 深度做夹逼防穿透过滤（体素 `0.04 m`，上限 30 万种子）。正式配方每组 30,000 步、全分辨率（`resolution_scale: 1.0`）、MCMC 高斯上限 250 万、`antialiased` + 白色天空背景 + 每帧零均值曝光补偿，第 22,500 步停止增点与位置噪声注入。B 组在视差空间（`1/z`）监督 `<=15 m` 深度（初始权重 `0.02`，第 `500–22,500` 步余弦退火归零）。两组固定种子和视角划分。默认评估 LPIPS，首次使用会下载 AlexNet 权重。离线服务器可预先运行下面的命令，或用 `--skip-lpips` 运行只含 PSNR/SSIM 的评估。

```bash
conda run -n gsplat python -c 'import lpips; lpips.LPIPS(net="alex")'
```

默认回放前视和第三人称，同时输出纯原始背景合成视频 `sync_demo.mp4` 和可选的实拍石板地面融合视频 `sync_demo_textured.mp4`（可用 `--no-ground-texture` 关闭后者）。若要额外回放四向相机，添加 `--cameras cam_front cam_back cam_left cam_right third_person`。留出图与深度/遮挡指标始终取自纯原始 3DGS 背景。

## 5. 找输出与核对 A/B

```text
$WM_DATA_ROOT/02_runs/gsplat_0001/
├── manifest.json                          # 每步输出的绝对路径
├── recipe_snapshot.yaml                   # 本次实际使用的配方与输入
├── logs/train_a.log、train_b.log             # GPU worker 日志（含 rgb/depth/w_d 拆分）
└── report/
    ├── ab_summary.json                    # A、B 的留出图和回放汇总
    └── demos/replay_a/ 或 replay_b/
        ├── replay_report.json
        └── ep_00000/
            ├── sync_demo.mp4              # 纯原始 3DGS 左右栏（第三人称合成 + 前视）
            ├── sync_demo_textured.mp4     # 3DGS 建筑 + 实拍地面图集融合双栏成片
            ├── *_background.mp4           # 原始背景 RGB
            ├── third_person_composited.mp4
            ├── background_depth.h5        # 按相机存轴向深度与 alpha（传 Drive 请排除）
            ├── frames.jsonl               # 逐帧 TLS 深度、覆盖、近地缺测和遮挡
            └── summary.json
```

`manifest.json` 的 `prepare.outputs.raw_capture` 指向点云种子、逐帧深度和投影诊断。`train_a/train_b.outputs.scene_asset` 下的 `visual/checkpoint.npz` 供回放，`visual/splat.ply` 供可视化，`training_report.json` 记录留出图和显存。

先在 `ab_summary.json` 比较两组 2–8 m 绝对深度 P90 与有效覆盖，再比较近地缺测率和 TLS 参考上的机器人遮挡差异。P90 总表用 1 cm 直方图区间统计，逐帧 JSONL 保留直接算出的 P90。近地缺测率对应 TLS 有回波且靠近碰撞高度面的像素。视频中优先复查约 7.32 秒的贴地画面和 14.7 秒的窗墙边缘。
