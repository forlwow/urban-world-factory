# 间歇可用单张 RTX 4090 服务器运维手册

针对实验室两台双卡 RTX 4090（24GB/卡）**非独占、间歇可用、常规只抢单卡**的使用场景，遵循以下规范可彻底杜绝 OOM 和断线重跑问题。

---

## 一、单张 RTX 4090（24GB）显存账本

| 模块 | 单卡 4090 是否可跑 | 预期显存峰值 | 单卡安全配置建议 |
| :--- | :---: | :---: | :--- |
| `deeprobotics_s10`（Isaac Lab 2.3.2 录制） | ✅ | 8–16 GB | `num_envs=1~4`，相机分辨率 `640×480` |
| `deeprobotics_s10`（从头训轮足步态） | ✅ | 8–14 GB | `--num_envs=1024`（纯状态无相机） |
| `gs2d` / `pgsr`（静态校园微地形） | ✅ | 10–18 GB | 高斯点上限 `1.5M`，单场景 20–40 min |
| `omnire`（动态街景对照） | ✅ | 14–22 GB | 单片段严格限制在 `50–100` 帧 |
| `nvidia_fixer`（单步视角修复） | ✅ | **~4.6 GB** | `batch_size=4~8`，极轻量 |
| `qwen_vl`（Qwen2.5-VL-7B 核验） | ✅ | 10–18 GB | **必须离线批处理模式**，严禁常驻服务占卡 |
| `Cosmos-Predict2`（极端天气视频） | ❌ 单卡原版爆显存 | 32.5+ GB | 首期砍掉；后期需双卡 4090 切分或云端 API |

---

## 二、单卡串行断点接力标准用法

1. **查看空卡并指定单卡启动**：
   ```bash
   nvidia-smi
   export WM_DATA_ROOT=/data/urban-world-factory
   wf run recipes/full_verifiable.yaml --gpu 0 --run-id 20261212_W05_campus --resume
   ```
2. **显存自动清零原理**：调度器 `wf.core.runner` 对每个 GPU 步骤启动独立子进程并传入 `CUDA_VISIBLE_DEVICES=0`，该步骤结束后子进程退出，OS/驱动立即回收全部 24GB 显存，随后再启动下一步。
3. **中途掉卡或切换另一台 4090 续跑**：
   - 将工件库和当次实验记录安全增量同步到另一台服务器（只增不覆盖，安全无冲突）：
     ```bash
     rsync -av --ignore-existing serverA:/data/urban-world-factory/01_artifacts/ /data/urban-world-factory/01_artifacts/
     rsync -av serverA:/data/urban-world-factory/02_runs/20261212_W05_campus/ /data/urban-world-factory/02_runs/20261212_W05_campus/
     ```
   - 在新机器拉取同版本代码后，执行完全相同的 `--run-id ... --resume` 命令，已完成步骤自动缓存命中秒过，从断点无缝继续。

## 三、四向回放与侧向照片 A/B

在仓库根目录进入已有的 `world` 环境，使用原运行的数据盘。已有 run 需要保留 2DGS 模型、标定照片、TLS 数据和 `export_fg_depth: true` 导出的轨迹。

```bash
source scripts/env_workspace.sh
baseline_run="$WM_DATA_ROOT/02_runs/W03_keble04_demo_v5"
python -m wf.integrations.gs2d.replay "$baseline_run" --gpu 1 --four-views \
  --ground-texture --ground-detail-m 0.05 --time 1.5 --time 4.68
```

默认按指定时刻输出对照图和 `frames.jsonl`。每张关键帧图从左到右是原始 2DGS、TLS 参考、修复结果。报告里的 `tls_scan_depth` 按各机位有点云支持的射线统计，可随 `tls_rays` 一起核对。加 `--video` 会输出四宫格视频，上排前、后，下排左、右。去掉 `--four-views` 可生成原来的第三人称和机载前视。

在同一轨迹上验证侧向观测时，先更新固定留出划分所需的 2DGS 补丁，再训练候选模型。程序从原 run 的配方读取参数，并按标定姿态估算哪些未选照片能覆盖路线两侧。实际选中的数量和文件记在 `report/diagnostics/view_split.json`。

```bash
python scripts/setup_third_party.py gs2d
python -m wf.integrations.gs2d.view_ab "$baseline_run" \
  --gpu 1 --extra-views 120 --run-id W03_keble04_side_ab
python -m wf.integrations.gs2d.replay "$baseline_run" \
  --gpu 1 --four-views --time 1.5 --time 4.68 \
  --visual-run "$WM_DATA_ROOT/02_runs/W03_keble04_side_ab"
```

训练沿用基线的留出图、初始点云和 TLS 地形。候选回放会检查场景 ID 和米制坐标系，并复用基线的逐帧内外参。比较原始重建时使用关键帧对照图的第一栏。照片范围可用 `--view-range-m` 调整，`--extra-views` 是增量上限。

换场景时，在配方中设置 `scene_id`、相机图像和标定目录 `source_dir` / `nvs_dir`、`tls_pcd_path` 和路线范围。相机位姿和点云需要处在同一米制坐标系。新场景先生成自己的模型和轨迹，再传入对应的 run。更大区域可以配置 `walkway_start_frac`、`walkway_length_m`、`gs_courtyard_radius_m` 和 `max_gs_frames`。单卡处理长路线时按重叠 ROI 分开重建和回放，纹理图集和碰撞高度场分别按局部范围生成。

## 四、Keble 04 视觉 TLS 与闭环轨迹复验

用已有的 20 秒 v5 轨迹检查覆盖。报告按相机、帧和区域列出原裁剪、扩大深度上限及宽范围点云的有效射线数。实拍覆盖统计使用 TLS 深度存在的抽样射线，并通过照片投影和点云遮挡检查。用 `--regions` 传入具名的归一化 `[x0,y0,x1,y1]` 矩形，可单独圈定屋顶、草边或窗脚。

```bash
source scripts/env_workspace.sh
baseline_run="$WM_DATA_ROOT/02_runs/W03_keble04_demo_v5"
candidate_run="$WM_DATA_ROOT/02_runs/W03_keble04_side_ab"
tls_pcd="$WM_DATA_ROOT/01_artifacts/raw_captures/oxford_spires_keble_04_source/gt_cloud_merged.pcd"
audit="$baseline_run/report/diagnostics"

python -m wf.integrations.gs2d.coverage "$baseline_run" \
  --visual-run "$candidate_run" --tls-pcd "$tls_pcd" --output "$audit/visual_coverage.json"
python -m wf.integrations.gs2d.replay "$baseline_run" --depth-audit-only \
  --time 13.26 --output "$audit/front_depth_audit"
```

确认宽范围 TLS 覆盖后，先用固定的侧向照片和留出集测试扩展后的视觉深度。将 `--margin-m` 和 `--max-depth-m` 设为覆盖检查选出的值。以下命令采用覆盖检查的默认值。

```bash
python -m wf.integrations.gs2d.tls_ab "$candidate_run" --gpu 1 \
  --wide-tls-pcd "$tls_pcd" --margin-m 30 --max-depth-m 40 \
  --run-id W03_keble04_wide_tls

wide_run="$WM_DATA_ROOT/02_runs/W03_keble04_wide_tls"
python -m wf.integrations.gs2d.replay "$baseline_run" --gpu 1 --four-views --video \
  --visual-run "$wide_run" --audit-tls-points "$wide_run/inputs/visual_tls_points.npy" \
  --audit-max-depth-m 40 --ground-texture --ground-detail-m 0.05 --ground-soft-detail \
  --time 1.5 --time 4.68 --time 7.98 --time 11.52 --time 16.98
```

用同一份点云和相同时刻回放基准模型，可比较两份报告里的 `wide_tls_scan_depth`。关闭和开启 `--ground-soft-detail` 各回放一次，用第三栏评估近地颜色融合。重建实验可用新 run ID 单独附加 `--include-side-photo-depth` 或 `--onboard-run "$baseline_run"`，后者从采样中排除审计时刻附近的机位。带 `--prepare-only` 可先生成并验证配方。

```bash
wf run recipes/w3_oxford_keble_demo.yaml --gpu 1 \
  --run-id W03_keble04_demo_closed_loop --resume
```

闭环轨迹按实际航向进入倒退。检查该 run 的 QA 与 `report/diagnostics/ep_00000_contacts.json`，核对轮地、机身及障碍物接触。动作完成度与阶段切换记录在同目录的 `ep_00000_motion.json`。


## 五、复用闭环轨迹重导带实拍地面的主视频

已跑完的闭环轨迹可直接重导。已有 gs2d 环境如缺 MuJoCo，需要先在该环境补装。启动回放的 Python 环境也需要 MuJoCo。原盘需要保留闭环 H5、第三人称前景视频、TLS 工件和候选模型的照片。

```bash
source scripts/env_workspace.sh
closed="$WM_DATA_ROOT/02_runs/W03_keble04_demo_closed_loop"
side="$WM_DATA_ROOT/02_runs/W03_keble04_side_ab"
conda run -n "${GS2D_CONDA_ENV:-gs2d}" python -c 'import mujoco' \
  || conda run -n "${GS2D_CONDA_ENV:-gs2d}" python -m pip install mujoco

python -m wf.integrations.gs2d.replay "$closed" --gpu 1 --visual-run "$side" \
  --ground-texture --ground-photo-weight 1 --video --publish-sync-demo \
  --output "$closed/report/diagnostics/side_ab_textured_sync"
```

检查 `report/demos/ep_00000_gs2d_sync_demo.mp4` 及同目录的 `gs2d_sync_demo_manifest.json`。回放目录保留补洞、晚命中和颜色融合的逐帧计数。若需多次对照，为每次回放传入新的 `--output`。对新配方运行，Keble 默认将实拍地面直接导入主视频。直接 resume 已有的闭环 run 会使用原有视觉工件，以上命令可指定 `side_ab`。

接下来按同一条闭环轨迹训练并核对四向视角。先只开 15–40 m 远距项，再单独增加录制机位或测试其它远距开关。两次训练使用相同照片和留出集，近距监督只用原扫描。

```bash
pcd="$WM_DATA_ROOT/01_artifacts/raw_captures/oxford_spires_keble_04_source/gt_cloud_merged.pcd"
for run in W03_keble04_wide_tls_split W03_keble04_wide_tls_split_onboard; do
  extra=()
  if [[ "$run" == *_onboard ]]; then
    extra=(--onboard-run "$closed")
  fi
  python -m wf.integrations.gs2d.tls_ab "$side" --gpu 1 \
    --wide-tls-pcd "$pcd" --margin-m 30 --max-depth-m 40 --far-weight 0.05 \
    --run-id "$run" "${extra[@]}"
done

wide="$WM_DATA_ROOT/02_runs/W03_keble04_wide_tls_split"
onboard="$WM_DATA_ROOT/02_runs/W03_keble04_wide_tls_split_onboard"
for model in "$side" "$wide" "$onboard"; do
  python -m wf.integrations.gs2d.replay "$closed" --gpu 1 --four-views \
    --visual-run "$model" --audit-tls-points "$wide/inputs/visual_tls_points.npy" \
    --ground-texture --ground-photo-weight 1 \
    --output "$closed/report/diagnostics/${model##*/}_four_views"
done
```

默认四向关键帧与录制机位的训练留出相同。比较 `wide_tls_scan_depth.depth_ranges` 的有效射线、P95 和提前超过 10 cm 的比例，尤其是转身段。基准和候选共用一份 TLS 投影。需要完整四宫格视频时加 `--video`。每个新 run 可独立设置 `--far-loss relative`、`--far-occlusion-filter` 或 `--shuffle-route-views`。物理参考与录制深度的差异可用 `replay "$closed" --depth-audit-only --time 15.18` 单独复查。

## 六、Keble 左右图像边缘模糊对照

`--rgb-edge-mask-fraction 0.10` 在 RGB 训练损失中从左右各排除 10% 宽度。L1 和 SSIM 使用中央 80%，TLS 深度监督和几何损失仍按原有配置计算。两条训练共用照片划分、相机内参和 TLS 配置，渲染和留出评估使用完整画幅。边缘近物也会减少 RGB 监督，优先检查墙脚和侧向可见性。

更新代码后先应用 2DGS 训练补丁，再训练一组全画幅控制和一组边缘屏蔽候选。

```bash
source scripts/env_workspace.sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python scripts/setup_third_party.py gs2d
side="$WM_DATA_ROOT/02_runs/W03_keble04_side_ab"
for mask in 0.00 0.10; do
  python -m wf.integrations.gs2d.tls_ab "$side" --gpu 1 \
    --rgb-edge-mask-fraction "$mask" --run-id "W03_keble04_rgb_edge_${mask/./}"
done
```

训练结果在 `$WM_DATA_ROOT/02_runs/W03_keble04_rgb_edge_000` 和 `$WM_DATA_ROOT/02_runs/W03_keble04_rgb_edge_010`。用两次训练作为 `yaw_audit --visual-run` 输入，在闭环的同一相机位姿和相同 TLS 投影上复查远处轮廓和边缘近物。
