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
