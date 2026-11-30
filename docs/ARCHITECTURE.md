# 系统架构设计（ARCHITECTURE）

## 一、设计哲学：工件驱动 DAG，而非写死线性层级

传统的“第 1 层 → 第 2 层 → 第 3 层”硬编码管线在科研项目中极易崩坏——一旦出现**删层、插层、同层多库 A/B 选优、端到端跨层库接入**，就会被迫写大量 `if/else`。

本项目将**流程编排**与**算法实现**彻底解耦：

```text
                ┌───────────────────────────────────────────────────────┐
                │          YAML 配方 (recipes/*.yaml)                   │
                │   自由插层 / 删层 / 同层切换 / 多分支 A-B 对比         │
                └──────────────────────────┬────────────────────────────┘
                                           ▼
                ┌───────────────────────────────────────────────────────┐
                │    wf.core.DAGRunner（纯 CPU 主控进程，单卡串行调度）   │
                │  1. 校验各步 ArtifactKind 类型连线是否自洽              │
                │  2. 检查 manifest.json 哈希缓存（--resume 跳过已完成）  │
                │  3. 逐个拉起隔离环境子进程 -> 跑完退出 100% 释放显存    │
                └──────────────────────────┬────────────────────────────┘
                                           ▼
  ┌─────────────────────────┐    ┌─────────────────────────┐    ┌─────────────────────────┐
  │ 原子插件 (Atomic Ops)    │    │ 可插拔增强层 (Enhance)   │    │ 跨层复合插件 (Integrated) │
  │ gs2d.reconstruct        │    │ nvidia_fixer.repair     │    │ omnire.end_to_end       │
  │ pgsr.reconstruct        │    │ native.augment.pearl_cf │    │ (RawCapture ->          │
  │ deeprobotics_s10.isaac  │    │ (Episode -> Episode)    │    │  SceneAsset + Episode)  │
  └────────────┬────────────┘    └────────────┬────────────┘    └────────────┬────────────┘
               └──────────────────────────────┼──────────────────────────────┘
                                              ▼
                ┌───────────────────────────────────────────────────────┐
                │     $WM_DATA_ROOT 磁盘标准工件（唯一模块通信媒介）      │
                │ RawCapture | SceneAsset | RolloutEpisode | Dataset    │
                └───────────────────────────────────────────────────────┘
```

---

## 二、五大常见科研演进场景如何处理？

1. **删除/跳过一层**：在 YAML 中把对应步骤设为 `enabled: false` 或直接删除该步。只要上下游 `ArtifactKind` 兼容（例如增强层均是 `RolloutEpisode -> RolloutEpisode`），`wf validate` 自动放行。
2. **插入全新一层**：在 `src/wf/native/` 或 `src/wf/integrations/<new_lib>/` 注册一个新算子，并在 YAML 配方里添加一行 `step`，不改任何已有算子源码。
3. **同层多库选优**：如 `recipes/benchmarks/cmp_reconstruct.yaml` 所示，通过 `inputs_from: [ingest]` 让 `gs2d.reconstruct`、`pgsr.reconstruct`、`omnire.end_to_end` 共享同一个输入工件分叉执行，产物落在各自带算法名+哈希的工件目录中互不覆盖，最后用 `wf compare` 自动出表。
4. **不好分层的跨层库**：在 `src/wf/integrations/<lib>/` 注册为 `is_integrated=True`，一次输出多个 `ArtifactKind`（如 `OmniRe` 同时产出 `SceneAsset` 和 `RolloutEpisode`），下游 `nvidia_fixer` 与 `verify` 无需感知其内部实现。
5. **间歇单卡 4090 调度**：不部署常驻 GPU 微服务；每个 GPU 步骤通过 `SubprocessIntegrationOperator` 启动独立子进程并绑定 `CUDA_VISIBLE_DEVICES`，跑完自动退出回收 24GB 显存，并将输出路径写入 `02_runs/<run_id>/manifest.json` 供后续 `--resume` 断点接力。
