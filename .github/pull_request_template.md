## 变更摘要

<!-- 简述本 PR 做了什么（新增了哪个插件 / 修改了哪份配方 / 修复了什么问题） -->

## 变更类型
- [ ] `core/` 微内核或数据契约调整
- [ ] `native/` 自研算法或评测模块
- [ ] `integrations/<lib>/` 第三方库接入或扩展
- [ ] `third_party/` 版本锁或 `.patch` 补丁更新
- [ ] `recipes/` / `configs/` 实验配方或配置更新
- [ ] `docs/` 文档或周报记录更新

## 合并前自检清单（必须遵守 `docs/CONVENTIONS.md`）
- [ ] 未提交任何大体积数据、3D 资产、视频、模型权重或 `third_party/repos/` 源码
- [ ] 新增/修改第三方库适配严格遵守「一库一舱」且保持 `op.py`（纯 CPU）与 `worker.py`（隔离环境）分离
- [ ] 如改动了第三方库源码，已通过 `scripts/snapshot_patch.py` 生成 `.patch` 或更新 `third_party/manifest.yaml`
- [ ] 本地已通过 `ruff check src tests scripts`、`pytest` 及相关 `wf validate <recipe>` 检查
- [ ] 单卡显存预算（≤ 24GB RTX 4090）已核实且子进程退出后完整释放显存
