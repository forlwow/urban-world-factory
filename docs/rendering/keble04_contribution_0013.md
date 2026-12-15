# Keble04 0013 高斯分组消融

使用 0007 原始 A/B checkpoint、原始相机轨迹和独立 TLS，前视、不带贴图。仅读取 0007 manifest 引用的工件。请保留 prepare 的移动深度、训练场景、rollout 和物理场景。只有验收 tar 无法还原这些工件。无需重新训练、重跑物理或更新模型。

在 world 环境、仓库根目录执行。脚本会使用 WF_ENV_CMD_GSPLAT 或已发现的 gsplat 环境。GPU 编号默认为 1。

```bash
bash scripts/keble04_contribution.sh 1 smoke
bash scripts/keble04_contribution.sh 1 audit
```

smoke 使用第 130、207 帧和 surface、large20、faint_wide 三组，跳过移动深度扫描。audit 使用与 0012 相同的 12 帧，包含 15 个独立消融。A/B 依次执行。终端最后一行给出上传路径。结果位于原 0007 目录，后缀分别为 contribution_0013_smoke.tar、contribution_0013.tar。相同参数成功重跑会原子替换同名审计包，失败保留旧包。

## 如何阅读

每次将一组中心的不透明度设为零，其他参数不变。各组可以重叠，效果不可求和。屏蔽整个高度带会移除真实结构，不能直接视为修复。每个模型独立比较自己未屏蔽的基线。

- buried、below、surface、rim、low、middle、high 的分界取相对地形高度 −15、−5、5、15、50、100 cm，区间左闭右开。地形外中心不做高度分类。
- large10、large20、large40 使用最大主轴标准差超过相应厘米数。flat 为切平面均方根尺度超过法向尺度 10 倍。tilted 为长短轴比超过 3 且最短轴与局部法线夹角超过 45°。这五组只检查高度在 [−0.15, 1) m 的中心。
- faint_wide 使用本征不透明度低于 0.05、最大主轴乘最大焦距除以中心相机 Z 超过 20 px 的近似筛选。该代理量随相机变化，未计算精确投影椭圆。removed 统计满足条件的中心，含屏幕外中心。
- mobile_free 要求至少两个不同训练扫描的同像素深度支持，5×5 邻域最近回波也须在中心之后，余量为 0.2 + 0.05 Z 米。任一训练视图同像素表面证据可否决。稀疏回波可能漏判。TLS 地形分组只用于诊断，不得作为训练标签。

summary.json 的 groups 下记录每组 effects。mae_gain_m 为 2–8 m 配对射线上的原始 MAE 减消融 MAE。prefix_drop 为相同有效射线上的提前 Alpha 降幅，沿用 0009 的 1、2、4、8 m 截断。正值代表下降。结合 lost、gained、非地面误差和正常段画面筛选，避免因删掉物体而误判。frames.jsonl 给出分距离统计，P90 为各帧各组单独计算。raw.png 为对照，JPEG 从左到右依次为消融图、深度变化（红近蓝远，1 m 饱和，黄为丢失）、1 m 前缀 Alpha 降幅（越亮下降越多）。

## 复核候选

选定一个组后再跑全程。例如仅对 A 检查 large20，最后一个参数可用 a、b 或 ab。视频左侧原始，右侧消融，检查闪烁、墙脚、路沿和空洞。全程仍输出逐帧指标。

```bash
bash scripts/keble04_contribution.sh 1 full large20 a
```
