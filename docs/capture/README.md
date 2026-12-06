# 真机采集与传感器对齐方向（Real-Robot Capture & Hardware Track）

> **目标载体**：云深处 DEEP Robotics Lynx S10 Pro（16-DoF 轮足，四向广角相机 + 前后双多线 LiDAR + IMU，ROS 2 Jazzy）。  
> **数据流定位**：负责把真机传感器原始录包（MCAP/bag）与标定文件转化为标准 `RawCapture` 工件，同时向上游提供给 **渲染线（3DGS + LiDAR）** 与 **物理线（通用点云碰撞地形 + SysID 标定）**。

---

## 文档清单

| 文档 | 内容说明 |
| :--- | :--- |
| [S10_CAPTURE_SOP.md](S10_CAPTURE_SOP.md) | 校园 10 分钟实采检查清单、双步态切换安全规范、路线要求与手机兜底方案 |
| [`../physics/S10_CALIBRATION_AND_SYSID.md`](../physics/S10_CALIBRATION_AND_SYSID.md) | 2 分钟物理标定录包协议、四目相机内/外参导出与真机 SysID 对齐流程 |

---

## 关键配置文件

- 机器人传感器外参、关节与 ROS 2 话题映射：[`../../configs/robots/lynx_s10.yaml`](../../configs/robots/lynx_s10.yaml)
- 工件落盘目录规范（严禁原始录包进 Git）：[`../DATA_CONTRACT.md`](../DATA_CONTRACT.md)
