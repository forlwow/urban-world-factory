# 隔离运行环境目录（`envs/`）

为彻底避免 `Isaac Sim 5.1`、`2DGS/PGSR`、`NVIDIA Fixer`、`Qwen-VL` 之间的 CUDA / PyTorch 依赖冲突，每个第三方库集成目录 `src/wf/integrations/<lib>/` 对应一个独立隔离环境。

| 环境名 | 对应集成舱 | Python / 核心依赖 | 单张 4090 (24GB) 显存 |
| :--- | :--- | :--- | :---: |
| `core_cpu` | `wf.core` + `wf.native` | Python 3.10–3.12 (`pip install -e ".[dev]"`) | 0 GB（纯 CPU） |
| `deeprobotics_s10` | `integrations/deeprobotics_s10` | Python 3.11 + Isaac Sim 5.1.0 + Isaac Lab 2.3.2 + RSL-RL 5.0.1 (`envs/deeprobotics_s10/setup_4090_env.sh`) | 8–16 GB |
| `deeprobotics_s10_mujoco` | `integrations/deeprobotics_s10` | Python 3.10–3.12 + MuJoCo + ONNX Runtime + EGL (`envs/deeprobotics_s10_mujoco/setup_mujoco_env.sh`) | 0 GB（纯 CPU/EGL） |
| `gs2d` | `integrations/gs2d` | Python 3.10 + CUDA 11.8/12.1 + 2DGS rasterizer + GLOMAP | 10–18 GB |
| `gsplat` | `integrations/gsplat` | Python 3.10 + PyTorch 2.4.0/cu124 + gsplat 1.5.3（`envs/gsplat/setup_4090_env.sh`） | 记录训练及回放峰值 |
| `pgsr` | `integrations/pgsr` | Python 3.10 + CUDA 11.8/12.1 + PGSR | 12–18 GB |
| `nvidia_fixer` | `integrations/nvidia_fixer` | Python 3.10/3.11 + Diffusers + `nv-tlabs/Fixer` | **~4.6 GB** |
| `qwen_vl` | `integrations/qwen_vl` | Python 3.11 + vLLM / Transformers (`Qwen2.5-VL-7B-Instruct` 离线批处理) | 10–18 GB |
| `omnire` | `integrations/omnire` | Python 3.9/3.10 + `gsplat==1.3.0` + `pytorch3d` + `nvdiffrast` + `smplx` | 14–22 GB（限 80 帧片段） |

## 调度器如何定位子环境？

主进程运行在 `core_cpu` 中，通过环境变量 `WF_ENV_CMD_<ENV_NAME>` 指定对应子环境的 Python 启动前缀（支持 Conda、uv 或 Docker）：

```bash
export WF_ENV_CMD_DEEPROBOTICS_S10="conda run --no-capture-output -n isaac_s10 python"
export WF_ENV_CMD_DEEPROBOTICS_S10_MUJOCO="/path/to/.venv_s10_mujoco/bin/python"
export WF_ENV_CMD_GS2D="conda run --no-capture-output -n gs2d python"
export WF_ENV_CMD_NVIDIA_FIXER="conda run --no-capture-output -n fixer python"
export WF_ENV_CMD_QWEN_VL="conda run --no-capture-output -n qwen_vl python"
```
