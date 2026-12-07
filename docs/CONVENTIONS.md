# 仓库工程硬约定（CONVENTIONS）

本文件是 `urban-world-factory` 仓库的**最高工程规范**。所有代码提交、插件接入、第三方库修改和实验产出均须严格遵守，以保证项目在多人协作、跨服务器切换和长期迭代中始终保持清晰、可复现、不混杂。

---

## 一、四条不可违背的防乱铁律

1. **铁律 1：代码与大文件物理隔离（严禁大文件进 Git）**
   - Git 仅存放源码、YAML 配置、补丁、脚本、文档与极小单测样例。
   - 所有原始采集包（`.mcap`/`.bag`）、3D 资产（`.ply`/`.obj`/`.usd`）、轨迹数据（`.h5`/`.mp4`）和模型权重（`.onnx`/`.pt`/`.safetensors`）一律放在服务器数据盘 `$WM_DATA_ROOT` 下（详见 [DATA_CONTRACT.md](DATA_CONTRACT.md)）。
   - PR 合并前运行 `bash scripts/check_local.sh`，检查 `git ls-files` 中是否包含禁止提交的文件。

2. **铁律 2：自研核心与第三方库物理隔离（「一库一舱」）**
   - `src/wf/core/`：纯 CPU 微内核，**严禁导入或提及任何第三方算法库**。
   - `src/wf/native/`：纯自研核心算法（物理规则、Pearl 因果几何、FVScore 编译器、横向评测），只允许依赖 `pyproject.toml` 中的轻量化核心包。
   - `src/wf/integrations/<lib_name>/`：**每个第三方库独占一个同名目录**，并与另外三处严格同名对齐：
     - 集成代码：`src/wf/integrations/<lib_name>/`
     - 源码版本锁与补丁：`third_party/manifest.yaml` + `third_party/patches/<lib_name>/`
     - 隔离运行环境：`envs/<lib_name>/`（或 `envs/README.md` 注册的环境名）
     - 默认超参配置：`configs/integrations/`
   - **删除或弃用某个第三方库时**，只需删除对应同名目录和 manifest 条目，不留任何残留代码。

3. **铁律 3：`op.py`（纯 CPU 外壳）与 `worker.py`（隔离 GPU 进程）严格分离**
   - 每个 `src/wf/integrations/<lib_name>/` 下固定包含：
     - `op.py`：继承 `SubprocessIntegrationOperator`，只声明 `OperatorSpec(name, stage, env_name, consumes, produces, max_vram_gb, is_integrated)`。**严禁在 `op.py` 顶部 `import torch / isaaclab / gsplat / vllm` 等重依赖**！保证 `wf list-ops`、`wf validate` 在任意无 GPU 电脑上 100% 可执行。
     - `worker.py`：实际在隔离环境 `envs/<lib_name>` 中通过子进程运行，负责 `import` 第三方库、读写标准工件，执行完毕立刻退出以 **100% 释放单张 4090 显存**。
     - `ext/`（可选）：外部无侵入继承/扩展代码（如继承 `rl_training` 配置类）。

4. **铁律 4：配置与配方驱动实验，禁止改源码跑临时实验**
   - 插入层、删除层、换库测试、跨层库对比一律通过新增或修改 `recipes/*.yaml` 完成；
   - 机器人外参、场景摩擦、单卡显存安全参数一律写在 `configs/*.yaml`；
   - 严禁把临时绝对路径（如 `/home/zhangsan/test/`）硬编码进 `src/`。

---

## 二、修改第三方库源码的三档管理规范

| 档位 | 适用情形 | 强制操作流程 |
| :---: | :--- | :--- |
| **第 1 档（优先）** | 仅需追加传感器、自定义场景/奖励、调整推理包装 | **绝不改第三方源码**。在 `src/wf/integrations/<lib>/ext/` 中通过继承或外部注入实现。 |
| **第 2 档（小改）** | 修复编译/CUDA Bug、新增导出钩子（改动约 10–500 行） | 1. 在 `third_party/manifest.yaml` 锁定官方精确 commit；<br>2. 在 `third_party/repos/<lib>/` 改完测通后，运行 `python scripts/snapshot_patch.py <lib> <label>` 生成 `.patch`；<br>3. 只将 `.patch` 提交进 Git；换服务器时跑 `python scripts/setup_third_party.py <lib>` 自动还原。 |
| **第 3 档（深度魔改）** | 改写网络核心结构、持续迭代改动上千行 | 在 GitHub Fork 原仓至个人/课题组名下并建独立分支，将 `third_party/manifest.yaml` 中该库的 `url` 与 `ref` 指向自己的 Fork。 |

---

## 三、算子命名与跨层库约定

- **原子算子命名**：`<integration_or_native>.<verb>`，例如：
  - `gs2d.reconstruct`、`pgsr.reconstruct`（同层选优必须输出同构的 `SceneAsset`）
  - `deeprobotics_s10.isaac_rollout`、`deeprobotics_s10.mujoco_rollout`
  - `nvidia_fixer.repair`、`native.augment.pearl_cf`（增强层必须输入输出同类型 `RolloutEpisode -> RolloutEpisode`，以保证删层零破坏）
- **不好分层的跨层/端到端库**：
  - 绝不强拆！在 `src/wf/integrations/<lib>/op.py` 中将 `stage="integrated"`、`is_integrated=True`，并如实声明跨越多个阶段的 `consumes` 与 `produces`（如 `omnire.end_to_end` 声明 `RawCapture -> [SceneAsset, RolloutEpisode]`）。

---

## 四、Git 分支保护、提交与 PR 合并规范

1. **`main` 分支保护原则**：
   - **禁止删除 `main` 分支**；
   - **禁止强制推送（`git push --force`）到 `main`**；
   - **禁止直接向 `main` 推送提交，所有变更必须通过 Feature Branch + Pull Request 合并**。
   - 合并前在目标提交上执行本地检查，并在 PR 中记录结果。首次使用时安装开发依赖。
     ```bash
     python -m pip install -e '.[dev]'
     bash scripts/check_local.sh
     ```
     脚本运行 `ruff`、跟踪文件检查、`pytest`、配方校验与 CPU 冒烟测试。真实 S10 MuJoCo 回归所需的模型和权重通过 `S10_MJCF_XML` 与 `S10_POLICY_ONNX` 指定，缺少依赖或资产时，`pytest` 会列出跳过项。
2. **分支命名**：
   - 新功能/新插件：`feat/<topic>`（例：`feat/s10-isaac-rollout`、`feat/gs2d-mesh-export`）
   - Bug 修复：`fix/<topic>`
   - 文档/周报：`docs/<topic>`
   - 实验配方调整：`exp/<topic>`
3. **本地防护钩子（强烈建议每台 4090 服务器克隆后立即执行）**：
   ```bash
   bash scripts/install_git_hooks.sh
   ```
   可在本地 `git push` 阶段提前拦截误删或直推 `main`。
4. **提交信息格式**：采用简明 Conventional Commits（`feat:` / `fix:` / `docs:` / `refactor:` / `test:` / `chore:`）。
