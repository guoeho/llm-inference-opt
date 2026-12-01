# 固定 v0.30 镜像的 DSpark 原生 MXFP4 草稿修复

面向 `vllm/vllm-openai:v0.30.0`（image ID `sha256:8a69ffad015f138d7170c4ddc429e230a3bc1c1719f67e14324749df200a4b90`）与 `DeepSeek-V4-Flash-0731-NVFP4` 的轻量加载 hook。仅修复 DSpark 草稿专家的 MXFP4 量化分派（实际后端 `DEEPGEMM_MXFP4`）并核验加载对象，保持主模型 `FLASHINFER_CUTLASS` NVFP4 与前向逻辑不变，不转换权重。

## 运行与校验

- **核心文件**：`sitecustomize.py`、`dspark_native_mxfp4.py`、`manifest.json` 须同目录放置并通过 `PYTHONPATH` 挂载（见 [reproduce.md](../../docs/reproduce.md)）。
- **哈希强校验**：`manifest.json` 锁定原 DSpark loader、V4/V4.1 量化模块与注册表哈希；加载时核对模型 config/index 哈希及全部 2,304 个草稿专家矩阵头，并在末级 worker 输出 `LOCAL_DSPARK_FORMAT_FIX` 与 `LOCAL_DSPARK_LOADED`（核验 3 个 `Mxfp4MoEMethod` 及已初始化 kernel）。切勿在 `python -O` 下绕过断言。
- **离线单测**（在固定镜像内只读挂载本目录运行，无需 GPU）：
  - `test_dispatch.py`：验证 import hook 分派（target NVFP4 不变、draft 走 MXFP4、源哈希变更拒载）。
  - `test_loader_config.py`：验证真实 CUDA 注册表与 EngineArgs / DSpark loader 配置链。
  - `test_loaded_evidence.py`：验证运行时对象观察器的正例与反例（错误类型、缺 kernel、缺层）。
