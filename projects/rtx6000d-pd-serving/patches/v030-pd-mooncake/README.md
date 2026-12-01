# 固定 v0.30 镜像：PP2 PD 的 Mooncake 代理与观测组件

用于 16 卡 3P1D PP2/DP2 拓扑对照（[topology-pp2-dp2.md](../../docs/topology-pp2-dp2.md)），在 [v030-dspark-mxfp4](../v030-dspark-mxfp4/README.md) 基础上增加 Mooncake 传输计数观测 hook 与 PP2 专用 PD 代理，保持模型前向、权重与 Mooncake 传输算法不变。

## 组件说明

- **观测 hook（`sitecustomize.py`）**：保留原 `clone_and_reset` 语义，记录每批成功传输字节与传输/接收/过期失败计数，并输出零事件心跳及 producer 各 TP×PP rank 的逐请求完成记录，避免把「无日志」误判为零失败。
- **Mooncake 代理（`pd_proxy.py`，基于 aiohttp）**：启动时按 `MOONCAKE_BOOTSTRAP_MAP` 核对全部 P 的 bootstrap `/query` rank 注册；逐请求分配唯一 transfer ID，向 P 发单 token 预填充并转发元数据至 D（支持 P=TP2×PP2、D=TP2×PP2 或 DP2）；拒绝客户端注入传输元数据，无隐式重试或回退。服务端需配置 `VLLM_HOST_IP`、`VLLM_MOONCAKE_BOOTSTRAP_PORT` 与 `MC_GID_INDEX=3`（RoCEv2）。
- **离线单测**（在固定镜像内运行，无需 GPU）：
  - `test_observer.py`：验证字节计数、失败计数、零事件心跳、reset 语义与源码哈希变更拒载。
  - `test_proxy.py`：验证唯一 transfer ID、P→D 元数据转发、缺失 rank / 重复 engine 拦截与客户端元数据拒绝。
