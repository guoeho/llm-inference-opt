"""Unified stdlib-only startup hook for all three MI325X MoE routes.

Select route via MOE_MODE:
  - strong_a16  : tuned native W4A16 Triton config (BM>=64 override)
  - exact_fp8   : exact MXFP4 -> register E4M3FNUZ Triton kernel
  - packed_int4 : loading-time MXFP4 -> per-channel INT4 CK A8W4 adapter

Usage: add this scripts/ directory to PYTHONPATH before running `vllm serve`.
Compiler helper subprocesses that never import the target module incur zero overhead.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

SCRIPTS_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPTS_DIR.parent / "src"

_MXFP4_LOADER = "vllm.model_executor.layers.quantization.mxfp4"

_MODE_TARGETS = {
    "strong_a16": ("aiter.ops.triton.moe.moe_op_gemm_a16w4",),
    "exact_fp8": ("aiter.ops.triton.moe.moe_op_gemm_a16w4",),
    # Hook both modules so packed_int4 registers cleanly regardless of whether
    # the process imports quant_config first (APIServer) or unpickles
    # DSV41PackedInt4Config first (spawned EngineCore/Worker).
    "packed_int4": ("vllm.models.deepseek_v41.quant_config", "dsv41_packed_int4"),
}


def _fatal() -> None:
    try:
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        sys.stdout.flush()
    finally:
        os._exit(87)


def _install(mode: str, module) -> None:
    if mode == "strong_a16":
        p = str(SRC_DIR / "mi325x_strong_a16")
        if p not in sys.path:
            sys.path.insert(0, p)
        import native_tune_adapter

        native_tune_adapter.install(module)
    elif mode == "exact_fp8":
        p = str(SRC_DIR / "mi325x_exact_fp8")
        if p not in sys.path:
            sys.path.insert(0, p)
        import aiter_fp8_adapter

        if module.__name__ == _MXFP4_LOADER:
            aiter_fp8_adapter.install_scale_release(module)
        else:
            aiter_fp8_adapter.install()
    elif mode == "packed_int4":
        p = str(SRC_DIR / "mi325x_packed_int4")
        if p not in sys.path:
            sys.path.insert(0, p)
        mod = sys.modules.get("dsv41_packed_int4")
        if mod is not None and not hasattr(mod, "register"):
            # Spawned worker unpickled DSV41PackedInt4Config before quant_config:
            # defer register() until dsv41_packed_int4 finishes its own exec_module.
            return
        if mod is None:
            import dsv41_packed_int4 as mod
        mod.register()


class _AfterTargetLoader:
    def __init__(self, loader, mode: str, target_name: str):
        self._loader = loader
        self._mode = mode
        self._target_name = target_name

    def create_module(self, spec):
        try:
            create = getattr(self._loader, "create_module", None)
            return None if create is None else create(spec)
        except BaseException:
            _fatal()

    def exec_module(self, module):
        try:
            self._loader.exec_module(module)
            parent_name, _, child_name = self._target_name.rpartition(".")
            if parent_name and parent_name in sys.modules:
                setattr(sys.modules[parent_name], child_name, module)
            _install(self._mode, module)
        except BaseException:
            _fatal()

    def __getattr__(self, name: str):
        return getattr(self._loader, name)


class _AfterTargetFinder:
    def __init__(self, mode: str, targets: tuple[str, ...]):
        self._mode = mode
        self._targets = set(targets)
        self._resolving: set[str] = set()

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self._targets or fullname in self._resolving:
            return None
        self._resolving.add(fullname)
        try:
            for finder in tuple(sys.meta_path):
                if finder is self:
                    continue
                find = getattr(finder, "find_spec", None)
                if find is None:
                    continue
                spec = find(fullname, path, target)
                if spec is not None:
                    if spec.loader is None or not hasattr(spec.loader, "exec_module"):
                        raise ImportError(f"Target has no exec_module loader: {fullname}")
                    spec.loader = _AfterTargetLoader(spec.loader, self._mode, fullname)
                    return spec
            return None
        except BaseException:
            _fatal()
        finally:
            self._resolving.discard(fullname)


_mode = os.environ.get("MOE_MODE", "").strip()
if _mode:
    if _mode not in _MODE_TARGETS:
        raise SystemExit(f"Unsupported MOE_MODE={_mode!r}; expected one of {tuple(_MODE_TARGETS)}")
    if _mode == "packed_int4":
        # Make dsv41_packed_int4 importable immediately so spawned workers can
        # unpickle DSV41PackedInt4Config before quant_config is imported.
        _int4_dir = str(SRC_DIR / "mi325x_packed_int4")
        if _int4_dir not in sys.path:
            sys.path.insert(0, _int4_dir)
    targets = _MODE_TARGETS[_mode]
    if _mode == "exact_fp8" and os.environ.get("MXFP4_FP8_RELEASE_SCALE") == "1":
        targets += (_MXFP4_LOADER,)
    sys.meta_path.insert(0, _AfterTargetFinder(_mode, targets))
