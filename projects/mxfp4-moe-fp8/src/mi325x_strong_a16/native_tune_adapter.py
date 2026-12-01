"""Process-local native A16 config tuning; no tensor or kernel replacement."""
import hashlib
import inspect
import json
import os
from pathlib import Path


def install(module):
    if getattr(module, "_native_a16_tune_installed", False):
        return
    overrides = {}
    for env, key, legal in (
        ("NATIVE_A16_BLOCK_N", "block_n", (128, 256)),
        ("NATIVE_A16_BLOCK_K", "block_k", (128, 256)),
        ("NATIVE_A16_NUM_WARPS", "num_warps", (4, 8)),
        ("NATIVE_A16_NUM_STAGES", "num_stages", (1,)),
        ("NATIVE_A16_KPACK", "kpack", (1, 2)),
    ):
        value = int(os.environ[env])
        if value not in legal:
            raise ValueError(f"unsupported {env}={value}")
        overrides[key] = value
    original = module.get_kernel_config_triton
    original_entry = module.moe_gemm_a16w4
    identity = {
        "pid": os.getpid(),
        "local_rank": os.environ.get("LOCAL_RANK"),
        "minimum_block_m": 64,
        "overrides": overrides,
        "native_module_sha256": hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
        "original_config_function_sha256": hashlib.sha256(
            inspect.getsource(original).encode()).hexdigest(),
        "adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "native_kernel": "unchanged",
    }
    seen = set()

    def get_config(m, n, k, routing_data):
        base = dict(original(m, n, k, routing_data))
        bm = int(routing_data.block_m)
        if base["block_m"] != bm:
            raise RuntimeError("native config changed routing block_m")
        if bm < 64:
            return base
        effective = dict(base)
        effective.update(overrides)
        key = (bm, int(n), int(k))
        if key not in seen:
            record = dict(identity, m=int(m), n=int(n), k=int(k), block_m=bm,
                          original=base, effective=effective)
            print(f"[NATIVE_A16_TUNE] executing block_m={bm} "
                  + json.dumps(record, sort_keys=True), flush=True)
            seen.add(key)
        return effective

    module.get_kernel_config_triton = get_config
    module._native_a16_tune_installed = True
    # A config-only hook must preserve the callable used by the production path.
    if module.moe_gemm_a16w4 is not original_entry:
        raise RuntimeError("native A16 entry point changed during config install")
    print("[NATIVE_A16_TUNE] installed " + json.dumps(identity, sort_keys=True), flush=True)
