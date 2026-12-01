"""Install the Decode-only original-weight release hooks on SDL304 vLLM sources."""

import argparse
from importlib.metadata import distribution
from pathlib import Path


def replace(path, old, new):
    source = path.read_text()
    if source.count(old) != 1:
        raise RuntimeError(f"Expected one release hook anchor in {path}: {old!r}")
    updated = source.replace(old, new)
    compile(updated, str(path), "exec")
    path.write_text(updated)


def install_guards(root):
    mono = root / "models/deepseek_v41/amd/mono_decode.py"
    replace(mono, '''    @staticmethod
    def _skip(why: str) -> None:
        logger.debug_once("DSv4.1 mono decode skipped a step: %s", why)
''', '''    def _skip(self, why: str) -> None:
        if getattr(self, "originals_released", False):
            raise RuntimeError(f"Mono-only decode refused fallback: {why}")
        logger.debug_once("DSv4.1 mono decode skipped a step: %s", why)
''')
    model = root / "models/deepseek_v41/amd/model.py"
    replace(model, '''            if out is not None:
                return out
        # Layer 0's attention seam''', '''            if out is not None:
                return out
            if getattr(self.mono, "originals_released", False):
                raise RuntimeError("Mono-only decoder layer did not execute Mono")
        # Layer 0's attention seam''')
    replace(model, "        # The replay batch rules out Engram and sequence parallel here.", '''        if getattr(self.mono, "originals_released", False):
            raise RuntimeError("Mono-only decode refused conventional KV replay")
        # The replay batch rules out Engram and sequence parallel here.''')


def install_startup_release(root):
    runner = root / "v1/worker/gpu/model_runner.py"
    replace(runner, "        time_after_load = time.perf_counter()\n\n", '''        time_after_load = time.perf_counter()
        self._mono_load_seconds = time_after_load - time_before_load

''')

    worker = root / "v1/worker/gpu_worker.py"
    replace(worker, "        if kv_cache_memory_bytes := self.cache_config.kv_cache_memory_bytes:\n", '''        if (
            not self.use_v2_model_runner
            or self.scheduler_config.max_num_seqs > 96
            or self.vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY
            or self.cache_config.kv_cache_memory_bytes is not None
            or self.vllm_config.speculative_config is not None
        ):
            raise RuntimeError("Unsupported startup configuration for Mono-only release")

        if kv_cache_memory_bytes := self.cache_config.kv_cache_memory_bytes:
''')
    replace(worker, "        self.total_consumed = profile_result.total_consumed\n", '''        from mono_release import release_model_originals

        # Retain the native startup profile's activation headroom. It used a
        # mixed/prefill dummy pass with the conventional weights still loaded.
        # Refresh persistent usage after releasing the originals and before KV allocation.
        pre_release_weights = int(self.model_runner.model_memory_usage)
        self._mono_release = release_model_originals(self.model_runner.get_model(), label="startup")
        released_allocation = self._mono_release["allocated_drop_bytes"]
        self.model_runner.model_memory_usage = pre_release_weights - released_allocation
        profile_result.weights_memory = self.model_runner.model_memory_usage
        profile_result.after_profile.measure()
        profile_result.total_consumed = (
            profile_result.before_create.free_memory - profile_result.after_profile.free_memory
        )
        profile_result.non_torch_increase = (
            profile_result.after_profile.non_torch_memory - profile_result.before_create.non_torch_memory
        )
        profile_result.non_kv_cache_memory = (
            profile_result.total_consumed + profile_result.transient_peak_headroom
        )
        free_gpu_memory = profile_result.after_profile.free_memory
        logger.info(
            "Mono post-release model loading took %s GiB memory and %.6f seconds "
            "(checkpoint load and release; startup profiling time excluded)",
            format_gib(self.model_runner.model_memory_usage),
            self.model_runner._mono_load_seconds + self._mono_release["release_seconds"],
        )
        logger.info(
            "MONO_MEMORY post_release_model_bytes=%d release_seconds=%.9f",
            self.model_runner.model_memory_usage, self._mono_release["release_seconds"],
        )
        self.total_consumed = profile_result.total_consumed
''')
    replace(worker, "        kernel_warmup(self)\n", """        kernel_warmup(self, process_local_only=hasattr(self, "_mono_release"))
""")
    replace(worker, "        for size in sorted(warmup_sizes, reverse=True):\n", '''        if hasattr(self, "_mono_release"):
            warmup_sizes = []
        for size in sorted(warmup_sizes, reverse=True):
''')
    replace(worker, "            if self.vllm_config.kernel_config.enable_jit_warmup:\n", '''            if self.vllm_config.kernel_config.enable_jit_warmup and not hasattr(self, "_mono_release"):
''')
    replace(worker, '''        with set_current_vllm_config(self.vllm_config):
            self.model_runner.reload_weights(*args, **kwargs)
''', '''        if hasattr(self, "_mono_release"):
            raise RuntimeError("Mono-only release requires a restart to reload weights")
        with set_current_vllm_config(self.vllm_config):
            self.model_runner.reload_weights(*args, **kwargs)
''')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guards-only", action="store_true")
    parser.add_argument("--target", type=Path)
    args = parser.parse_args()
    root = args.target or Path(distribution("vllm").locate_file("vllm"))
    install_guards(root)
    if not args.guards_only:
        install_startup_release(root)
