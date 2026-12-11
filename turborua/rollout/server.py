import os

import ray

from turborua.rollout.config import TurboRUARolloutConfig
from turborua.rollout.lmcache import LMCacheVLLMServer
from turborua.rollout.vllm_patches import Fp32Modules
from verl.workers.rollout.replica import RolloutMode, RolloutReplicaRegistry
from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMReplica


class TurboRUAVLLMServer(LMCacheVLLMServer):
    """The vLLM server of TurboRUA's replicas: optional LMCache sidecar (disabled by default), weights kept in fp32,
    and a checked weight sync."""

    # by name: vLLM imports the class in each worker process, and importing its module here would be circular there
    WORKER_EXTENSION = "turborua.rollout.worker_extension.TurboRUAVLLMWorkerExtension"

    def _preprocess_engine_kwargs(self, engine_kwargs: dict) -> None:
        # NCCL's implicit launch ordering (base.yaml sets it for the Ray workers) hangs the replica after a weight
        # sync: its two communicators (TP, weight sync) issue from different threads, so the enforced order differs
        # across ranks
        os.environ["NCCL_LAUNCH_ORDER_IMPLICIT"] = "0"
        super()._preprocess_engine_kwargs(engine_kwargs)
        # the worker processes started below inherit this environment: the weights they keep in fp32
        Fp32Modules.export(self.config.fp32_modules)

    def _get_worker_extension_cls(self) -> str:
        return self.WORKER_EXTENSION

    async def release_kv_cache(self) -> None:
        if self.node_rank == 0 and self.rollout_mode != RolloutMode.COLOCATED:
            # the sender casts every weight to the replicas' dtype except the fp32 modules, which the workers verify
            await self.engine.collective_rpc("check_fp32_modules", args=(self.config.fp32_modules,))
            # with or without sleep mode: the receiver allocates next
            await self.engine.collective_rpc("release_cached_memory")

        await super().release_kv_cache()


class TurboRUAVLLMReplica(vLLMReplica):
    """vLLM's replica whose servers are TurboRUA's."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.server_class = ray.remote(TurboRUAVLLMServer)

    @classmethod
    def require_registered(cls, name: str) -> None:
        """Raise unless rollout.name builds this replica in this process."""
        replica_class = RolloutReplicaRegistry.get(name)
        if replica_class is not cls:
            raise RuntimeError(
                f"rollout.name={name} builds {replica_class.__name__}, not {cls.__name__}: the replicas would run "
                "without TurboRUA's server (rollout.fp32_modules and the checks of a weight sync)"
            )


# verl plugin registration on import (VERL_USE_EXTERNAL_MODULES=turborua.rollout.server, forwarded to the Ray actors
# through ray_kwargs.ray_init.runtime_env.env_vars): rollout.name=vllm builds TurboRUA's replicas
RolloutReplicaRegistry.register(TurboRUARolloutConfig.VLLM_NAME, lambda: TurboRUAVLLMReplica)
