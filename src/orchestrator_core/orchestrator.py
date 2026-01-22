import asyncio
import logging
import os
import json
from typing import Any, Dict, List, Optional
import aiodocker
from .resource_manager import ResourceManager
from .task_graph import TaskGraph, TaskNode, TaskStatus
from .event_bus import EventBus, EventType

logger = logging.getLogger(__name__)

class AsyncBenchmarkOrchestrator:
    """
    Асинхронный оркестратор для управления жизненным циклом бенчмарков в Docker.
    """

    def __init__(
        self,
        volumes: Dict[str, str],
        gpu_ids: List[int],
        environment: Optional[Dict[str, str]] = None,
        event_bus: Optional[EventBus] = None
    ):
        self.volumes = volumes
        self.resource_manager = ResourceManager(gpu_ids)
        self.environment = environment or {}
        self.docker = aiodocker.Docker()
        self.task_graph = TaskGraph()
        self.event_bus = event_bus or EventBus()
        self._stop_event = asyncio.Event()

    async def close(self):
        await self.docker.close()

    def add_benchmark_run(self, bench_run_cfg: Any):
        """
        Добавляет одну конфигурацию запуска в граф задач.
        Каждый запуск состоит из Inference -> Eval -> Report.
        """
        run_id = f"{bench_run_cfg.model_name}_{bench_run_cfg.dataset}"
        
        inf_id = f"inf_{run_id}"
        eval_id = f"eval_{run_id}"
        rep_id = f"rep_{run_id}"

        # 1. Inference Task (Requires GPU)
        self.task_graph.add_task(
            inf_id, "inference", 
            payload={"cfg": bench_run_cfg, "use_gpu": True}
        )
        
        # 2. Evaluation Task (CPU only)
        self.task_graph.add_task(
            eval_id, "eval", 
            payload={"cfg": bench_run_cfg, "use_gpu": False},
            dependencies=[inf_id]
        )
        
        # 3. Report Task (CPU only)
        # self.task_graph.add_task(rep_id, "report", ..., dependencies=[eval_id])

    async def run_until_complete(self):
        """
        Основной цикл планировщика.
        """
        while not self.task_graph.is_finished() and not self._stop_event.is_set():
            ready_tasks = self.task_graph.get_ready_tasks()
            
            for task_node in ready_tasks:
                # Помечаем как запущенную, чтобы не брать повторно
                task_node.status = TaskStatus.RUNNING
                asyncio.create_task(self._execute_task_wrapper(task_node))
            
            await asyncio.sleep(1)

    async def _execute_task_wrapper(self, task_node: TaskNode):
        gpu_id = None
        try:
            await self.event_bus.emit(EventType.TASK_STARTED, {"task_id": task_node.task_id, "type": task_node.task_type})
            
            if task_node.payload.get("use_gpu"):
                gpu_id = await self.resource_manager.acquire_gpu()
            
            await self._run_container_task(task_node, gpu_id)
            self.task_graph.mark_completed(task_node.task_id)
            await self.event_bus.emit(EventType.TASK_COMPLETED, {"task_id": task_node.task_id})
        except Exception as e:
            logger.error(f"Error executing task {task_node.task_id}: {e}")
            self.task_graph.mark_failed(task_node.task_id, str(e))
            await self.event_bus.emit(EventType.TASK_FAILED, {"task_id": task_node.task_id, "error": str(e)})
        finally:
            if gpu_id is not None:
                await self.resource_manager.release_gpu(gpu_id)

    async def _run_container_task(self, task_node: TaskNode, gpu_id: Optional[int] = None):
        """
        Запуск Docker-контейнера через aiodocker.
        """
        cfg = task_node.payload["cfg"]
        
        # Подготовка конфигурации контейнера
        image = cfg.docker_image if task_node.task_type == "inference" else "vlm-eval-image" # placeholder
        
        env = self.environment.copy()
        if gpu_id is not None:
            env["NVIDIA_VISIBLE_DEVICES"] = str(gpu_id)
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

        # Формируем команду для запуска бенчмарка (v0.2.0)
        # Мы используем запуск модуля через -m для корректного разрешения импортов
        command = ["python", "-u", "-m", "vlmhyperbench.system_dirs.bench_stages.run_vlm"]
        
        # Передаем имя запуска для RegistryManager внутри контейнера
        env["RUN_NAME"] = getattr(cfg, "name", "default_run")

        container_config = {
            "Image": image,
            "Cmd": command,
            "Env": [f"{k}={v}" for k, v in env.items()],
            "HostConfig": {
                "Binds": [f"{h}:{c}:rw" for h, c in self.volumes.items()],
            }
        }
        
        if gpu_id is not None:
            container_config["HostConfig"]["DeviceRequests"] = [{
                "Driver": "nvidia",
                "Count": -1,
                "Capabilities": [["gpu"]]
            }]

        logger.info(f"Starting container for task {task_node.task_id} (GPU: {gpu_id})")
        container = await self.docker.containers.create(config=container_config, name=task_node.task_id)
        try:
            await container.start()
            
            # Стриминг логов (упрощенно)
            async for line in container.log(stdout=True, stderr=True, follow=True):
                print(f"[{task_node.task_id}] {line.strip()}")
            
            wait_info = await container.wait()
            exit_code = wait_info.get("StatusCode", 0)
            
            if exit_code != 0:
                raise Exception(f"Container exited with code {exit_code}")
                
        finally:
            await container.delete(force=True)