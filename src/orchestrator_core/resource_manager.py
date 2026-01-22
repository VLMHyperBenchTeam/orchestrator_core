import asyncio
from typing import List, Set, Optional
import logging

logger = logging.getLogger(__name__)

class ResourceManager:
    """
    Управляет доступными ресурсами (GPU) для выполнения задач инференса.
    """

    def __init__(self, gpu_ids: List[int]):
        """
        Инициализирует менеджер ресурсов.

        Args:
            gpu_ids (List[int]): Список ID доступных GPU (например, [0, 1]).
        """
        self.available_gpus: asyncio.Queue[int] = asyncio.Queue()
        for gpu_id in gpu_ids:
            self.available_gpus.put_nowait(gpu_id)
        
        self.total_gpus = len(gpu_ids)
        self.busy_gpus: Set[int] = set()
        self._lock = asyncio.Lock()

    async def acquire_gpu(self) -> int:
        """
        Запрашивает свободный GPU. Ожидает, если все заняты.

        Returns:
            int: ID выделенного GPU.
        """
        gpu_id = await self.available_gpus.get()
        async with self._lock:
            self.busy_gpus.add(gpu_id)
        logger.info(f"GPU {gpu_id} acquired. Busy: {self.busy_gpus}")
        return gpu_id

    async def release_gpu(self, gpu_id: int):
        """
        Освобождает GPU.

        Args:
            gpu_id (int): ID освобождаемого GPU.
        """
        async with self._lock:
            if gpu_id in self.busy_gpus:
                self.busy_gpus.remove(gpu_id)
                await self.available_gpus.put(gpu_id)
                logger.info(f"GPU {gpu_id} released. Busy: {self.busy_gpus}")
            else:
                logger.warning(f"Attempted to release GPU {gpu_id} which was not busy.")

    def get_status(self) -> dict:
        """
        Возвращает текущий статус использования ресурсов.
        """
        return {
            "total_gpus": self.total_gpus,
            "busy_gpus": list(self.busy_gpus),
            "available_count": self.available_gpus.qsize()
        }