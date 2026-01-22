import pytest
import asyncio
from orchestrator_core.resource_manager import ResourceManager

@pytest.mark.asyncio
async def test_resource_manager_acquire_release():
    manager = ResourceManager(gpu_ids=[0, 1])
    
    # Захватываем первый GPU
    gpu1 = await manager.acquire_gpu()
    assert gpu1 in [0, 1]
    assert manager.get_status()["busy_gpus"] == [gpu1]
    
    # Захватываем второй GPU
    gpu2 = await manager.acquire_gpu()
    assert gpu2 in [0, 1]
    assert gpu1 != gpu2
    assert len(manager.get_status()["busy_gpus"]) == 2
    
    # Освобождаем один
    await manager.release_gpu(gpu1)
    assert gpu1 not in manager.get_status()["busy_gpus"]
    assert manager.get_status()["available_count"] == 1

@pytest.mark.asyncio
async def test_resource_manager_blocking():
    manager = ResourceManager(gpu_ids=[0])
    await manager.acquire_gpu()
    
    # Пытаемся захватить второй GPU с таймаутом, так как он должен заблокироваться
    try:
        await asyncio.wait_for(manager.acquire_gpu(), timeout=0.1)
        pytest.fail("Should have blocked")
    except asyncio.TimeoutError:
        pass
    
    await manager.release_gpu(0)
    # Теперь должно пройти
    gpu = await manager.acquire_gpu()
    assert gpu == 0