import asyncio
import logging
from orchestrator_core.orchestrator import AsyncBenchmarkOrchestrator
from orchestrator_core.event_bus import Event

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def main():
    # Эмуляция конфигурации
    volumes = {
        "/home/user/data": "/workspace/data",
    }
    gpu_ids = [0, 1]  # Два GPU для проверки параллелизма
    
    orchestrator = AsyncBenchmarkOrchestrator(volumes, gpu_ids)
    
    # Подписка на события для мониторинга
    def on_event(event: Event):
        logger.info(f"EVENT: {event.event_type} - {event.data}")
    
    orchestrator.event_bus.subscribe(on_event)

    # Эмуляция добавления задач (BenchmarkRunConfig placeholder)
    class MockConfig:
        def __init__(self, model_name, dataset):
            self.model_name = model_name
            self.dataset = dataset
            self.docker_image = "alpine" # Легкий образ для теста

    orchestrator.add_benchmark_run(MockConfig("ModelA", "Dataset1"))
    orchestrator.add_benchmark_run(MockConfig("ModelB", "Dataset2"))

    logger.info("Starting orchestrator...")
    try:
        await orchestrator.run_until_complete()
    finally:
        await orchestrator.close()
        logger.info("Orchestrator closed.")

if __name__ == "__main__":
    asyncio.run(main())