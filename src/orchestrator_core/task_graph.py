import asyncio
from enum import Enum
from typing import List, Dict, Set, Any, Optional
import logging

logger = logging.getLogger(__name__)

class TaskStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"

class TaskNode:
    """
    Узел в графе задач (DAG).
    """
    def __init__(self, task_id: str, task_type: str, payload: Any, dependencies: Optional[List[str]] = None):
        self.task_id = task_id
        self.task_type = task_type  # e.g., "inference", "eval", "report"
        self.payload = payload
        self.dependencies = set(dependencies or [])
        self.status = TaskStatus.PENDING
        self.result: Any = None
        self.error: Optional[str] = None

class TaskGraph:
    """
    Управляет графом зависимостей задач.
    """
    def __init__(self):
        self.nodes: Dict[str, TaskNode] = {}
        self.dependents: Dict[str, Set[str]] = {}

    def add_task(self, task_id: str, task_type: str, payload: Any, dependencies: Optional[List[str]] = None):
        node = TaskNode(task_id, task_type, payload, dependencies)
        self.nodes[task_id] = node
        
        # Регистрация обратных зависимостей
        for dep in node.dependencies:
            if dep not in self.dependents:
                self.dependents[dep] = set()
            self.dependents[dep].add(task_id)

    def get_ready_tasks(self) -> List[TaskNode]:
        """
        Возвращает список задач, у которых все зависимости выполнены.
        """
        ready = []
        for node in self.nodes.values():
            if node.status == TaskStatus.PENDING:
                # Проверяем, что все зависимости в статусе COMPLETED
                if all(self.nodes[dep].status == TaskStatus.COMPLETED for dep in node.dependencies):
                    ready.append(node)
        return ready

    def mark_completed(self, task_id: str, result: Any = None):
        if task_id in self.nodes:
            self.nodes[task_id].status = TaskStatus.COMPLETED
            self.nodes[task_id].result = result
            logger.info(f"Task {task_id} completed.")

    def mark_failed(self, task_id: str, error: str):
        if task_id in self.nodes:
            self.nodes[task_id].status = TaskStatus.FAILED
            self.nodes[task_id].error = error
            logger.error(f"Task {task_id} failed: {error}")

    def is_finished(self) -> bool:
        """
        Проверяет, завершены ли все задачи (успешно или с ошибкой).
        """
        return all(node.status in [TaskStatus.COMPLETED, TaskStatus.FAILED] for node in self.nodes.values())