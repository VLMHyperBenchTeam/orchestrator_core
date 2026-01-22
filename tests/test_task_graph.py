import pytest
from orchestrator_core.task_graph import TaskGraph, TaskStatus

def test_task_graph_dependencies():
    graph = TaskGraph()
    graph.add_task("task1", "type1", {})
    graph.add_task("task2", "type2", {}, dependencies=["task1"])
    
    # Сначала готова только task1
    ready = graph.get_ready_tasks()
    assert len(ready) == 1
    assert ready[0].task_id == "task1"
    
    # Помечаем task1 как выполненную
    graph.mark_completed("task1")
    
    # Теперь готова task2
    ready = graph.get_ready_tasks()
    assert len(ready) == 1
    assert ready[0].task_id == "task2"
    
    graph.mark_completed("task2")
    assert graph.is_finished()

def test_task_graph_failure():
    graph = TaskGraph()
    graph.add_task("task1", "type1", {})
    graph.mark_failed("task1", "some error")
    
    assert graph.nodes["task1"].status == TaskStatus.FAILED
    assert graph.is_finished()