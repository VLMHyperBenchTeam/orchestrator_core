import asyncio
import json
import logging
import time
from enum import Enum
from typing import Any, Dict, Optional, Callable, List

logger = logging.getLogger(__name__)

class EventType(Enum):
    TASK_STARTED = "task_started"
    TASK_PROGRESS = "task_progress"
    TASK_COMPLETED = "task_completed"
    TASK_FAILED = "task_failed"
    SYSTEM_LOG = "system_log"

class Event:
    def __init__(self, event_type: EventType, data: Dict[str, Any]):
        self.event_type = event_type
        self.data = data
        self.timestamp = time.time()

    def to_json(self) -> str:
        return json.dumps({
            "type": self.event_type.value,
            "data": self.data,
            "timestamp": self.timestamp
        })

class EventBus:
    """
    Обеспечивает real-time стриминг событий выполнения.
    """
    def __init__(self):
        self.subscribers: List[Callable[[Event], Any]] = []

    def subscribe(self, callback: Callable[[Event], Any]):
        self.subscribers.append(callback)

    async def emit(self, event_type: EventType, data: Dict[str, Any]):
        event = Event(event_type, data)
        logger.debug(f"Emitting event: {event.to_json()}")
        
        # В будущем здесь может быть отправка в Redis или HTTP Webhook
        for callback in self.subscribers:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(event)
                else:
                    callback(event)
            except Exception as e:
                logger.error(f"Error in event subscriber: {e}")