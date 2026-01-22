# Orchestrator Core

[Русский](README.ru.md)

## Description
Async Orchestrator for VLMHyperBench Execution Plane. Manages Docker containers, GPU resources, and task dependencies.

## Features
- Async-first with `aiodocker`
- Dynamic GPU resource management
- Task Graph (DAG) for stage dependencies
- Real-time Event Bus

## Installation
```bash
uv pip install orchestrator-core