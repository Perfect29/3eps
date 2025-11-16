"""Пакет api содержит серверные компоненты для интеграции с внешними системами."""

from .server import APIServer, create_app

__all__ = ["APIServer", "create_app"]

