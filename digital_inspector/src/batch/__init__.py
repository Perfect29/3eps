"""Пакет batch организует массовую обработку документов."""

from .runner import iter_input_files, process_file, run_batch

__all__ = ["iter_input_files", "process_file", "run_batch"]


