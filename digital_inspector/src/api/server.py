"""Модуль server описывает сетевой слой и HTTP API поверх конвейера."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from ..pipeline import process_document

logger = logging.getLogger(__name__)


class APIServer:
    """FastAPI-обёртка вокруг `process_document` с загрузкой файлов и health-чеком."""

    def __init__(
        self,
        pipeline_entrypoint: Callable[[str], Dict[str, Any]],
        host: str = "0.0.0.0",
        port: int = 8000,
        allowed_origins: Optional[list[str]] = None,
    ) -> None:
        self.pipeline_entrypoint = pipeline_entrypoint
        self.host = host
        self.port = port
        self.app = FastAPI(title="digital_inspector", version="0.1.0")
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=allowed_origins or ["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
        self._register_routes()

    def _register_routes(self) -> None:
        @self.app.get("/health")
        async def health() -> Dict[str, str]:
            return {"status": "ok"}

        @self.app.post("/process")
        async def process_endpoint(
            document_path: str | None = None,
            file: UploadFile | None = File(default=None),
        ) -> Dict[str, Any]:
            target_path: Path | None = None
            tmp_path: Path | None = None
            display_name: str | None = None

            if document_path:
                target_path = Path(document_path)
                display_name = target_path.name
                if not target_path.exists():
                    raise HTTPException(
                        status_code=404, detail=f"Файл {target_path} не найден."
                    )
            elif file is not None:
                suffix = Path(file.filename or "upload").suffix or ".bin"
                tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
                tmp_path = Path(tmp_file.name)
                try:
                    tmp_file.write(await file.read())
                finally:
                    tmp_file.close()
                target_path = tmp_path
                display_name = file.filename or tmp_path.name
            else:
                raise HTTPException(
                    status_code=400,
                    detail="Передайте document_path или приложите файл через multipart/form-data.",
                )

            try:
                result = self.pipeline_entrypoint(str(target_path))
            finally:
                if tmp_path and tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)

            if not result:
                return {}

            if display_name and result:
                first_key = next(iter(result.keys()))
                if first_key != display_name:
                    payload = result.pop(first_key)
                    result = {display_name: payload, **result}
            return result

    def start(self, **uvicorn_kwargs: Any) -> None:
        """Запускает uvicorn-приложение."""

        import uvicorn

        logger.info("Запуск API сервера на %s:%s", self.host, self.port)
        uvicorn.run(self.app, host=self.host, port=self.port, **uvicorn_kwargs)

    def get_app(self) -> FastAPI:
        """Возвращает FastAPI приложение (удобно для тестов или uvicorn --factory)."""

        return self.app


def create_app() -> FastAPI:
    """Factory для uvicorn: `uvicorn src.api.server:create_app --factory`."""

    server = APIServer(process_document)
    return server.get_app()

