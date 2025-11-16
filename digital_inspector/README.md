# digital_inspector

Цифровой инспектор документов: читает PDF/изображения, нормализует страницы,
запускает YOLO-детекторы подписи/штампа/QR, формирует отчёт, логирует метрики и
умеет работать как через FastAPI, так и в пакетном режиме.

## Установка

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Положите веса в `digital_inspector/models/` (по умолчанию используются
`signature_yolo.pt`, `stamp.pt`, `qr_code_yolo.pt`; ONNX-версии лежат рядом).
Все остальные параметры (пороги, batch_size, включение ONNX, предфильтр страниц)
управляются через `digital_inspector/src/config.py`.

## FastAPI

```bash
cd /path/to/project
source .venv/bin/activate
PYTHONPATH=$(pwd)/digital_inspector \
  uvicorn src.api.server:create_app --factory --host 0.0.0.0 --port 8000
```

Тесты:

```bash
curl http://localhost:8000/health
curl -X POST 'http://localhost:8000/process?document_path=/abs/path/file.pdf'
curl -X POST http://localhost:8000/process -F 'file=@/abs/path/page.png'
```

## Пакетная обработка и Google Drive

```bash
source .venv/bin/activate
PYTHONPATH=$(pwd)/digital_inspector \
  python run_batch.py \
    --gdrive "https://drive.google.com/drive/folder/..." \
    --download_dir data/ \
    --output results.json \
    --workers 4
```

`run_batch.py` скачивает все PDF/PNG/JPG из папки Google Drive (через gdown),
раскидывает файлы по воркерам `ProcessPoolExecutor`, для каждого документа
запускает `pipeline.process_document` и сохраняет общий JSON (в формате
`selected_annotations.json`). Через `src/batch/runner.py` логируются
промежуточные статусы и throughput (страниц/сек, GB/час).

## Основные модули

- `src/pipeline/pdf_reader.py` — определяет PDF/изображения, рендерит страницы,
  хранит вспомогательные эвристики фильтра страниц.
- `src/pipeline/preprocess.py` — масштабирование и паддинг страниц, сбор тензоров.
- `src/pipeline/detectors.py` — ленивое кеширование моделей, батч-инференс,
  переключение между PyTorch и ONNX.
- `src/pipeline/postprocess.py` — обратное масштабирование bbox и финальный JSON.
- `src/batch/runner.py` — многофайловый запуск с профилировкой и логированием.
- `src/api/server.py` — FastAPI-эндпоинты `/health` и `/process`.

## Выходные данные

- `results.json`, `results_drive2.json` — последние прогонки для каждой папки.
- `results_combined.json` — объединение обоих наборов (batch=1).
- `results_combined_batch4.json` — объединение при batch_size=4.

Каждый JSON полностью совместим с форматом `selected_annotations.json`: только
реальные страницы с детекциями, координаты округлены до 2 знаков (площадь — до 3).

