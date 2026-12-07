# TerraTTS Studio

<p align="center">
  <img src="./assets/readme/hero.svg" width="100%" alt="TerraTTS Studio — озвучивание книг и текстов локальным ONNX-движком или через облако">
</p>

<p align="center">
  <img src="./docs/screenshot.png" width="100%" alt="TerraTTS Studio — интерфейс с панелью бэкендов, списком голосов и логом">
</p>

---

**TerraTTS Studio** — графическая оболочка на Qt (PySide6) для **TeraTTSv2**: локального ONNX-движка синтеза речи (CPU / CUDA) и облачных бэкендов **OpenRouter** (Fish S2.1 / S3, HeyGen), **Fish Audio** (прямой API) и **Reformboss** (опциональный HTTP-шлюз).

Программа озвучивает книги и текстовые файлы (`.txt`, `.md`, `.log`, `.fb2`, `.epub`, `.docx`) поштучно или целыми папками рекурсивно, автоматически расставляет русские ударения (RUAccent + свой словарь) и собирает результат в **MP3** или **WAV**.

---

## Быстрый старт

> **На данный момент готовые релизы (portable-сборки с `python/`, `venv/`, `ffmpeg/`, моделями) не публикуются.**  
> Единственный способ запустить — собрать окружение из исходников (см. ниже).  
> Если вы хотите помочь с CI/CD для автоматических релизов — PR приветствуются.

### Установка из исходников (Windows 10/11 x64, Python 3.12+)

Требуется **Python 3.12+** и **FFmpeg** (в системном `PATH` или в подпапке `ffmpeg\ffmpeg.exe` — нужен для экспорта в MP3 с `libmp3lame`, фильтра `Loudnorm` и перекодировки облачных ответов OpenRouter).

```powershell
git clone https://github.com/FinwiseMeln/TeraTTS-GUI.git
cd TeraTTS-GUI

python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Выберите **ровно один** рантайм ONNX:
```powershell
# С видеокартой NVIDIA (CUDA 12.x)
pip install -e ".[gpu]"

# Только процессор (CPU)
pip install -e ".[cpu]"
```

Скачайте модели TeraTTSv2, словари RUAccent и стили голосов с Hugging Face (~1.1 ГБ):
```powershell
python -X utf8 update_models.py --install
```
*(Если планируете только облачные бэкенды — этот шаг можно пропустить.)*

Запуск:
```cmd
Start.cmd
```
или вручную: `$env:PYTHONUTF8 = "1"; python app\teratts_gui.py`

> **Важно про ONNX Runtime:** пакеты `onnxruntime` (CPU) и `onnxruntime-gpu` устанавливают **одни и те же файлы** (`onnxruntime/capi/*.dll`, `onnxruntime_pybind11_state.pyd`). При одновременной установке второй затирает первый, и `CUDAExecutionProvider` молча исчезает. Используйте либо `.[gpu]`, либо `.[cpu]`. *(Один из рантаймов нужен и для запуска GUI с облачными бэкендами.)*

---

## Как это работает

<p align="center">
  <img src="./assets/readme/workflow.svg" width="100%" alt="Как TerraTTS Studio превращает книгу в аудиофайл: источник → разбор → подготовка → синтез → результат">
</p>

1. **Источник** — текстовые файлы, FB2, EPUB, DOCX.
2. **Разбор** — разбивка на главы и чанки, обработка сносок.
3. **Подготовка** — нормализация чисел в слова, расстановка ударений (RUAccent), применение пользовательского словаря.
4. **Синтез** — локально (ONNX на CPU/CUDA) или в облаке (OpenRouter, Fish Audio, Reformboss).
5. **Результат** — MP3 (libmp3lame: V0/V2/V4/192k/128k) или WAV 44.1 кГц, опция Loudnorm.

---

## Бэкенды и API-ключи

| Бэкенд | Эндпоинт / описание | Переменная ключа | Голоса |
|---|---|---|---|
| **Локальный ONNX (TeraTTS)** | оффлайн-синтез на CPU или CUDA | не нужен | 10 стилей в `styles/` |
| **OpenRouter** | `openrouter.ai/api/v1/audio/speech` (Fish S2.1 / S3, HeyGen) | `OPENROUTER_API_KEY` | `reference_id` Fish, голоса HeyGen или образец аудио |
| **Fish Audio (прямой)** | `api.fish.audio/v1/tts` | `FISH_API_KEY` | каталог `fish.audio` (с кэшем русских голосов) и клонирование |
| **Reformboss (ElevenLabs)** *(опционально)* | OpenAI-совместимый HTTP-шлюз (`REFORMBOSS_BASE_URL`, по умолчанию `api.reformboss.com/v1`) | `REFORMBOSS_API_KEY` | список голосов сервиса |

### Модели OpenRouter
| Модель | Формат | Голоса | Примечание |
|---|---|---|---|
| `fish-audio/s2.1-pro-free:free` | `mp3` | `reference_id` Fish | бесплатный тир |
| `fish-audio/s3-pro:free` | `mp3` | `reference_id` Fish | бесплатный тир |
| `heygen/heygen-voice-1-turbo:free` | `pcm` 44.1 кГц | 10 штатных или свой образец | бесплатный тир |
| `heygen/heygen-voice-1-turbo` | `pcm` | 10 штатных или свой образец | платно (по тарифу OpenRouter) |
| `heygen/heygen-voice-1` | `pcm` | 10 штатных или свой образец | платно (по тарифу OpenRouter) |

HeyGen поддерживает клонирование по образцу (WAV/MP3, первые 3 мин речи передаются в `input_references`; постоянный профиль на сервере не создаётся). Лимит чанка — до 5000 символов.

### Как задать ключи
Приоритет: **поле в GUI** → переменная окружения пользователя → `.env` в корне.

На Windows приложение читает и окружение процесса, и реестр (`HKCU\Environment`), поэтому ключ доступен сразу после `setx`:
```cmd
setx OPENROUTER_API_KEY "sk-or-v1-..."
setx FISH_API_KEY "sk-fish-..."
```
Альтернатива — скопировать `.env.example` в `.env` и вписать ключи (`.env` в `.gitignore`).

* Системные ключи не подставляются в поле ввода — отображается только источник (*«из окружения»* / *«из .env»* / *«не найден»*), а кнопка `👁` активна только для ручного ключа текущей сессии.
* Ручные ключи **не сохраняются** в `settings_teratts.json` и очищаются при закрытии окна.
* Дочерние процессы (`ffmpeg`, `Demagog-RS`, аннотатор) запускаются с очищенным окружением без API-ключей (аннотатору явно передаётся только `OPENROUTER_API_KEY`).

### Ограничения облака
* **OpenRouter** возвращает `mp3` (Fish) или `pcm` (HeyGen; для WAV-режима MP3 перекодируется через `ffmpeg` на этапе сборки). Прямой **Fish Audio** отдаёт `wav` нативно.
* **HeyGen** отдаёт только `pcm` — клиент оборачивает его в WAV-контейнер сразу после получения.
* Кэш докачки (`.cloud_cache`) учитывает модель, формат и хеш образца голоса.
* Ориентировочные лимиты: OpenRouter — 20 запросов/мин (плюс суточный лимит на `:free`), Fish / Reformboss — до 5 одновременных запросов.

---

## Обновление моделей

```cmd
update_models.cmd
```
или:
```powershell
python -X utf8 update_models.py --check     # только проверить новую ревизию
python -X utf8 update_models.py --install   # скачать с нуля / переустановить
python -X utf8 update_models.py --backup    # обновить с резервной копией
```

Состав локальных моделей (`TeraSpace/TeraTTSv2`):
| Файл | Размер |
|---|---:|
| `models/text_encoder.onnx` | ~26.6 МБ |
| `models/duration_predictor.onnx` | ~1.5 МБ |
| `models/sampler_distilled_cfg3_8step.onnx` | ~244.5 МБ |
| `models/sampler_teacher_8step.onnx` | ~244.6 МБ |
| `models/vocoder.onnx` | ~96.7 МБ |
| `ruaccent/` | ~502.8 МБ |
| `styles/` *(10 стилей голосов)* | ~0.5 МБ |

*(При обновлении скрипт также синхронизирует `config.json`, `unicode_indexer.json`, `app/configuration_teratts.py` и `app/modeling_teratts.py`; `app/teratts.py` и `app/teratts_ruaccent.py` не перезаписываются.)*

---

## Форматы книг и защита

| Формат | Особенности разбора |
|---|---|
| `.txt`, `.md`, `.log` | автоопределение UTF-8 (включая BOM) и cp1251 |
| `.fb2` | XML: тела, секции, заголовки, сноски, разворачивание HTML-сущностей |
| `.epub` | `spine` → NCX → XHTML в строгом порядке глав (`nav toc` пропускается) |
| `.docx` | `word/document.xml`, сноски без дублирования блоков |

Лимиты безопасности (`book_converter.py` + `defusedxml`): входной файл ≤ **128 МБ**, распакованный архив ≤ **512 МБ**, один элемент архива ≤ **64 МБ**, коэффициент сжатия ≤ **200**.

---

## Меню приложения

* **Файл** — Открыть источник…, Открыть папку результата, Перезаписывать готовые файлы, Выход.
* **Инструменты** — Demagog-RS *(если установлен в `Demagog-RS\`)*, Аннотатор…, Обновить модели, Пользовательский словарь, Очистить облачный кэш….
* **Справка** — Открыть справку (`F1`), О программе.

---

## Структура проекта

```
TeraTTS-GUI/
├── Start.cmd                  лаунчер для Windows
├── update_models.cmd / .py    установка и обновление моделей с Hugging Face
├── HELP.html                  встроенная справка пользователя (F1)
├── pyproject.toml             метаданные пакета и extras ([gpu], [cpu], [dev])
├── requirements.txt           зафиксированные версии для GPU-сборки
├── requirements-dev.txt       pytest, ruff, pip-audit
├── .env.example               шаблон переменных с API-ключами
├── config.json                конфигурация модели
├── unicode_indexer.json       таблица символов модели
├── app/                       исходный код и иконки приложения
│   ├── teratts_gui.py         GUI (PySide6) и оркестрация синтеза
│   ├── teratts_ui.py          тема TerraTTS Studio, иконки и виджеты
│   ├── teratts.py             ядро локального синтеза (ONNX)
│   ├── teratts_ruaccent.py    расстановка русских ударений (RUAccent, ONNX)
│   ├── book_converter.py      конвертация fb2/epub/docx + словарь
│   ├── text_normalizer.py     нормализация текста и чисел (num2words)
│   ├── openrouter_tts.py      клиент OpenRouter Speech API
│   ├── fish_tts.py            клиент Fish Audio API + клонирование
│   ├── reformboss_tts.py      клиент Reformboss (опциональный шлюз)
│   ├── cloud_worker.py        пул воркеров облачного синтеза
│   ├── annotator.py           CLI-разметка эмоций и пауз через LLM
│   ├── secrets_utils.py       .env, приоритет ключей, маскирование, subprocess_env
│   ├── modeling_teratts.py    обвязка модели HF
│   ├── configuration_teratts.py
│   └── bench_cpu.py           замер RTF локального CPU-синтеза
├── assets/readme/             SVG-ассеты для README
├── docs/                      скриншот, бенчмарки
├── tests/                     автотесты pytest (без GUI, сети и моделей)
├── models/                    (не в git) ONNX-модели TeraTTSv2
├── ruaccent/                  (не в git) модель и словари RUAccent
├── styles/                    (не в git) стили голосов
├── output/  temp/             (не в git) результаты и временные файлы
├── ffmpeg/                    (не в git) портативный ffmpeg (опционально)
└── Demagog-RS/                (не в git) опциональный препроцессор текста
```

---

## Разработка и тесты

```powershell
pip install -e ".[cpu,dev]"   # или ".[gpu,dev]", если используется CUDA
ruff check --output-format=concise .
$env:PYTHONUTF8 = "1"; $env:QT_QPA_PLATFORM = "offscreen"; pytest -q
```

Автотесты (`tests/test_*.py`, **165 тестов**) не требуют GPU, сети, дисплея и скачанных моделей (`test_fish_cloning.py` проверяет состояние виджетов `TTSApp` в режиме `offscreen`, поэтому PySide6 и один из рантаймов ONNX должны быть установлены). В `tests/manual/` — ручные проверочные скрипты (живые облачные вызовы, замеры окна и т.п.).

### Известные особенности

* **Кодировка Windows:** словари ударений читаются строго в UTF-8. Без `PYTHONUTF8=1` на Windows с ANSI cp1251 кириллица ломается и ударения деградируют в `[unk]`. `Start.cmd` выставляет переменную автоматически.
* **Локальные потоки:** `onnxruntime.InferenceSession` выполняется под общей блокировкой — увеличение потоков ускоряет только подготовку/запись файлов, не сам инференс.
* **Версия `transformers==4.46.3`:** зафиксирована для совместимости с токенизатором `turbo3.1`. При обновлении до `5.x` проверяйте `AutoTokenizer` и прогоняйте `pytest`.
* **`Guidance`:** ползунок активен только при выборе локальной модели `teacher` (в `distilled` CFG уже дистиллирован).

---

## Документация

* [`HELP.html`](HELP.html) — подробная справка пользователя (открывается локально по `F1` или в браузере; на GitHub отображается исходный HTML).
* [`CHANGELOG.md`](CHANGELOG.md) — история изменений.
* [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — замеры производительности на CPU.

---

## Производительность (CPU)

Машина: Intel Core i7-8700K (6 ядер / 12 потоков), 16 ГБ RAM, Windows 11, без GPU.

| Задача | Символов | Аудио, с | Синтез, с | RTF |
|---|---:|---:|---:|---:|
| короткая фраза | 40 | 2.62 | 0.37 | 0.141 |
| один абзац | 149 | 10.53 | 0.91 | 0.086 |
| **тестовый отрывок книги (`1.txt`), 93 чанка** | — | **833.2** | **71.6** | **0.086** |

Полный тестовый отрывок (≈14 мин аудио; локальный файл `1.txt` не входит в репозиторий) на этой машине синтезируется ≈72 с.

---

## Лицензия и сторонние компоненты

Код **TerraTTS Studio** распространяется по лицензии **[MIT](LICENSE)**.

Сторонние компоненты, адаптированный upstream-код и модели — по собственным лицензиям:
* **TeraTTSv2 by TeraSpace** ([`TeraSpace/TeraTTSv2`](https://huggingface.co/TeraSpace/TeraTTSv2)) — веса и upstream-обвязка (`app/teratts.py`, `app/modeling_teratts.py`, `app/configuration_teratts.py`, `config.json`, `unicode_indexer.json`): **BigScience Open RAIL-M** с дополнительным условием коммерческой атрибуции (*«Text-to-speech powered by TeraTTSv2 by TeraSpace»*).
* **RUAccent** ([`Den4ikAI/ruaccent`](https://github.com/Den4ikAI/ruaccent), Copyright Denis Petrov) — адаптация в `app/teratts_ruaccent.py` и словари: **MIT**.
* **PySide6 (Qt for Python)** — LGPLv3 / коммерческая лицензия.
* **FFmpeg** — LGPL / GPL (в зависимости от сборки; в репозиторий не включается).
* **Demagog-RS** — опциональный внешний препроцессор текста (в репозиторий не включается).