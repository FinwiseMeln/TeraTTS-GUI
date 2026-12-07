# TeraTTS-GUI / **TerraTTS Studio**

Графическая оболочка на **Qt (PySide6)** для **TeraTTSv2** — локального ONNX-движка синтеза речи (CPU / CUDA GPU) — и облачных бэкендов **OpenRouter** (Fish S2.1 / S3, HeyGen), **Fish Audio** (прямой API) и **Reformboss** (опциональный HTTP-шлюз).

Программа озвучивает книги и текстовые файлы (`.txt`, `.md`, `.log`, `.fb2`, `.epub`, `.docx`) поштучно или целыми папками рекурсивно, автоматически расставляет русские ударения (`RUAccent` + свой словарь) и собирает результат в **MP3** или **WAV**.

![TerraTTS Studio](docs/screenshot.png)

---

## Возможности

| Возможность | Детали |
|---|---|
| Локальный и облачный синтез | ONNX-движок TeraTTSv2 (без интернета) + OpenRouter, Fish Audio и Reformboss |
| Одиночный файл и батч | один файл или вся папка рекурсивно, статус «Файл N из M» и ETA |
| Форматы книг | `.txt`, `.md`, `.log`, `.fb2`, `.epub`, `.docx` — главы, заголовки, выбор обработки сносок |
| Безопасный разбор книг | `defusedxml` (защита от XXE и XML-бомб) + лимиты объёма и степени сжатия архивов |
| Устройство | `Авто (GPU / CPU)`, `GPU (CUDA)`, `CPU`; автоматический откат на CPU при отсутствии CUDA |
| Формат результата | MP3 (`libmp3lame`: V0 / V2 / V4 / 192k / 128k) или WAV 44.1 кГц, опция `Loudnorm` |
| Ударения и словарь | RUAccent (ONNX) + пользовательский словарь (`замок=з+амок`, глобальный и для книги) |
| Предпрослушивание | кнопка `▶ Прослушать` / `⏹ Стоп` (WinMM MCI на Windows, `QtMultimedia` на других ОС) |
| Кэш докачки | `<output>/.cloud_cache/…` — обрывы сети и лимиты не теряют уже озвученные чанки |
| Защита готовых файлов | перезапись по умолчанию **выключена** (новый файл получает суффикс `__2`, старый — в `.overwritten/`) |
| Изоляция секретов | маскировка токенов в логах, ошибках и `crash.log`; системные ключи не подставляются в поле GUI; очищенное окружение для дочерних процессов |
| Адаптивный интерфейс | светлая тема, `4×1` / `2×2` карточки бэкенда, закреплённая панель кнопок и растягиваемый лог (`QSplitter`), поиск в списках голосов |

---

## Установка и запуск

### Вариант 1. Готовая портативная сборка (Windows 10/11 x64)

Если вы скачали готовый архив из **Releases** (с включёнными `python/`, `venv/`, `ffmpeg/` и моделями), достаточно запустить:

```cmd
Start.cmd
```

Лаунчер привяжет `venv` к локальному `python\`, добавит `ffmpeg\` в `PATH`, включит `PYTHONUTF8=1` и запустит `app\teratts_gui.py`.

### Вариант 2. Установка из исходников (`git clone`)

Требуется **Python 3.12+** (Windows 10/11 x64) и **FFmpeg** (в системном `PATH` или в подпапке `ffmpeg\ffmpeg.exe`).

```powershell
git clone https://github.com/FinwiseMeln/TeraTTS-GUI.git
cd TeraTTS-GUI

python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Выберите **ровно один** рантайм ONNX (ставить оба одновременно нельзя — см. ниже):

```powershell
# С видеокартой NVIDIA (CUDA 12.x)
pip install -e ".[gpu]"

# Только процессор (CPU, без NVIDIA GPU)
pip install -e ".[cpu]"
```

Скачайте модели TeraTTSv2, словари RUAccent и стили голосов с Hugging Face (~1.1 ГБ):

```powershell
python -X utf8 update_models.py --install
```

*(Если планируете использовать только облачные бэкенды, шаг загрузки моделей можно пропустить.)*

Запуск:

```cmd
Start.cmd
```

или вручную из активированного окружения:

```powershell
$env:PYTHONUTF8 = "1"
python app\teratts_gui.py
```

Справка в приложении открывается по **`F1`** (`HELP.html`).

> **Важно про ONNX Runtime:** пакеты `onnxruntime` (CPU) и `onnxruntime-gpu` устанавливают **одни и те же файлы** (`onnxruntime/capi/*.dll`, `onnxruntime_pybind11_state.pyd`). При одновременной установке второй затирает первый, и `CUDAExecutionProvider` молча исчезает. Используйте либо `.[gpu]`, либо `.[cpu]`.

---

## Бэкенды и API-ключи

| Бэкенд | Эндпоинт / описание | Переменная ключа | Голоса |
|---|---|---|---|
| **Локальный ONNX (TeraTTS)** | оффлайн-синтез на CPU или CUDA | не нужен | 10 стилей в `styles/` |
| **OpenRouter** | `openrouter.ai/api/v1/audio/speech` (Fish S2.1 / S3, HeyGen) | `OPENROUTER_API_KEY` | `reference_id` Fish, голоса HeyGen или образец аудио |
| **Fish Audio (прямой)** | `api.fish.audio/v1/tts` | `FISH_API_KEY` | каталог `fish.audio` (с кэшем русских голосов) и клонирование |
| **Reformboss** *(опционально)* | сторонний OpenAI-совместимый HTTP-шлюз (`REFORMBOSS_BASE_URL`) | `REFORMBOSS_API_KEY` | список голосов сервиса |

### Модели OpenRouter

| Модель | Формат | Голоса | Примечание |
|---|---|---|---|
| `fish-audio/s2.1-pro-free:free` | `mp3` | `reference_id` Fish | бесплатный тир |
| `fish-audio/s3-pro:free` | `mp3` | `reference_id` Fish | бесплатный тир |
| `heygen/heygen-voice-1-turbo:free` | `pcm` 44.1 кГц | 10 штатных или свой образец | бесплатный тир |
| `heygen/heygen-voice-1-turbo` | `pcm` | 10 штатных или свой образец | платно (по тарифу OpenRouter) |
| `heygen/heygen-voice-1` | `pcm` | 10 штатных или свой образец | платно (по тарифу OpenRouter) |

У моделей **HeyGen** поддерживается клонирование по образцу (WAV/MP3, первые 3 минуты речи передаются в `input_references` при каждом запросе; постоянный профиль на сервере не создаётся). Лимит чанка — до 5000 символов.

### Как задать API-ключи

Приоритет поиска: **поле в GUI (ручной ввод) → переменная окружения пользователя → `.env` в корне папки**.

На Windows приложение читает и окружение процесса, и реестр (`HKCU\Environment`), поэтому ключ доступен сразу после `setx`:

```cmd
setx OPENROUTER_API_KEY "sk-or-v1-..."
setx FISH_API_KEY "sk-fish-..."
```

Альтернатива — скопировать `.env.example` в `.env` в корне репозитория и вписать нужные ключи (файл `.env` добавлен в `.gitignore`).

* **Системные ключи не подставляются в поле ввода** — отображается только статус источника (*«из окружения»* / *«из .env»* / *«не найден»*), а кнопка `👁` активна только для ключа, введённого вручную в текущей сессии.
* Ручные ключи **не сохраняются** в `settings_teratts.json` и очищаются при закрытии окна.
* Дочерние процессы (`ffmpeg`, `Demagog-RS`, аннотатор) запускаются с очищенным окружением без API-ключей и токенов (аннотатору явно передаётся только `OPENROUTER_API_KEY`).

### Ограничения облака

* **OpenRouter** возвращает `mp3` или `pcm` (для WAV-режима MP3 перекодируется через `ffmpeg` на этапе сборки). Прямой **Fish Audio** отдаёт `wav` нативно.
* **HeyGen** отдаёт только `pcm` — клиент оборачивает его в WAV-контейнер сразу после получения.
* Кэш докачки учитывает модель, формат и хеш образца голоса.
* Ориентировочные лимиты: OpenRouter — 20 запросов/мин (плюс суточный лимит на `:free`), Fish — 5 одновременных запросов.

---

## Обновление моделей

```cmd
update_models.cmd
```

или через Python:

```powershell
python -X utf8 update_models.py --check     # только проверить новую ревизию на Hugging Face
python -X utf8 update_models.py --install   # скачать с нуля / переустановить
python -X utf8 update_models.py --backup    # обновить с резервной копией текущих моделей
```

### Состав локальных моделей (`TeraSpace/TeraTTSv2`)

| Файл | Размер |
|---|---:|
| `models/text_encoder.onnx` | ~26.6 МБ |
| `models/duration_predictor.onnx` | ~1.5 МБ |
| `models/sampler_distilled_cfg3_8step.onnx` | ~244.5 МБ |
| `models/sampler_teacher_8step.onnx` | ~244.6 МБ |
| `models/vocoder.onnx` | ~96.7 МБ |
| `ruaccent/` | ~502.8 МБ |

---

## Форматы книг и защита

| Формат | Особенности разбора |
|---|---|
| `.txt`, `.md`, `.log` | автоопределение UTF-8 (включая BOM) и cp1251 |
| `.fb2` | XML: тела, секции, заголовки, сноски, разворачивание HTML-сущностей |
| `.epub` | `spine` → NCX → XHTML в строгом порядке глав (`nav toc` пропускается) |
| `.docx` | `word/document.xml`, сноски без дублирования блоков |

Лимиты безопасности (`book_converter.py` + `defusedxml`): входной файл ≤ **128 МБ**, распакованный архив ≤ **512 МБ**, один элемент архива ≤ **64 МБ** (проверяется и по заголовку, и по факту чтения), коэффициент сжатия ≤ **200**.

---

## Меню приложения

* **Файл** — Открыть источник…, Открыть папку результата, Перезаписывать готовые файлы, Выход.
* **Инструменты** — Demagog-RS *(если установлен в `Demagog-RS\`)*, Аннотатор…, Обновить модели, Пользовательский словарь, Очистить облачный кэш….
* **Справка** — Открыть справку (`F1`), О программе.

---

## Структура проекта

```text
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
├── docs/                      скриншот, бенчмарки и план развития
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
pip install -e ".[dev]"
ruff check --output-format=concise .
pytest -q
```

Автотесты (`tests/test_*.py`, **163 теста**) не требуют GPU, сети и скачанных моделей. В `tests/manual/` лежат ручные проверочные скрипты (живые облачные вызовы, замеры окна и т.п.).

### Известные особенности

* **Кодировка Windows:** словари ударений читаются строго в UTF-8. Без `PYTHONUTF8=1` на Windows с ANSI cp1251 кириллица ломается и ударения деградируют в `[unk]`. `Start.cmd` выставляет переменную автоматически.
* **Локальные потоки:** `onnxruntime.InferenceSession` выполняется под общей блокировкой, поэтому увеличение потоков в локальном режиме ускоряет только подготовку/запись файлов, а не сам инференс.
* **Версия `transformers==4.46.3`:** зафиксирована для совместимости с токенизатором `turbo3.1` (см. комментарий в `pyproject.toml`). При обновлении до `5.x` проверяйте `AutoTokenizer` и прогоняйте `pytest`.
* **`Guidance`:** ползунок активен только при выборе локальной модели `teacher` (в `distilled` CFG уже дистиллирован).

---

## Документация

* [`HELP.html`](HELP.html) — подробная справка пользователя (`F1`).
* [`CHANGELOG.md`](CHANGELOG.md) — история изменений.
* [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — замеры производительности на CPU.
* [`docs/PLAN-2026-12.md`](docs/PLAN-2026-12.md) — план развития.

---

## Лицензия и сторонние компоненты

Код оболочки **TeraTTS-GUI / TerraTTS Studio** распространяется по лицензии **[MIT](LICENSE)**.

Сторонние компоненты и модели распространяются по собственным лицензиям:

* **TeraTTSv2** — модель синтеза речи ([`TeraSpace/TeraTTSv2`](https://huggingface.co/TeraSpace/TeraTTSv2))
* **RUAccent** — расстановка русских ударений
* **PySide6 (Qt for Python)** — LGPLv3 / коммерческая лицензия
* **FFmpeg** — LGPL / GPL (в зависимости от сборки; в репозиторий не включается)
* **Demagog-RS** — опциональный внешний препроцессор текста (в репозиторий не включается)
