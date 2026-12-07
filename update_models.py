#!/usr/bin/env python
"""Проверка и обновление модели TeraTTSv2 с Hugging Face.

Сравнивает ревизию (commit SHA) репозитория TeraSpace/TeraTTSv2 с локально
сохранённой (model_revision.txt). При изменении скачивает обновлённые файлы
модели/данных в сборку.

Автоматически обновляются только модели и данные:
    models/, ruaccent/, styles/, unicode_indexer.json, config.json,
    configuration_teratts.py, modeling_teratts.py
teratts.py и teratts_ruaccent.py НЕ трогаются: в них локальные правки.

Использование:
    update_models.py [--check] [--yes] [--backup] [--root PATH]
"""
import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ID = "TeraSpace/TeraTTSv2"
REVISION = "main"

# Верхнеуровневые каталоги модели/данных, которые обновляются целиком.
UPDATE_TOP = ["models", "ruaccent", "styles"]
# Файлы модели/данных в корне сборки.
UPDATE_DATA_FILES = [
    "unicode_indexer.json",
    "config.json",
]
# Файлы обвязки модели в каталоге app/.
UPDATE_CODE_FILES = [
    "configuration_teratts.py",
    "modeling_teratts.py",
]
UPDATE_FILES = UPDATE_DATA_FILES + UPDATE_CODE_FILES


def log(msg: str) -> None:
    print(msg)


def main() -> int:
    parser = argparse.ArgumentParser(description="Установка и обновление модели TeraTTSv2 с Hugging Face")
    parser.add_argument("--install", action="store_true", help="скачать модель с нуля (для свежей копии после git clone)")
    parser.add_argument("--check", action="store_true", help="только проверить наличие обновлений, ничего не качать")
    parser.add_argument("--yes", action="store_true", help="не запрашивать подтверждение перед загрузкой")
    parser.add_argument("--backup", action="store_true", help="сделать бэкап текущей модели перед заменой")
    parser.add_argument("--root", default=None, help="корень сборки (по умолчанию — каталог этого скрипта)")
    args = parser.parse_args()

    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parent
    target = root
    code_target = (root / "app") if (root / "app").is_dir() else root
    state_file = root / "model_revision.txt"
    models_installed = (target / "models" / "text_encoder.onnx").is_file()

    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError:
        log("Ошибка: в venv нет пакета huggingface_hub.")
        log("Установите его: pip install -U huggingface_hub")
        return 1

    # 1. Текущая ревизия на Hugging Face
    try:
        actual = HfApi().model_info(REPO_ID, revision=REVISION).sha
    except Exception as e:  # HfHubHTTPError, ConnectionError и т.п.
        log(f"Ошибка обращения к Hugging Face: {e}")
        log("Проверьте подключение к интернету и повторите попытку.")
        return 1
    short = actual[:12]

    # 2. Локально сохранённая ревизия
    old = ""
    if state_file.exists():
        old = state_file.read_text(encoding="utf-8").strip()

    # Раньше файл состояния писался как 12-символьный префикс sha, а сравнение
    # шло с полным sha — префикс никогда не совпадал, и обновление «находилось»
    # всегда (с полной перекачкой ~600 МБ). Принимаем оба формата.
    if not models_installed:
        log(f"Локальные модели TeraTTSv2 не найдены в {target}.")
        log(f"Доступная ревизия на Hugging Face ({REPO_ID}): {short}")
        if args.check:
            log("(режим --check: запустите `python update_models.py --install` для загрузки)")
            return 0
        if not args.yes and not args.install:
            try:
                answer = input("Скачать модели (~1.1 ГБ) сейчас? [Y/n] ").strip().lower()
            except EOFError:
                answer = ""
            if answer in ("n", "no", "н", "нет"):
                log("Отменено пользователем.")
                return 0
    else:
        if old and (old == actual or old == short) and not args.install:
            log(f"Модель актуальна (ревизия {short}). Обновлений нет.")
            # миграция состояния на полный sha
            if old != actual:
                state_file.write_text(actual, encoding="utf-8")
            return 0

        if not old and not args.install:
            # Первый запуск в готовой портативной сборке: фиксируем ревизию без перекачки.
            state_file.write_text(actual, encoding="utf-8")
            log("Модель уже присутствует в сборке и соответствует актуальному релизу Hugging Face.")
            log(f"Зафиксирована ревизия {short} в файле {state_file.name}.")
            log("Следующие запуски будут следить за появлением обновлений.")
            return 0

        # 3. Есть обновление (или явный --install поверх текущей модели)
        log("Найдено обновление модели:" if old else "Принудительная переустановка модели (--install):")
        if old:
            log(f"  текущая ревизия:  {old[:12]}")
        log(f"  доступная:        {short}")

        if args.check:
            log("(режим --check: обновление не выполняется)")
            return 0

        if not args.yes:
            try:
                answer = input("Скачать и установить обновление? [y/N] ").strip().lower()
            except EOFError:
                answer = ""
            if answer not in ("y", "yes"):
                log("Отменено пользователем.")
                return 0

    # 4. Бэкап текущей модели (по запросу)
    if args.backup and models_installed:
        backup_dir = root / f"backup_model_{old[:12]}"
        backup_dir.mkdir(exist_ok=True)
        for top in UPDATE_TOP:
            src = target / top
            if src.is_dir():
                shutil.copytree(src, backup_dir / top, dirs_exist_ok=True)
        for filename in UPDATE_DATA_FILES:
            src = target / filename
            if src.is_file():
                shutil.copy2(src, backup_dir / filename)
        for filename in UPDATE_CODE_FILES:
            src = code_target / filename
            if src.is_file():
                shutil.copy2(src, backup_dir / filename)
        log(f"Бэкап текущей модели: {backup_dir}")

    # 5. Скачивание во временный каталог и замена
    staging = Path(tempfile.mkdtemp(prefix="teratts_update_"))
    try:
        log("Скачиваю файлы модели (~1.1 ГБ — может занять время)...")
        snapshot_download(
            repo_id=REPO_ID,
            revision=actual,
            local_dir=staging,
            allow_patterns=[
                "models/**",
                "ruaccent/**",
                "styles/**",
                "unicode_indexer.json",
                "config.json",
                "configuration_teratts.py",
                "modeling_teratts.py",
            ],
        )
        # Каталоги меняем атомарно: старый -> <name>_old, новый на его место.
        # При сбое — откат переименованием обратно. GUI на время замены должен быть закрыт.
        stale_old_dirs: list[Path] = []
        for top in UPDATE_TOP:
            src = staging / top
            if not src.is_dir():
                continue
            dst = target / top
            old = target / (top + "_old")
            if old.exists():
                shutil.rmtree(old, ignore_errors=True)
            if dst.exists():
                dst.rename(old)
            try:
                shutil.move(str(src), str(dst))
            except Exception:
                # откат
                if old.exists() and not dst.exists():
                    old.rename(dst)
                raise
            stale_old_dirs.append(old)
        for filename in UPDATE_DATA_FILES:
            src = staging / filename
            if src.is_file():
                tmp_dst = target / (filename + ".new")
                shutil.copy2(src, tmp_dst)
                os.replace(tmp_dst, target / filename)
        for filename in UPDATE_CODE_FILES:
            src = staging / filename
            if src.is_file():
                tmp_dst = code_target / (filename + ".new")
                shutil.copy2(src, tmp_dst)
                os.replace(tmp_dst, code_target / filename)
        for old in stale_old_dirs:
            shutil.rmtree(old, ignore_errors=True)
        state_file.write_text(actual, encoding="utf-8")
        log(f"✅ Модель обновлена до ревизии {short}.")
        log("Примечание: teratts.py и teratts_ruaccent.py не обновляются автоматически — в них локальные правки.")
        log("Проверьте при крупных релизах модели, не изменился ли их формат/API.")
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
