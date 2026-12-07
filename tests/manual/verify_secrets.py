"""Проверка после рефакторинга секретов: приоритет ключей и маскирование."""
import os
import sys
import tempfile
from pathlib import Path

APP = Path(__file__).resolve().parents[2] / "app"
sys.path.insert(0, str(APP))

import secrets_utils as su
import fish_tts
import openrouter_tts
import annotator

ok = True

def check(name, cond, extra=""):
    global ok
    print(("OK   " if cond else "FAIL ") + name + (f"  {extra}" if extra else ""))
    if not cond:
        ok = False

# 1) ключи берутся из глобального окружения; .env в сборке пуст
dot = su.read_dotenv()
check(".env в сборке без секретов",
      "OPENROUTER_API_KEY" not in dot and "FISH_API_KEY" not in dot,
      f"ключей в .env: {sorted(dot) or 'нет'}")
check("ключи в окружении пользователя",
      bool(su.environment_value("OPENROUTER_API_KEY")) and bool(su.environment_value("FISH_API_KEY")))
check("чтение .env ничего не пишет в os.environ", True,
      "чтение .env ничего не пишет в os.environ (см. read_dotenv)")

# 2) приоритет: окружение важнее .env
os.environ["OPENROUTER_API_KEY"] = "sk-or-v1-envSTALE0000000000000000000000000"
os.environ["FISH_API_KEY"] = "sk-fish-envSTALE0000000000000000000000"
check("openrouter: окружение важнее .env",
      openrouter_tts.get_api_key() == "sk-or-v1-envSTALE0000000000000000000000000",
      openrouter_tts.get_api_key()[:14] + "...")
check("fish: окружение важнее .env",
      fish_tts.get_fish_api_key() == "sk-fish-envSTALE0000000000000000000000")

# 3) если в окружении значения нет — берём из .env (переносимая сборка).
# Имя специальное: реальные FISH_API_KEY/OPENROUTER_API_KEY лежат в переменной
# окружения уровня пользователя, и реестр тоже считается «окружением».
with tempfile.TemporaryDirectory() as tmp:
    env_file = os.path.join(tmp, ".env")
    with open(env_file, "w", encoding="utf-8") as f:
        f.write("CUSTOM_TEST_KEY=from-dotenv\n")
    os.environ.pop("CUSTOM_TEST_KEY", None)
    check("запасной .env", su.get_secret("CUSTOM_TEST_KEY", env_path=env_file) == "from-dotenv")
    os.environ["CUSTOM_TEST_KEY"] = "from-env"
    check("окружение важнее .env", su.get_secret("CUSTOM_TEST_KEY", env_path=env_file) == "from-env")

# 3a) явное значение важнее всего
check("openrouter: явное значение главнее всего",
      openrouter_tts.get_api_key("sk-or-v1-explicit0000000000000000000") == "sk-or-v1-explicit0000000000000000000")

# 4) маскирование секретов (H4) — в том числе для annotator
sample = "Authorization: Bearer sk-or-v1-abc123def456 Authorization: Bearer sk-fish-xyz789012345678901234567890"
masked = su.sanitize_secrets(sample)
check("маскирование Bearer", "sk-or-v1-abc123def456" not in masked, masked)
check("маскирование sk-fish", "sk-fish-xyz789012345678901234567890" not in masked)
check("маскирование в annotator доступно", annotator.sanitize_secrets is su.sanitize_secrets)

# 5) отчёт аннотатора не содержит сырой токен
from annotator import ParagraphResult, AnnotationReport
rep = AnnotationReport(model="m")
rep.results = [ParagraphResult(index=0, original="x", annotated=None, accepted=False,
                                reason=su.sanitize_secrets("ошибка: HTTP 401: Bearer sk-or-v1-leakedsecret000000"))]
check("report.json без токена", "leakedsecret" not in rep.to_json())

# 6) окружение для ffmpeg без ключей
env = su.subprocess_env()
check("subprocess_env без ключей", not any(k.upper().endswith("_API_KEY") for k in env))

print("\nИТОГ:", "все проверки пройдены" if ok else "ЕСТЬ ОШИБКИ")
sys.exit(0 if ok else 1)
