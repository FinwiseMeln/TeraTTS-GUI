"""Нормализация русского и английского текста для локального (TeraTTS ONNX) и облачного TTS.

Решает типовые проблемы русской озвучки книг:
- Годы («в 1995 г.», «до 2026 г.», «в 2026 году») -> правильные порядковые числительные в нужном падеже,
  а не «одна тысяча девятьсот девяносто пять граммов».
- Полные даты («27.11.2026») -> «двадцать седьмое ноября две тысячи двадцать шестого года» (без потери цифр).
- Время («14:30») -> «четырнадцать тридцать».
- Порядковые наращения («1-я», «5-го», «90-е», «2026-м») -> согласованные числительные.
- Версии и многоуровневые номера («версия 1.0», «1.2.3») -> без потери цифр после второй точки.
- Валюты ($, €, ₽, ₴, £, руб., грн.), градусы (°C, °F, °), проценты, знаки №, §, +.
- Частые русские сокращения (и т. д., и т. п., т. е., т. к., и др., г. Москва, ул., проф., гл., стр., рис.).
- Римские цифры в типовых контекстах (XXI век, в XIX веке, Глава IV, Пётр I, Екатерина II).
- Приведение знаков ударения (за́мок с U+0301 и ошибочное за+мок -> з+амок для локального TTS;
  очистка локальных '+' для облачного TTS с сохранением эмоциональных тегов аннотатора).
"""

from __future__ import annotations

import re

RUS_VOWELS = "аеёиоуыэюяАЕЁИОУЫЭЮЯ"

_MONTHS_GEN = {
    1: "января",
    2: "февраля",
    3: "марта",
    4: "апреля",
    5: "мая",
    6: "июня",
    7: "июля",
    8: "августа",
    9: "сентября",
    10: "октября",
    11: "ноября",
    12: "декабря",
}

_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}

# Слова-предшественники для «Глава IV», «Том II», «Часть III» -> род
_SECTION_WORDS: dict[str, str] = {
    "глава": "f_nom",
    "часть": "f_nom",
    "книга": "f_nom",
    "статья": "f_nom",
    "серия": "f_nom",
    "сцена": "f_nom",
    "том": "m_nom",
    "раздел": "m_nom",
    "акт": "m_nom",
    "эпизод": "m_nom",
    "параграф": "m_nom",
    "пункт": "m_nom",
    "выпуск": "m_nom",
    "действие": "n_nom",
    "приложение": "n_nom",
}

# Известные имена монархов перед римскими цифрами («Пётр I», «Екатерина II»)
_MONARCH_FEM = {
    "екатерина", "елизавета", "анна", "софья", "мария", "виктория", "маргарита", "изабелла",
}
_MONARCH_MASC = {
    "пётр", "петр", "александр", "николай", "павел", "иван", "иоанн", "фёдор", "федор",
    "алексей", "василий", "константин", "михаил", "людовик", "генрих", "карл", "филипп",
    "георг", "эдвард", "эдуард", "ричард", "вильгельм", "фридрих", "франц", "леопольд",
    "папа", "пий", "бенедикт", "лев", "григорий", "иннокентий", "климент", "иоанн-павел",
    "наполеон", "рамзес", "тутанхамон", "чингисхан",
}

# Защита сокращений от ошибочного разбиения чанков по точке:
# заменяем обычный пробел после сокращения на неразрывный \u00A0 на этапе нарезки,
# либо раскрываем сокращение до нарезки.
ABBREV_NO_SPLIT_RE = re.compile(
    r"\b(г|гг|в|вв|т|п|с|стр|гл|рис|табл|ч|разд|ст|прим|изд|пер|ред|сост|"
    r"проф|акад|доц|канд|д-р|док|им|ул|пр|пер|пл|наб|бул|ш|корп|стр|кв|оф|обл|р-н|пос|дер|"
    r"руб|коп|тыс|млн|млрд|трлн)\.\s+",
    flags=re.IGNORECASE,
)


def plural_ru(value: int, one: str, few: str, many: str) -> str:
    value = abs(int(value))
    last_two = value % 100
    last_one = value % 10
    if 11 <= last_two <= 14:
        return many
    if last_one == 1:
        return one
    if 2 <= last_one <= 4:
        return few
    return many


def _strip_odna_tysyacha(words: str) -> str:
    """«одна тысяча девятьсот...» -> «тысяча девятьсот...» (естественная русская норма)."""
    words = re.sub(r"^одна\s+(?=тысяч[аиуе]?\b)", "", words)
    words = re.sub(r"(?<=\s)одна\s+(?=тысяч[аиуе]?\b)", "", words)
    return words


def cardinal_ru(value: int) -> str:
    from num2words import num2words
    return _strip_odna_tysyacha(str(num2words(int(value), lang="ru")))


def ordinal_ru(value: int, form: str = "m_nom") -> str:
    """Склоняет порядковое числительное на русском языке в нужную форму.

    form:
      m_nom (первый), f_nom (первая), n_nom (первое), pl_nom (первые),
      m_gen / n_gen (первого), m_dat (первому), m_ins (первым), m_prep (первом),
      f_obl (первой), pl_gen / pl_prep (первых), pl_dat (первым), pl_ins (первыми).
    """
    from num2words import num2words

    if value == 0:
        nom = "нулевой"
    else:
        nom = _strip_odna_tysyacha(str(num2words(int(value), lang="ru", to="ordinal")))

    if form == "m_nom":
        return nom

    parts = nom.rsplit(" ", 1)
    prefix = (parts[0] + " ") if len(parts) == 2 else ""
    last = parts[-1]

    if last.endswith("третий"):
        stem = last[:-2]  # «трет» / «двадцать трет»
        endings = {
            "f_nom": "ья",
            "n_nom": "ье",
            "pl_nom": "ьи",
            "m_gen": "ьего",
            "n_gen": "ьего",
            "m_dat": "ьему",
            "m_ins": "ьим",
            "m_prep": "ьем",
            "f_obl": "ьей",
            "pl_gen": "ьих",
            "pl_prep": "ьих",
            "pl_dat": "ьим",
            "pl_ins": "ьими",
        }
        return prefix + stem + endings.get(form, "ий")

    if last.endswith(("ый", "ой", "ий")):
        base = last[:-2]
        endings = {
            "f_nom": "ая",
            "n_nom": "ое",
            "pl_nom": "ые",
            "m_gen": "ого",
            "n_gen": "ого",
            "m_dat": "ому",
            "m_ins": "ым",
            "m_prep": "ом",
            "f_obl": "ой",
            "pl_gen": "ых",
            "pl_prep": "ых",
            "pl_dat": "ым",
            "pl_ins": "ыми",
        }
        return prefix + base + endings.get(form, last[-2:])

    return nom


_SUFFIX_TO_FORM: dict[str, str] = {
    "й": "m_nom",
    "ый": "m_nom",
    "ой": "m_nom",
    "ий": "m_nom",
    "я": "f_nom",
    "ая": "f_nom",
    "яя": "f_nom",
    "е": "n_nom",
    "ое": "n_nom",
    "ее": "n_nom",
    "ые": "pl_nom",
    "ие": "pl_nom",
    "го": "m_gen",
    "ого": "m_gen",
    "его": "m_gen",
    "му": "m_dat",
    "ому": "m_dat",
    "ему": "m_dat",
    "м": "m_prep",
    "ом": "m_prep",
    "ем": "m_prep",
    "ым": "m_ins",
    "им": "m_ins",
    "х": "pl_gen",
    "ых": "pl_gen",
    "их": "pl_gen",
    "ми": "pl_ins",
    "ыми": "pl_ins",
    "ими": "pl_ins",
}


def parse_roman(token: str) -> int | None:
    """Конвертирует римское число I..MMMCMXCIX в int, иначе None."""
    if not token or not re.fullmatch(
        r"M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})",
        token,
    ):
        return None
    total = 0
    prev = 0
    for ch in reversed(token):
        val = _ROMAN_VALUES[ch]
        if val < prev:
            total -= val
        else:
            total += val
            prev = val
    return total if total > 0 else None


def normalize_stress_marks(text: str) -> str:
    """Приводит ударения к канону TeraTTS/RUAccent (`+` ПЕРЕД ударной гласной).

    1. Комбинируемый акут U+0301 после гласной (`за́мок`) -> `з+амок`.
    2. Ошибочный `+` ПОСЛЕ гласной перед согласной/концом слова (`за+мок`, `замо+к`) -> `з+амок`, `зам+ок`.
       Корректный `+` перед гласной (`по+езд`, `з+амок`, `+облако`) не затрагивается.
    """
    if "\u0301" in text:
        text = re.sub(rf"([{RUS_VOWELS}])\u0301", r"+\1", text)
    if "+" in text:
        text = re.sub(rf"([{RUS_VOWELS}])\+(?![{RUS_VOWELS}])", r"+\1", text)
    return text


def strip_stress_for_cloud(text: str) -> str:
    """Убирает локальные знаки ударения `+` и U+0301 внутри русских слов перед отправкой в облако.

    Не трогает математический плюс (`2 + 2`) и теги аннотатора (`[pause]`, `<whisper>...</whisper>`).
    """
    if "\u0301" in text:
        text = text.replace("\u0301", "")
    if "+" in text:
        # Плюс перед русской гласной или после русской буквы внутри слова
        text = re.sub(r"(?<=[А-Яа-яЁё])\+(?=[А-Яа-яЁё])", "", text)
        text = re.sub(rf"(?<![\w+])\+(?=[{RUS_VOWELS}][А-Яа-яЁё])", "", text)
        text = re.sub(rf"(?<=[{RUS_VOWELS}])\+(?![\w+])", "", text)
    # Языковые обёртки <ru>...</ru> / <en>...</en>, если они попали в текст книги, в облаке не нужны
    text = re.sub(r"</?(?:ru|en)>", "", text)
    return text


def expand_russian_constructs(text: str, *, expand_numbers: bool = True) -> str:
    """Раскрывает русские сокращения, даты, годы, время, валюты и порядковые наращения.

    При `expand_numbers=True` (локальный ONNX) переводит в слова сложные числовые конструкции
    (годы, даты, время, версии, римские цифры, наращения), чтобы `num2words` не искажал их падеж
    и не терял цифры.
    При `expand_numbers=False` (облако) раскрывает опасные сокращения, символы валют/градусов,
    Markdown и URL, сохраняя обычные числа компактными (кроме лет вида «1995 г.» -> «1995 год»).
    """
    # Мягкие переносы
    text = text.replace("\u00ad", "")

    # 1. Полные даты ДД.ММ.ГГГГ [г.]
    if expand_numbers:
        def _repl_date(m: re.Match[str]) -> str:
            prep = (m.group(1) or "").strip()
            day = int(m.group(2))
            month = int(m.group(3))
            year = int(m.group(4))
            month_word = _MONTHS_GEN.get(month)
            if not month_word or not (1 <= day <= 31):
                return m.group(0)
            day_form = "n_gen" if prep.lower() in {"с", "от", "до", "после", "около", "к"} else "n_nom"
            day_w = ordinal_ru(day, day_form)
            year_w = ordinal_ru(year, "m_gen")
            prefix = f"{prep} " if prep else ""
            return f"{prefix}{day_w} {month_word} {year_w} года"

        text = re.sub(
            r"(?:(?<!\w)(с|от|до|после|около)\s+)?\b(0?[1-9]|[12]\d|3[01])\.(0?[1-9]|1[0-2])\.(\d{4})(?:\s*г(?:\.|ода\b))?",
            _repl_date,
            text,
            flags=re.IGNORECASE,
        )

    # 2. Диапазоны лет «1941–1945 гг.» / «1941-1945 гг.»
    if expand_numbers:
        def _repl_year_range(m: re.Match[str]) -> str:
            prep = (m.group(1) or "").strip()
            y1, y2 = int(m.group(2)), int(m.group(3))
            if prep.lower() in {"в", "во"}:
                return f"{prep} {ordinal_ru(y1, 'm_prep')} — {ordinal_ru(y2, 'm_prep')} годах"
            return f"{ f'{prep} ' if prep else '' }{ordinal_ru(y1, 'm_nom')} — {ordinal_ru(y2, 'm_nom')} годы"

        text = re.sub(
            r"(?:(?<!\w)(в|во)\s+)?\b(1\d{3}|20\d{2})\s*[-–—]\s*(1\d{3}|20\d{2})\s*(?:гг\.?|годах\b|годы\b)",
            _repl_year_range,
            text,
            flags=re.IGNORECASE,
        )

    # 3. Годы с предлогами и «г.» / «году» / «года» / «год» («в 1995 г.», «до 2026 г.», «1995 г.»)
    def _repl_year(m: re.Match[str]) -> str:
        prep = (m.group(1) or "").strip()
        year_str = m.group(2)
        unit_word = m.group(3)
        following = m.group(4) or ""
        year = int(year_str)
        pl = prep.lower()
        ul = unit_word.lower().rstrip(".")

        # Определяем падеж по явному слову (год/года/году/годом) или по предлогу
        if ul == "году" or pl in {"в", "во", "о", "об"}:
            form, noun = "m_prep", "году"
        elif ul == "года" or pl in {"с", "со", "от", "до", "около", "после", "начала", "конца", "весной", "летом", "осенью", "зимой"}:
            form, noun = "m_gen", "года"
        elif ul == "годом" or pl in {"перед", "между"}:
            form, noun = "m_ins", "годом"
        elif pl in {"к", "ко"}:
            form, noun = "m_dat", "году"
        else:
            form, noun = "m_nom", "год"

        # Сохраняем финальную точку, если дальше идёт конец текста или новое предложение с заглавной буквы
        keep_dot = unit_word.endswith(".") and (not following or bool(re.match(r"^\s+[А-ЯЁA-Z«\"—–-]", following)))
        dot = "." if keep_dot else ""
        prefix = f"{prep} " if prep else ""
        if expand_numbers:
            return f"{prefix}{ordinal_ru(year, form)} {noun}{dot}{following}"
        return f"{prefix}{year_str} {noun}{dot}{following}"

    text = re.sub(
        r"(?:(?<!\w)(в|во|с|со|от|до|к|ко|о|об|около|после|перед)\s+)?"
        r"\b(1[0-9]{3}|20[0-9]{2})\s*(г\.|году\b|года\b|годом\b|год\b)(\s+[^\s]|(?=[^\w\s])|$)",
        _repl_year,
        text,
        flags=re.IGNORECASE,
    )

    # 4. Время ЧЧ:ММ («в 14:30», «09:05»)
    if expand_numbers:
        def _repl_time(m: re.Match[str]) -> str:
            hh = int(m.group(1))
            mm = int(m.group(2))
            h_w = cardinal_ru(hh)
            if mm == 0:
                m_w = "ноль ноль"
            elif mm < 10:
                m_w = f"ноль {cardinal_ru(mm)}"
            else:
                m_w = cardinal_ru(mm)
            return f"{h_w} {m_w}"

        text = re.sub(r"(?<![\d:])\b([01]?\d|2[0-3]):([0-5]\d)\b(?![:\d])", _repl_time, text)

    # 5. Версии («версия 1.0», «v1.2.3») и многоточечные номера («1.2.3»)
    if expand_numbers:
        def _dots_to_words(num_str: str) -> str:
            return " точка ".join(cardinal_ru(int(p)) for p in num_str.split("."))

        text = re.sub(
            r"\b(верси[яиюей]|ver\.?|v)\s*(\d+(?:\.\d+)+)\b",
            lambda m: (
                f"{m.group(1)} {_dots_to_words(m.group(2))}"
                if m.group(1).lower().startswith("верс")
                else f"версия {_dots_to_words(m.group(2))}"
            ),
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"\b(\d+(?:\.\d+){2,})\b",
            lambda m: _dots_to_words(m.group(1)),
            text,
        )
        # Имена файлов вида 2.txt -> «два точка txt» (чтобы точка не разрывала фразу)
        text = re.sub(
            r"\b(\d+)\.(txt|md|fb2|epub|docx|mp3|wav|json|py|exe)\b",
            lambda m: f"{cardinal_ru(int(m.group(1)))} точка {m.group(2)}",
            text,
            flags=re.IGNORECASE,
        )

    # 6. Порядковые числительные с буквенным наращением («1-я», «5-го», «90-е», «2026-м»)
    if expand_numbers:
        def _repl_ordinal_suffix(m: re.Match[str]) -> str:
            num = int(m.group(1))
            suf = m.group(2).lower()
            if num == 0 and suf == "е":
                return "нулевые"
            if num in {10, 20, 30, 40, 50, 60, 70, 80, 90} and suf == "е":
                return ordinal_ru(num, "pl_nom")
            form = _SUFFIX_TO_FORM.get(suf)
            if not form:
                return m.group(0)
            return ordinal_ru(num, form)

        text = re.sub(
            r"\b(\d{1,4})-(й|ый|ой|ий|я|ая|яя|е|ое|ее|ые|ие|го|ого|его|му|ому|ему|м|ом|ем|ым|им|х|ых|их|ми|ыми|ими)\b",
            _repl_ordinal_suffix,
            text,
            flags=re.IGNORECASE,
        )

    # 7. Римские цифры в явных русских контекстах («в XXI веке», «Глава IV», «Пётр I»)
    if expand_numbers:
        # а) «в XXI веке» / «XIX века» / «XXI век»
        def _repl_roman_century(m: re.Match[str]) -> str:
            prep = (m.group(1) or "").strip()
            rom = m.group(2)
            noun = m.group(3)
            val = parse_roman(rom)
            if val is None or val > 40:
                return m.group(0)
            nl = noun.lower().rstrip(".")
            pl = prep.lower()
            if nl in {"веке", "столетии"} or (nl in {"в", "в."} and pl in {"в", "во"}):
                form, out_noun = "m_prep", ("столетии" if "столет" in nl else "веке")
            elif nl in {"века", "столетия"} or (nl in {"в", "в."} and pl in {"с", "до", "от", "около", "конца", "начала"}):
                form, out_noun = "m_gen", ("столетия" if "столет" in nl else "века")
            elif nl in {"веком", "столетием"}:
                form, out_noun = "m_ins", ("столетием" if "столет" in nl else "веком")
            elif nl in {"веку", "столетию"}:
                form, out_noun = "m_dat", ("столетию" if "столет" in nl else "веку")
            else:
                form, out_noun = "m_nom", ("столетие" if "столет" in nl else "век")
            prefix = f"{prep} " if prep else ""
            return f"{prefix}{ordinal_ru(val, form)} {out_noun}"

        text = re.sub(
            r"(?:(?<!\w)(в|во|с|до|от|около|начала|конца)\s+)?"
            r"\b([IVXL]{1,7})\s+(века\b|веке\b|веку\b|веком\b|век\b|столетия\b|столетии\b|столетие\b|в\.)",
            _repl_roman_century,
            text,
        )

        # б) «Глава IV», «Том II», «Часть III»
        def _repl_section_roman(m: re.Match[str]) -> str:
            word = m.group(1)
            rom = m.group(2)
            val = parse_roman(rom)
            form = _SECTION_WORDS.get(word.lower())
            if val is None or not form:
                return m.group(0)
            return f"{word} {ordinal_ru(val, form)}"

        sec_alt = "|".join(_SECTION_WORDS.keys())
        text = re.sub(
            rf"\b({sec_alt})\s+([IVXLCDM]{{1,7}})\b",
            _repl_section_roman,
            text,
            flags=re.IGNORECASE,
        )

        # в) Монархи «Пётр I», «Екатерина II» (в им. п.)
        def _repl_monarch_roman(m: re.Match[str]) -> str:
            name = m.group(1)
            rom = m.group(2)
            val = parse_roman(rom)
            if val is None or val > 30:
                return m.group(0)
            nl = name.lower()
            if nl in _MONARCH_FEM:
                return f"{name} {ordinal_ru(val, 'f_nom').capitalize()}"
            if nl in _MONARCH_MASC:
                return f"{name} {ordinal_ru(val, 'm_nom').capitalize()}"
            return m.group(0)

        text = re.sub(r"\b([А-ЯЁ][а-яё]+)\s+([IVX]{1,6})\b", _repl_monarch_roman, text)

    # 8. Валюты и знаки ($, €, ₽, ₴, £, руб., грн., °C, %, №, §, +)
    def _num_int_for_plural(raw_num: str) -> tuple[str, int, bool]:
        clean = raw_num.replace(" ", "").replace("\xa0", "")
        is_frac = ("," in clean) or ("." in clean and len(clean.split(".")[-1]) != 3)
        val_f = float(clean.replace(",", ".")) if clean else 0.0
        return raw_num, int(round(val_f)), is_frac

    def _currency_after(m: re.Match[str], one: str, few: str, many: str, frac_word: str) -> str:
        raw_num, n, is_frac = _num_int_for_plural(m.group(1))
        word = frac_word if is_frac else plural_ru(n, one, few, many)
        return f"{raw_num} {word}"

    # Префиксные валюты: $100, €50, £20
    text = re.sub(
        r"\$\s*(\d+(?:[.,]\d+)?)",
        lambda m: _currency_after(m, "доллар", "доллара", "долларов", "доллара"),
        text,
    )
    text = re.sub(
        r"€\s*(\d+(?:[.,]\d+)?)",
        lambda m: f"{m.group(1)} евро",
        text,
    )
    text = re.sub(
        r"£\s*(\d+(?:[.,]\d+)?)",
        lambda m: _currency_after(m, "фунт", "фунта", "фунтов", "фунта"),
        text,
    )
    # Постфиксные валюты: 100 $, 50 €, 100 ₽, 100 руб., 500 ₴, 500 грн.
    text = re.sub(
        r"(\d+(?:[.,]\d+)?)\s*\$",
        lambda m: _currency_after(m, "доллар", "доллара", "долларов", "доллара"),
        text,
    )
    text = re.sub(r"(\d+(?:[.,]\d+)?)\s*€", r"\1 евро", text)
    text = re.sub(
        r"(\d+(?:[.,]\d+)?)\s*£",
        lambda m: _currency_after(m, "фунт", "фунта", "фунтов", "фунта"),
        text,
    )
    text = re.sub(
        r"(\d+(?:[.,]\d+)?)\s*(?:₽|руб\.(?!\s*[А-ЯЁ])|руб\b)",
        lambda m: _currency_after(m, "рубль", "рубля", "рублей", "рубля"),
        text,
    )
    text = re.sub(
        r"(\d+(?:[.,]\d+)?)\s*(?:₴|грн\.(?!\s*[А-ЯЁ])|грн\b)",
        lambda m: _currency_after(m, "гривна", "гривны", "гривен", "гривны"),
        text,
    )

    # Градусы: -5°C / -5 °С (лат. C и кир. С!) / 70°F / 45°
    text = re.sub(
        r"([-−]?\d+(?:[.,]\d+)?)\s*°\s*[CС]\b",
        lambda m: _currency_after(m, "градус Цельсия", "градуса Цельсия", "градусов Цельсия", "градуса Цельсия"),
        text,
    )
    text = re.sub(
        r"([-−]?\d+(?:[.,]\d+)?)\s*°\s*F\b",
        lambda m: _currency_after(m, "градус Фаренгейта", "градуса Фаренгейта", "градусов Фаренгейта", "градуса Фаренгейта"),
        text,
    )
    text = re.sub(
        r"([-−]?\d+(?:[.,]\d+)?)\s*°",
        lambda m: _currency_after(m, "градус", "градуса", "градусов", "градуса"),
        text,
    )

    # Проценты: 15% и 15,5%
    text = re.sub(
        r"(\d+(?:[.,]\d+)?)\s*%",
        lambda m: _currency_after(m, "процент", "процента", "процентов", "процента"),
        text,
    )

    # Знаки № и §
    text = re.sub(r"№\s*(\d+)", r"номер \1", text)
    text = re.sub(r"§\s*(\d+)", r"параграф \1", text)

    # Специальные технические записи («C++») и математический плюс вне слов
    text = re.sub(r"\bC\+\+(?!\w)", "Си плюс плюс", text)
    text = re.sub(r"(\d)\s*\+\s*(\d)", r"\1 плюс \2", text)
    text = re.sub(r"(?<=\s)\+(?=\s)", "плюс", text)

    # 9. Безопасные единицы измерения (с правильным склонением, НЕ задевая «г.» = год и «1-я»)
    _SAFE_UNITS: dict[str, tuple[str, str, str, str]] = {
        "мл": ("миллилитр", "миллилитра", "миллилитров", "миллилитра"),
        "кг": ("килограмм", "килограмма", "килограммов", "килограмма"),
        "мг": ("миллиграмм", "миллиграмма", "миллиграммов", "миллиграмма"),
        "км": ("километр", "километра", "километров", "километра"),
        "см": ("сантиметр", "сантиметра", "сантиметров", "сантиметра"),
        "мм": ("миллиметр", "миллиметра", "миллиметров", "миллиметра"),
        "кб": ("килобайт", "килобайта", "килобайт", "килобайта"),
        "мб": ("мегабайт", "мегабайта", "мегабайт", "мегабайта"),
        "гб": ("гигабайт", "гигабайта", "гигабайт", "гигабайта"),
        "гц": ("герц", "герца", "герц", "герца"),
        "кгц": ("килогерц", "килогерца", "килогерц", "килогерца"),
        "мгц": ("мегагерц", "мегагерца", "мегагерц", "мегагерца"),
    }

    def _repl_safe_unit(m: re.Match[str]) -> str:
        raw_num, n, is_frac = _num_int_for_plural(m.group(1))
        forms = _SAFE_UNITS[m.group(2).lower()]
        word = forms[3] if is_frac else plural_ru(n, forms[0], forms[1], forms[2])
        return f"{raw_num} {word}"

    unit_keys = "|".join(_SAFE_UNITS.keys())
    text = re.sub(
        rf"\b(\d+(?:[.,]\d+)?)\s+({unit_keys})\b(?!\.)",
        _repl_safe_unit,
        text,
        flags=re.IGNORECASE,
    )
    # Однобуквенные «г» (граммы) и «л» (литры) — ТОЛЬКО через пробел, БЕЗ точки и для чисел <= 5000 без вида 19xx/20xx
    def _repl_g_l(m: re.Match[str]) -> str:
        raw_num, n, is_frac = _num_int_for_plural(m.group(1))
        u = m.group(2)
        if u == "г":
            word = "грамма" if is_frac else plural_ru(n, "грамм", "грамма", "граммов")
        else:
            word = "литра" if is_frac else plural_ru(n, "литр", "литра", "литров")
        return f"{raw_num} {word}"

    text = re.sub(r"\b(\d+(?:[.,]\d+)?)\s+([гл])\b(?![.\-])", _repl_g_l, text)

    # 10. Общеупотребительные русские сокращения (чтобы точка не создавала ложный конец предложения)
    text = re.sub(r"\bи\s+т\.\s*д\.(?!\s*[А-ЯЁ])", "и так далее", text)
    text = re.sub(r"\bи\s+т\.\s*п\.(?!\s*[А-ЯЁ])", "и тому подобное", text)
    text = re.sub(r"\bт\.\s*е\.", "то есть", text, flags=re.IGNORECASE)
    text = re.sub(r"\bт\.\s*к\.", "так как", text, flags=re.IGNORECASE)
    text = re.sub(r"\bт\.\s*н\.", "так называемый", text, flags=re.IGNORECASE)
    text = re.sub(r"\bи\s+др\.(?!\s*[А-ЯЁ])", "и другие", text)
    text = re.sub(r"\bи\s+пр\.(?!\s*[А-ЯЁ])", "и прочее", text)

    # «в г. Москве» / «г. Москва» / «ул. Ленина» / «проф. Преображенский»
    text = re.sub(r"\b(в|во)\s+г\.\s+(?=[А-ЯЁ])", r"\1 городе ", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(из|до|от|около|у)\s+г\.\s+(?=[А-ЯЁ])", r"\1 города ", text, flags=re.IGNORECASE)
    text = re.sub(r"\bг\.\s+(?=[А-ЯЁ][а-яё]{2,})", "город ", text)
    text = re.sub(r"\bул\.\s+(?=[А-ЯЁ0-9])", "улица ", text)
    text = re.sub(r"\bпроф\.\s+(?=[А-ЯЁ])", "профессор ", text)
    text = re.sub(r"\bакад\.\s+(?=[А-ЯЁ])", "академик ", text)
    text = re.sub(r"\b(?:д-р|док\.)\s+(?=[А-ЯЁ])", "доктор ", text)
    text = re.sub(r"\bстр\.\s*(?=\d)", "страница ", text, flags=re.IGNORECASE)
    text = re.sub(r"\bрис\.\s*(?=\d)", "рисунок ", text, flags=re.IGNORECASE)

    return text


# Разрешённые эмоциональные теги облачного аннотатора (не удалять при чистке Markdown!)
_ANNOTATOR_PAIRED_RE = re.compile(r"</?(?:whisper|emphasis|soft|fast|slow|stress|forceful)>", re.I)


def prepare_cloud_chunk(text: str) -> str:
    """Лёгкая, безопасная очистка чанка перед отправкой в облачные TTS (Fish, OpenRouter, HeyGen, Reformboss).

    - Удаляет URL-адреса и Markdown-разметку (`#`, `*`, `[текст](url)`), СОХРАНЯЯ квадратные теги
      эмоций/пауз аннотатора (`[pause]`, `[laughs]`, `[тихо]` и `<whisper>...</whisper>`).
    - Раскрывает проблемные русские сокращения («в 1995 г.», «и т. д.», «-5°C», «100 ₽», «50 €», «№ 5»).
    - Удаляет локальные знаки ударения (`+` внутри слов, U+0301) и обёртки `<ru>`/`</ru>`,
      которые вызывают чтение слова «плюс» или артефакты в облачных движках.
    """
    if not text or not text.strip():
        return text

    # Удаляем голые URL
    text = re.sub(r"https?://[^\s<>)\]]+", "", text)
    text = re.sub(r"\bwww\.[^\s<>)\]]+", "", text)

    # Markdown-ссылки [текст](url) -> текст (не трогает одиночные [pause] без круглых скобок с url)
    text = re.sub(r"\[([^\[\]]+)\]\([^)\n]+\)", r"\1", text)
    # Выделение жирным/курсивом и заголовки в начале строк
    text = re.sub(r"(?m)^\s*#{1,6}\s+", "", text)
    text = re.sub(r"(?m)^\s*>\s?", "", text)
    text = text.replace("**", "").replace("__", "").replace("`", "")

    # Раскрытие русских сокращений, валют, градусов, годов (без принудительного перевода всех чисел в слова)
    if re.search(r"[А-Яа-яЁё]", text):
        text = expand_russian_constructs(text, expand_numbers=False)

    # Удаление локальных знаков ударения + и языковых тегов <ru>/<en>
    text = strip_stress_for_cloud(text)

    # Схлопываем лишние пробелы внутри строк, сохраняя абзацные переносы
    lines = [re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in text.splitlines()]
    return "\n".join(lines).strip()
