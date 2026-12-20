import re
from dataclasses import dataclass, replace

MASK = re.compile(r"<[^<>\n]{1,80}>|\\u[0-9a-fA-F]{4}")
SPACE = r"[ \t\u00a0\u202f\u2009]"
DIGITS = rf"(?:\d{{4}}(?:{SPACE}\d{{3}})+(?!\d)|\d{{1,3}}(?:(?:{SPACE}|[.'’])\d{{3}})+(?:[.,]\d+)?|\d+(?:[.,'’]\d+)*)"
TOKENS = re.compile(rf"{DIGITS}|[^\W\d_]+|[^\s]")
JOINER = re.compile(r"\s*(?:[-–—−]|до|или)\s*\Z", re.I)

SCALE = dict.fromkeys("к k т тр тыс тысяча тысячи тысячу тысяч тысч тыщ тыщу тыщи тыр тис косарь косаря".split(), 1000)
SCALE.update(dict.fromkeys("м мл млн мил миллион миллиона миллионов лям ляма лямов кк kk мильон".split(), 1_000_000))
CURRENCY = set("₽ р p руб рубл рубль рубля рублей рубли rub $ usd доллар долларов доллара € eur евро дирхам дирхамов тенге".split())
WORD = {
    "один": 1, "одну": 1, "одна": 1, "два": 2, "две": 2, "три": 3, "четыре": 4, "пять": 5,
    "шесть": 6, "семь": 7, "восемь": 8, "девять": 9, "десять": 10, "одиннадцать": 11,
    "двенадцать": 12, "тринадцать": 13, "четырнадцать": 14, "пятнадцать": 15, "шестнадцать": 16,
    "семнадцать": 17, "восемнадцать": 18, "девятнадцать": 19, "двадцать": 20, "тридцать": 30,
    "сорок": 40, "пятьдесят": 50, "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80,
    "девяносто": 90, "сто": 100, "двести": 200, "триста": 300, "четыреста": 400, "пятьсот": 500,
    "шестьсот": 600, "семьсот": 700, "восемьсот": 800, "девятьсот": 900, "сотен": 100,
    "сотка": 100, "сотку": 100, "сотню": 100, "полтора": 1.5, "полторы": 1.5, "пару": 2,
    "полтинник": 50, "пятихатку": 500, "полмиллиона": 500_000, "пятёрку": 5,
}
FUSED = {s + c: (s, c) for s in SCALE for c in CURRENCY if c.isalpha()}
QUANTITY = re.compile(
    r"^\s*(?:%|м[²³23]|кв\.?\s*м\b|шт\w*\b|гб\b|кг\b|км\b|м\b|см\b|л\b|"
    r"час\w*\b|минут\w*\b|человек\w*\b|год\w*\b|лет\b|дн[ея]\w*\b|соток\b)", re.I
)
EXTENSION = re.compile(
    r"(?:\s*/\s*(?:мес\.?|час|сут\w*|шт\.?)|\s+(?:в месяц|за сутки|за квадрат|на руки|наличными))\b", re.I
)


@dataclass(frozen=True)
class Amount:
    turn: int
    start: int
    end: int
    value: float
    scale: int
    currency: bool
    quantity: bool
    spans: tuple
    lower: bool = False
    upper: bool = False


def number_value(raw, scaled=False):
    clean = re.sub(SPACE, "", raw)
    if re.fullmatch(r"\d{1,3}(?:[.'’,]\d{3})+", clean) and not (scaled and clean.count(",") == 1):
        return float(re.sub(r"\D", "", clean))
    parts = re.split(r"[.,'’]", clean)
    return float(clean if len(parts) == 1 else "".join(parts[:-1]) + "." + parts[-1])


def read_atom(tokens, i, text):
    raw = tokens[i][0].lower()
    if raw[0].isdecimal():
        return i + 1, number_value(raw), [tokens[i].end()]
    if raw in SCALE and len(raw) > 2 and raw not in WORD:
        return i + 1, float(SCALE[raw]), [tokens[i].end()]
    if raw not in WORD:
        return None
    end, value, last = i + 1, WORD[raw], WORD[raw]
    while end < min(len(tokens), i + 4):
        part = WORD.get(tokens[end][0].lower())
        gap = text[tokens[end - 1].end():tokens[end].start()]
        if not gap or gap.strip(" \t\u00a0\u202f"):
            break
        if part == 100 and tokens[end][0].lower() == "сотен" and 1 <= value < 10:
            value *= 100
        elif part is not None and 0 < part < last:
            value += part
        else:
            break
        last = part
        end += 1
    return end, float(value), [t.end() for t in tokens[i:end]]


def suffix(tokens, start, text, number_end):
    i, scale, currency, ends = start, 1, False, []
    if i >= len(tokens) or "\n" in text[number_end:tokens[i].start()]:
        return i, scale, currency, ends
    word = tokens[i][0].lower()
    if word in FUSED:
        scale_word, _ = FUSED[word]
        return i + 1, SCALE[scale_word], True, [tokens[i].start() + len(scale_word), tokens[i].end()]
    if word in SCALE and not (word == "м" and QUANTITY.match(text[number_end:])):
        scale = SCALE[word]
        ends.append(tokens[i].end())
        i += 1
        if i < len(tokens) and text[ends[-1]:tokens[i].end()] == ".":
            ends.append(tokens[i].end())
            i += 1
    if i < len(tokens) and tokens[i][0].lower() in CURRENCY:
        gap = text[(ends[-1] if ends else number_end):tokens[i].start()]
        if "\n" not in gap:
            currency = True
            ends.append(tokens[i].end())
            i += 1
            if i < len(tokens) and text[ends[-1]:tokens[i].end()] == ".":
                ends.append(tokens[i].end())
                i += 1
    return i, scale, currency, ends


def amounts(text, turn):
    clean = MASK.sub(lambda m: "\x01" * len(m[0]), text)
    tokens = list(TOKENS.finditer(clean))
    result = []
    i = 0
    while i < len(tokens):
        parsed = read_atom(tokens, i, clean)
        if parsed is None:
            i += 1
            continue
        j, value, ends = parsed
        start, number_end = tokens[i].start(), ends[-1]
        end_token, scale, currency, tail = suffix(tokens, j, clean, number_end)
        if scale > 1 and tokens[i][0][0].isdecimal() and len(ends) == 1:
            value = number_value(tokens[i][0], scaled=True)
        value *= scale
        core_word = tokens[i][0].lower()
        if core_word in SCALE and len(core_word) > 2 and not tail:
            scale = SCALE[core_word]
        end = tail[-1] if tail else number_end
        if scale == 1_000_000 and not currency and end_token < len(tokens):
            rest = read_atom(tokens, end_token, clean)
            gap = clean[end:tokens[end_token].start()]
            if rest and gap and gap.isspace() and "\n" not in gap and 10 <= rest[1] < 1000 and rest[1].is_integer():
                next_token, remainder_scale, remainder_currency, remainder_ends = suffix(tokens, rest[0], clean, rest[2][-1])
                if remainder_scale <= 1000:
                    value += rest[1] * (remainder_scale if remainder_currency else 1000)
                    tail += rest[2] + remainder_ends
                    end, end_token, currency = tail[-1], next_token, remainder_currency
        starts = [start]
        if i and tokens[i-1][0] in {"₽", "$", "€"} and "\n" not in clean[tokens[i-1].end():start]:
            starts.insert(0, tokens[i-1].start())
            currency = True
        if i and tokens[i-1][0].lower() in {"тысяч", "тыщ"} and j == i + 1 and core_word[0].isdecimal():
            previous = tokens[i-1].start()
            if result and previous == result[-1].start and not tail:
                prior = result.pop()
                starts.insert(0, previous)
                scale = prior.scale
                value *= scale
        extension = EXTENSION.match(clean, end)
        options = ends + tail + ([extension.end()] if extension else [])
        if not tail:
            mega = re.match(r"[ \t]{0,2}м\b(?![²³23])", clean[number_end:])
            if mega and value < 100:
                options.append(number_end + mega.end())
        spans = tuple(dict.fromkeys((a, b) for a in starts for b in options))
        result.append(Amount(turn, starts[0], end, min(value, 1e12), scale, currency,
                             bool(QUANTITY.match(clean[number_end:])), spans))
        i = end_token
    for i in range(1, len(result)):
        low, high = result[i-1], result[i]
        if JOINER.fullmatch(clean[low.end:high.start]):
            low_value = low.value * high.scale if low.scale == 1 and low.value < 1000 and high.scale > 1 else low.value
            result[i-1] = replace(low, lower=True, value=low_value)
            spans = tuple(dict.fromkeys((*high.spans, (low.start, high.end))))
            result[i] = replace(high, upper=True, spans=spans)
    return result


def buyer_amounts(chat):
    return [a for turn, (side, text) in enumerate(chat.messages) if not side for a in amounts(text, turn)]
