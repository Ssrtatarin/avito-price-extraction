import re
from dataclasses import dataclass

import numpy as np

from price.data import CATEGORIES, NONE
from price.parser import EXTENSION, MASK, amounts

CUES = {
    "offer": r"\b(?:готов\w*|могу\s+(?:отдать|заплатить|предложить)|за\s*$|бюджет\w*|максимум|заплачу|отдам|предлагаю|заберу|возьму|хотел\w*|рассчитыва\w*|уступ\w*|улож\w*)\b",
    "reference": r"\b(?:купил\w*|наш[её]л\w*|продал\w*|раньше|стоил\w*|друг\w*|средн\w*\s+цен\w*|в\s+объявлении|у\s+вас)\b",
    "reject": r"\b(?:дорого|не\s+(?:могу|готов\w*|потяну)|отказ\w*|дороже|перебор)\b",
    "extra_cost": r"\b(?:достав\w*|скидк\w*|доплат\w*|залог\w*|комисси\w*|торг\s+на)\b",
    "price_prompt": r"\b(?:бюджет\w*|за\s+сколько|сколько\s+(?:хотите|денег|готовы|дадите)|какую\s+(?:сумму|цену)|предлагайте|цена)\b",
    "specification": r"\b(?:площад\w*|вес\w*|пробег\w*|штук\w*|квадрат\w*|метр\w*|гб|кг|шт|км|год\w*|время)\b",
    "agree": r"\b(?:договорились|соглас\w*|подход\w*|устраива\w*|по\s+рукам|забирайте)\b",
}
CUES = {key: re.compile(pattern, re.I) for key, pattern in CUES.items()}


def clean_text(text):
    return " ".join(re.sub(r"\d+", "#", MASK.sub(" ", text.lower())).split())


def relation(value, previous):
    if previous is None:
        return [0, 0, 0, 0]
    ratio = np.log1p(value) - np.log1p(previous.value)
    alternate = ratio
    if 0 < value < 1000 and previous.scale > 1:
        alternate = np.log1p(value * previous.scale) - np.log1p(previous.value)
    return [1, ratio, alternate, value == previous.value]


SPEC_NEAR = re.compile(r"(?:пробег\w*|площад\w*|вес\w*|объ[её]м\w*|размер\w*|рост\w*|возраст\w*|год\w*|этаж\w*|комнат\w*|км|кв\.?|м2|мощност\w*|л\.?с\.?|до|от|через|на)\W{0,3}$", re.I)
OFFER_ANY = re.compile(CUES["offer"].pattern.replace("|за\\s*$", ""), re.I)


def binding_features(chat, event, buyer, sellers, message, left, right, same_message):
    cues = list(OFFER_ANY.finditer(left))
    gap = event.start - cues[-1].end() if cues else -1
    between = sum(cues[-1].end() <= a.start < event.start for a in same_message) if cues else -1
    after_cue = OFFER_ANY.search(right[:40])
    near = left[-25:]
    msg_vals = [a.value for a in same_message if not a.quantity]
    buy_vals = [a.value for a in buyer if not a.quantity] or [event.value]
    sell_vals = [a.value for a in sellers if not a.quantity]
    seller_max = max(sell_vals) if sell_vals else 0
    later_buyer = [a for a in buyer if a.turn > event.turn and not a.quantity]
    return [
        gap, min(gap, 200) if gap >= 0 else 999, between, between == 0, bool(after_cue),
        after_cue.start() if after_cue else -1,
        bool(SPEC_NEAR.search(near)),
        event.value == max(msg_vals) if msg_vals else 0, event is same_message[-1],
        np.log1p(event.value) - np.log1p(max(buy_vals)),
        np.log1p(event.value) - np.log1p(seller_max) if seller_max else 0,
        event.value < seller_max if seller_max else -1,
        len(later_buyer), any(a.value > event.value for a in later_buyer),
        bool(re.search(r"\d\s*$", left)), bool(re.match(r"\s*[-–—]\s*\d", right)),
    ]


def event_features(chat, event, buyer, sellers):
    turn, value = event.turn, event.value
    message = chat.messages[turn][1]
    left, right = message[:event.start], message[event.end:]
    before = re.split(r"[,;!?\n]", left[-90:])[-1]
    after = re.split(r"[,;!?\n]", right[:90])[0]
    last_sellers = [text for side, text in chat.messages[max(0, turn - 6):turn] if side]
    next_sellers = [text for side, text in chat.messages[turn + 1:turn + 5] if side]
    prior_buy = [a for a in buyer if a.turn < turn and not a.quantity]
    prior_sells = [a for a in sellers if a.turn < turn and not a.quantity]
    next_sells = [a for a in sellers if a.turn > turn and not a.quantity]
    same_message = [a for a in buyer if a.turn == turn]
    other_values = [a.value for a in buyer if a is not event and not a.quantity]
    earliest = last_sellers[-1] if last_sellers else ""
    reply = next_sellers[0] if next_sellers else ""

    numeric = [
        *[chat.vertical == name for name in CATEGORIES],
        np.log1p(value), np.log10(event.scale), event.currency, event.quantity,
        event.lower, event.upper, len(event.spans), len(message), len(left), len(right),
        len(chat.messages), turn, len(chat.messages) - turn - 1, len(buyer), len(sellers),
        len(same_message), len(other_values), sum(v > value for v in other_values),
        sum(v == value for v in other_values), not left.strip(), not right.strip(" .!?"),
        "?" in message, 1950 <= value <= 2035, value % 10 == 0,
        sum(a.start < event.start for a in same_message), sum(a.start > event.start for a in same_message),
        *relation(value, prior_buy[-1] if prior_buy else None),
        *relation(value, prior_sells[-1] if prior_sells else None),
        *relation(value, next_sells[0] if next_sells else None),
    ]
    numeric += [bool(pattern.search(context))
                for context in (before, after, earliest[-150:], reply[:150])
                for pattern in CUES.values()]
    previous = chat.messages[turn-1] if turn else (False, "")
    following = chat.messages[turn+1] if turn+1 < len(chat.messages) else (False, "")

    def role(message):
        side, text = message
        return f"{'продавец' if side else 'покупатель'} {clean_text(text)[:100]}"

    views = (
        f"{clean_text(left)[-75:]} @ {clean_text(right)[:75]}",
        f"{role(previous)} | продавец {clean_text(earliest)[-95:]} | {role(following)}",
    )
    numeric += binding_features(chat, event, buyer, sellers, message, left, right, same_message)
    numeric += context_features(chat, event, sellers)
    return numeric, views


MONTHS = r"(?:январ|феврал|март|апрел|ма[яй]|июн|июл|август|сентябр|октябр|ноябр|декабр)"
DATE_RIGHT = re.compile(rf"^\s*(?:[-–]\s*\d{{1,2}}(?!\d)(?!\s*(?:к|т|тыс|р|руб|₽))|(?:-?го\s+)?{MONTHS}|числ|:\d\d|[.]\d\d[.]|\s*(?:час|утра|вечера|ночи|дня)\b|\s*(?:м2|м²|кв|квадрат|метр|шт|человек|чел|мешк|этаж|км|кг|минут|дн|сут|ночь|ноч))", re.I)
DATE_LEFT = re.compile(r"(?:\b(?:к|в|до|с|после|на)\s*|\b(?:числа|дата|время)\s*)$", re.I)
OTHER_PRICE = re.compile(r"предлагают|предложили|дают|дали|нашл|нашёл|нашел|у\s+других|в\s+магазине|обычно|рынок|рыночн|стоит|стоил|стоят|покупал|купил|брал|брала|продают|просят|видел|объявлени|написано|указан|говорят|сказали", re.I)


def context_features(chat, event, sellers):
    msg = chat.messages[event.turn][1]
    left, right = msg[:event.start].lower(), msg[event.end:].lower()
    seller_values = {a.value for a in sellers if not a.quantity}
    return [
        bool(DATE_RIGHT.search(right[:25])), bool(DATE_LEFT.search(left[-12:])) and event.value <= 31,
        event.value <= 31, event.value <= 24 and bool(DATE_LEFT.search(left[-12:])),
        bool(OTHER_PRICE.search(left[-60:])), bool(OTHER_PRICE.search(right[:40])),
        bool(OTHER_PRICE.search(left[-25:])),
        event.value in seller_values, any(abs(event.value - v) <= 0.02 * v for v in seller_values),
    ]


def span_features(event, text, start, end):
    raw = text[start:end]
    digits = re.sub(r"\D", "", raw)
    return [
        len(raw), len(digits), len(re.findall(r"\d+", raw)), len(digits) - len(digits.rstrip("0")),
        raw.isdecimal(), raw.endswith("."), bool(re.search(r"\d[.,]\d", raw)),
        any(c in raw for c in ("₽", "$", "€")), any(c.isspace() for c in raw),
        start - event.start, end - event.end, end == len(text),
        bool(re.match(r"[ \t]*[,.!?;)]", text[end:])),
        bool(EXTENSION.search(raw)), bool(re.search(r"[-–—−]", raw)),
    ]


@dataclass
class Candidates:
    chats: list
    event_values: np.ndarray
    event_views: list
    event_labels: np.ndarray
    event_owner: np.ndarray
    span_values: np.ndarray
    span_event: np.ndarray
    span_owner: np.ndarray
    span_text: list
    span_labels: np.ndarray


def candidates(chats):
    event_values, event_views, event_labels, event_owner = [], [], [], []
    span_values, span_event, span_owner, span_text, span_labels = [], [], [], [], []
    for owner, chat in enumerate(chats):
        buyer, sellers = [], []
        for turn, (side, text) in enumerate(chat.messages):
            (sellers if side else buyer).extend(amounts(text, turn))
        for event in buyer:
            message = chat.messages[event.turn][1]
            features, views = event_features(chat, event, buyer, sellers)
            event_id = len(event_values)
            hit = False
            for start, end in event.spans:
                raw = message[start:end]
                label = chat.target != NONE and raw == chat.target
                hit |= label
                span_values.append(span_features(event, message, start, end))
                span_event.append(event_id)
                span_owner.append(owner)
                span_text.append(raw)
                span_labels.append(label)
            event_values.append(features)
            event_views.append(views)
            event_labels.append(hit)
            event_owner.append(owner)
    event_values = np.asarray(event_values, dtype=np.float32)
    if chats and chats[0].neural is not None:
        neural = np.concatenate([c.neural for c in chats])
        event_values = np.column_stack((event_values, neural)).astype(np.float32)
    return Candidates(chats, event_values, event_views, np.asarray(event_labels), np.asarray(event_owner),
                      np.asarray(span_values, dtype=np.float32), np.asarray(span_event), np.asarray(span_owner),
                      span_text, np.asarray(span_labels))
