import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

NONE = "NONE"
CATEGORIES = ("Goods", "Transport", "Realty", "Services")
DATA = Path(__file__).resolve().parent.parent / "data"


@dataclass(frozen=True)
class Chat:
    chat_id: str
    vertical: str
    messages: tuple
    target: str
    neural: np.ndarray | None = field(default=None, compare=False, repr=False)


def read_chats(split, data=DATA):
    path = Path(data) / f"{split}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Нет файла {path.resolve()}. Положите train.csv, val.csv и test.csv в data/.")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if split != "train" and not frame["chat_id"].is_unique:
        raise ValueError(f"{path}: повторяющиеся chat_id")
    chats = []
    for row in frame.itertuples(index=False):
        messages = tuple((m["side"], m["text"] or "") for m in json.loads(row.payload))
        chats.append(Chat(row.chat_id, row.vertical, messages, getattr(row, "target", NONE)))
    return chats


def clean_train(train, validation):
    held_texts = {chat.messages for chat in validation}
    held_ids = {chat.chat_id for chat in validation}
    unique = dict.fromkeys(c for c in train if c.messages not in held_texts and c.chat_id not in held_ids)
    targets_by_id = {}
    for chat in unique:
        targets_by_id.setdefault(chat.chat_id, set()).add(chat.target)
    return [chat for chat in unique if len(targets_by_id[chat.chat_id]) == 1]


def load(data=DATA):
    train, validation, test = (read_chats(name, data) for name in ("train", "val", "test"))
    return clean_train(train, validation), validation, test


def groups_for(chats):
    parent = {chat.chat_id: chat.chat_id for chat in chats}

    def root(key):
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    first = {}
    for chat in chats:
        first_id = first.setdefault(chat.messages, chat.chat_id)
        parent[root(chat.chat_id)] = root(first_id)
    return [root(chat.chat_id) for chat in chats]
