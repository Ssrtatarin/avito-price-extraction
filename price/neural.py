from dataclasses import replace
from pathlib import Path

import numpy as np

from price.parser import buyer_amounts

FEATURES = Path(__file__).resolve().parent.parent / "features"

WINDOW = "e5_window"
DIALOG = ("e5_dialog_s42", "e5_dialog_s7", "e5_dialog_s13")
LISTWISE = (
    ("e5_listwise_s42", "e5_listwise_s7", "e5_listwise_s13"),
    ("e5_large_listwise",),
    ("qwen7b_listwise",),
)


def logit(p):
    return np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))


def gap_to_best(values, counts):
    best = [part.max() if len(part) else 0 for part in np.split(values, np.cumsum(counts)[:-1])]
    return values - np.repeat(best, counts)


def load(name, split, folder=FEATURES):
    return np.load(Path(folder) / f"{name}_{split}.npy")


def pointwise_columns(split, counts, folder=FEATURES):
    window = load(WINDOW, split, folder).astype(np.float32)
    dialog = np.mean([load(name, split, folder) for name in DIALOG], axis=0)
    p = np.where(np.isnan(window), dialog, (window + dialog) / 2)
    value = logit(p)
    return np.column_stack((value, gap_to_best(value, counts)))


def listwise_columns(names, split, counts, folder=FEATURES):
    event = np.mean([load(name, split, folder) for name in names], axis=0)
    none = np.mean([load(f"{name}_none", split, folder) for name in names], axis=0)
    value = logit(event)
    owner = np.repeat(np.arange(len(counts)), counts)
    return np.column_stack((value, gap_to_best(value, counts), logit(none)[owner]))


def attach(chats, split, folder=FEATURES):
    counts = [len(buyer_amounts(chat)) for chat in chats]
    columns = [pointwise_columns(split, counts, folder)]
    columns += [listwise_columns(names, split, counts, folder) for names in LISTWISE]
    table = np.column_stack(columns).astype(np.float32)
    if len(table) != sum(counts):
        raise ValueError(f"{split}: {len(table)} строк признаков на {sum(counts)} событий")
    parts = np.split(table, np.cumsum(counts)[:-1])
    return [replace(chat, neural=part) for chat, part in zip(chats, parts, strict=True)]
