import random
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from price import data
from price.neural import FEATURES
from price.parser import buyer_amounts

WHO = {False: "Покупатель", True: "Продавец"}
SPLITS = ("train", "val", "test")


def norm(text):
    return " ".join(text.split())


def splits():
    return dict(zip(SPLITS, data.load()))


def events(chat):
    return [(a.turn, min(s for s, _ in a.spans), max(e for _, e in a.spans)) for a in buyer_amounts(chat)]


def cores(chat):
    return [(a.turn, a.start, a.end) for a in buyer_amounts(chat)]


def event_labels(chat):
    return np.array([chat.target != data.NONE and any(chat.messages[a.turn][1][s:e] == chat.target for s, e in a.spans)
                     for a in buyer_amounts(chat)], dtype=bool)


def chat_groups(chats):
    return np.asarray(data.groups_for(chats))


def folds(groups, n_folds):
    return list(GroupKFold(n_folds).split(np.arange(len(groups)), groups=groups))


def length_batches(lengths, bs, rng):
    idx = list(range(len(lengths)))
    rng.shuffle(idx)
    out = []
    for c in range(0, len(idx), bs * 50):
        chunk = sorted(idx[c:c + bs * 50], key=lambda i: lengths[i])
        out += [chunk[i:i + bs] for i in range(0, len(chunk), bs)]
    rng.shuffle(out)
    return out


def save(name, split, event_probs, none_probs=None, folder=FEATURES):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / f"{name}_{split}.npy", np.asarray(event_probs, dtype=np.float32))
    if none_probs is not None:
        np.save(folder / f"{name}_none_{split}.npy", np.asarray(none_probs, dtype=np.float32))


def seed_everything(seed):
    import torch

    torch.manual_seed(seed)
    return random.Random(seed)
