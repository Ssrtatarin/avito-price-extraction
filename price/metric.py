import numpy as np

from price.data import CATEGORIES, NONE


def counts(gold, predicted):
    predicted_any, expected = predicted != NONE, gold != NONE
    correct = int(((predicted == gold) & expected).sum())
    total = int(predicted_any.sum() + expected.sum())
    return {"F1": 2 * correct / total if total else 0.0, "predicted": int(predicted_any.sum()),
            "expected": int(expected.sum()), "exact": correct}


def score_by_category(gold, vertical, predicted):
    return {name: counts(gold[vertical == name], predicted[vertical == name]) for name in CATEGORIES}


def macro_f1(gold, vertical, predicted):
    return float(np.mean([row["F1"] for row in score_by_category(gold, vertical, predicted).values()]))


def gold_and_vertical(chats):
    return np.asarray([c.target for c in chats], dtype=object), np.asarray([c.vertical for c in chats])
