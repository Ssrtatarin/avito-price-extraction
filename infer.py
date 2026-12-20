import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from price import neural
from price.data import DATA, NONE, load
from price.features import candidates
from price.metric import gold_and_vertical, score_by_category
from price.ranker import SCORERS, apply_thresholds, best_span, cross_validate, select

SEEDS = (42, 7, 2024)


def averaged_scores(train, predict_sets, skip, seeds):
    total = None
    for seed in seeds:
        train_data, oof, (val_scores, test_scores) = cross_validate(train, predict_sets, seed, skip)
        current = [oof, val_scores, test_scores]
        total = current if total is None else [{k: a[k] + c[k] for k in a} for a, c in zip(total, current)]
    return train_data, [{k: v / len(seeds) for k, v in part.items()} for part in total]


def save(chats, predictions, path):
    for chat, price in zip(chats, predictions, strict=True):
        if price != NONE and not any(not side and price in text for side, text in chat.messages):
            raise ValueError(f"{chat.chat_id}: ответа нет в репликах покупателя")
    frame = pd.DataFrame({"chat_id": [c.chat_id for c in chats], "target_price": predictions})
    frame.to_csv(path, index=False, encoding="utf-8")
    check = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert check.to_dict("list") == frame.to_dict("list"), f"{path} прочитался иначе"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--features", type=Path, default=neural.FEATURES)
    parser.add_argument("--out", type=Path, default=Path("output"))
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()

    train, validation, test = load(args.data)
    train = neural.attach(train, "train", args.features)
    validation = neural.attach(validation, "val", args.features)
    test = neural.attach(test, "test", args.features)
    noisy = set(pd.read_csv(args.features / "noisy_train.csv", dtype=str).chat_id)
    skip = {i for i, chat in enumerate(train) if chat.chat_id in noisy}
    print(f"train {len(train)} чатов, из обучения убрано {len(skip)} с вероятной ошибкой разметки", flush=True)

    val_data, test_data = candidates(validation), candidates(test)
    train_data, (oof, val_scores, test_scores) = averaged_scores(train, [val_data, test_data], skip, args.seeds)

    gold, vertical = gold_and_vertical(train)
    chosen, selection = select(train_data, oof, gold, vertical)
    thresholds = selection[chosen][1]
    val_gold, val_vertical = gold_and_vertical(validation)
    val_pred = apply_thresholds(best_span(val_data, val_scores[chosen]), val_vertical, thresholds)
    test_pred = apply_thresholds(best_span(test_data, test_scores[chosen]),
                                 np.asarray([c.vertical for c in test]), thresholds)
    val_by = score_by_category(val_gold, val_vertical, val_pred)
    val_macro = float(np.mean([v["F1"] for v in val_by.values()]))

    args.out.mkdir(parents=True, exist_ok=True)
    save(validation, val_pred, args.out / "validation.csv")
    save(test, test_pred, args.out / "answer.csv")
    metrics = {"selected": chosen, "thresholds": thresholds, "val_macro_f1": val_macro, "val_by_vertical": val_by,
               "oof_macro_f1": {name: selection[name][0] for name in SCORERS}}
    (args.out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"OOF macro-F1: {selection[chosen][0]:.4f} ({chosen}), val macro-F1: {val_macro:.4f}")
    for name, row in val_by.items():
        print(f"  {name:<10} F1 {row['F1']:.4f}, предсказано {row['predicted']}, "
              f"верно {row['exact']} из {row['expected']}")
    print(f"{args.out / 'answer.csv'}: {len(test_pred)} строк, с ценой {(test_pred != NONE).sum()}")


if __name__ == "__main__":
    main()
