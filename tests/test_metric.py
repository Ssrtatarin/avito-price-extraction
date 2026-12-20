import numpy as np

from price.metric import macro_f1

VERTICAL = np.array(["Goods", "Goods", "Transport", "Realty", "Services"])
GOLD = np.array(["100", "NONE", "2 млн", "5 тыс", "1500р"], dtype=object)


def test_perfect_answer():
    assert macro_f1(GOLD, VERTICAL, GOLD) == 1.0


def test_all_none():
    assert macro_f1(GOLD, VERTICAL, np.full(len(GOLD), "NONE", dtype=object)) == 0.0


def test_exact_text_required():
    predicted = GOLD.copy()
    predicted[3] = "5000"
    assert macro_f1(GOLD, VERTICAL, predicted) == 0.75


def test_extra_price_costs_precision():
    predicted = GOLD.copy()
    predicted[1] = "50"
    assert np.isclose(macro_f1(GOLD, VERTICAL, predicted), (2 / 3 + 3) / 4)
