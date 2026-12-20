from price.parser import amounts


def values(text):
    return [a.value for a in amounts(text, 0)]


def test_range_shares_scale():
    assert values("10–12к") == [10000, 12000]


def test_compound_amount():
    assert values("1 млн 200 тыс. рублей") == [1200000]


def test_masked_tokens_are_not_amounts():
    assert amounts("<PHONE-#0> ?", 0) == []


def test_four_digit_first_group():
    assert values("За 1030 000 готов") == [1030000]


def test_m_as_million_keeps_both_spans():
    spans = amounts("За 2,6 м в лизинг", 0)[0].spans
    assert (3, 6) in spans and (3, 8) in spans


def test_words():
    assert values("отдам за две тысячи") == [2000]
