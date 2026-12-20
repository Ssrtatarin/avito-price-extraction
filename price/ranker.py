import time

import numpy as np
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from price.data import CATEGORIES, NONE, groups_for
from price.features import candidates
from price.metric import counts, macro_f1

SCORERS = ("exact", "two_stage", "blend")
THREADS = 6
L2 = 12
SERVICES_WEIGHT = 3
SERVICES_COLUMN = 3


def fit_text_models(training, seed):
    views = np.asarray(training.event_views, dtype=object)
    labels = training.event_labels.astype(int)
    groups = np.asarray(groups_for(training.chats))[training.event_owner]
    oof_scores = np.empty(views.shape)
    models = [[], []]
    with threadpool_limits(limits=1):
        for fit_ids, held_ids in GroupKFold(4).split(views, labels, groups):
            for view, ensemble in enumerate(models):
                model = make_pipeline(
                    CountVectorizer(analyzer="char", ngram_range=(2, 5), min_df=5, binary=True),
                    LogisticRegression(solver="liblinear", dual=True, C=0.09, max_iter=600, random_state=seed),
                )
                model.fit(views[fit_ids, view], labels[fit_ids])
                oof_scores[held_ids, view] = model.decision_function(views[held_ids, view])
                ensemble.append(model)
    return models, oof_scores


def predict_text(data, models):
    views = np.asarray(data.event_views, dtype=object)
    return np.column_stack([np.mean([m.decision_function(views[:, i]) for m in group], axis=0)
                            for i, group in enumerate(models)])


def matrices(data, text_scores):
    gap_to_best = np.empty_like(text_scores)
    stops = np.flatnonzero(np.diff(data.event_owner)) + 1
    for group in np.split(np.arange(len(text_scores)), stops):
        gap_to_best[group] = text_scores[group] - text_scores[group].max(axis=0)
    event_matrix = np.column_stack((data.event_values, text_scores, gap_to_best))
    return np.column_stack((event_matrix[data.span_event], data.span_values)), event_matrix


def fit_catboost(X, y, *, depth, trees, rate, seed, weights=None):
    weights = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    weights = weights * np.where(X[:, SERVICES_COLUMN] > 0.5, SERVICES_WEIGHT, 1.0)
    model = CatBoostClassifier(iterations=trees, depth=depth, learning_rate=rate, l2_leaf_reg=L2,
                               random_seed=seed, thread_count=THREADS, allow_writing_files=False, verbose=False)
    model.fit(X, y.astype(int), sample_weight=weights)
    return model


def fit_rankers(training, spans, events, seed):
    variants = np.bincount(training.span_event)
    exact = fit_catboost(spans, training.span_labels, depth=6, trees=1100, rate=0.055, seed=seed,
                         weights=1 / np.sqrt(variants[training.span_event]))
    event = fit_catboost(events, training.event_labels, depth=5, trees=1800, rate=0.065, seed=seed)
    ambiguous = training.event_labels[training.span_event] & (variants[training.span_event] > 1)
    boundary = fit_catboost(spans[ambiguous], training.span_labels[ambiguous], depth=4, trees=360, rate=0.07,
                            seed=seed)
    return exact, event, boundary


def span_scores(data, span_matrix, event_matrix, rankers):
    exact_model, event_model, boundary_model = rankers
    exact = exact_model.predict_proba(span_matrix)[:, 1]
    event = event_model.predict_proba(event_matrix)[:, 1]
    boundary = boundary_model.predict_proba(span_matrix)[:, 1]
    stops = np.flatnonzero(np.diff(data.span_event)) + 1
    winners = [group[boundary[group].argmax()] for group in np.split(np.arange(len(boundary)), stops)]
    two_stage = np.zeros(len(boundary))
    two_stage[winners] = event[data.span_event[winners]]
    return {"exact": exact, "two_stage": two_stage, "blend": (exact + two_stage) / 2}


class PriceModel:

    def __init__(self, seed):
        self.seed = seed

    def fit(self, chats):
        data = candidates(chats)
        self.text_models, oof_text = fit_text_models(data, self.seed)
        span_matrix, event_matrix = matrices(data, oof_text)
        self.rankers = fit_rankers(data, span_matrix, event_matrix, self.seed)
        return self

    def score(self, data):
        span_matrix, event_matrix = matrices(data, predict_text(data, self.text_models))
        return span_scores(data, span_matrix, event_matrix, self.rankers)


def cross_validate(train_chats, predict_sets, seed, skip=frozenset(), n_folds=5):
    strata = [f"{c.vertical}:{c.target != NONE}" for c in train_chats]
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    train_data = candidates(train_chats)
    oof = {name: np.zeros(len(train_data.span_text)) for name in SCORERS}
    averaged = [{name: np.zeros(len(d.span_text)) for name in SCORERS} for d in predict_sets]
    started = time.time()
    for fold, (fit_ids, held_ids) in enumerate(splitter.split(train_chats, strata, groups_for(train_chats)), 1):
        model = PriceModel(seed).fit([train_chats[i] for i in fit_ids if i not in skip])
        held_data = candidates([train_chats[i] for i in held_ids])
        held_rows = np.flatnonzero(np.isin(train_data.span_owner, held_ids))
        for name, values in model.score(held_data).items():
            oof[name][held_rows] = values
        for data, store in zip(predict_sets, averaged):
            for name, values in model.score(data).items():
                store[name] += values / n_folds
        print(f"  сид {seed}, фолд {fold}/{n_folds}, {time.time() - started:.0f} с", flush=True)
    return train_data, oof, averaged


def best_span(data, scores):
    confidence = np.full(len(data.chats), -1.0)
    text = np.full(len(data.chats), NONE, dtype=object)
    for owner, value, raw in zip(data.span_owner, scores, data.span_text, strict=True):
        if value > confidence[owner]:
            confidence[owner], text[owner] = value, raw
    return confidence, text


def apply_thresholds(best, vertical, thresholds):
    confidence, text = best
    cutoff = np.asarray([thresholds[v] for v in vertical])
    return np.where(confidence >= cutoff, text, NONE)


def pick_thresholds(best, gold, vertical, grid=np.arange(0.05, 0.90, 0.01), window=5):
    confidence, text = best
    thresholds = {}
    for name in CATEGORIES:
        mask = vertical == name
        f1 = [counts(gold[mask], np.where(confidence[mask] >= t, text[mask], NONE))["F1"] for t in grid]
        smooth = np.convolve(f1, np.ones(window) / window, mode="same")
        thresholds[name] = float(grid[np.argmax(smooth)])
    return thresholds


def select(train_data, oof_scores, gold, vertical):
    selection = {}
    for name in SCORERS:
        best = best_span(train_data, oof_scores[name])
        thresholds = pick_thresholds(best, gold, vertical)
        selection[name] = (macro_f1(gold, vertical, apply_thresholds(best, vertical, thresholds)), thresholds)
    chosen = max(selection, key=lambda n: selection[n][0])
    return chosen, selection
