import numpy as np

import fraud


def test_split_is_chronological():
    tr, va, te = fraud.time_split(fraud.synthetic_data(20_000))
    assert tr.Time.max() <= va.Time.min() and va.Time.max() <= te.Time.min()


def test_labels_not_in_features():
    assert not {"Class", "Time"} & set(fraud.features(fraud.synthetic_data(100)).columns)


def test_cost_counts_missed_fraud_and_reviews():
    y, s, a = np.array([1, 0, 1]), np.array([0.9, 0.8, 0.1]), np.array([50.0, 10.0, 70.0])
    assert fraud.cost(y, s, a, 0.5) == 70 + 2 * fraud.REVIEW_COST
