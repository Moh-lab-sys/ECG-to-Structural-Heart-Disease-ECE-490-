import numpy as np

from augment import augment
from label_cleaning import drop_flagged_labels, label_issues, soft_labels


def test_augment_returns_a_copy_and_keeps_shape():
    x = np.random.RandomState(0).randn(600, 12).astype(np.float32)
    orig = x.copy()
    out = augment(x, p=1.0, rng=np.random.RandomState(1))
    assert out.shape == x.shape and out.dtype == x.dtype
    assert np.array_equal(x, orig)                 # input untouched
    assert not np.array_equal(out, x)


def test_augment_with_p_zero_is_identity():
    x = np.random.RandomState(0).randn(600, 12).astype(np.float32)
    assert np.array_equal(augment(x, p=0.0, rng=np.random.RandomState(1)), x)


def test_label_issues_flags_a_flipped_label():
    rng = np.random.RandomState(0)
    n = 400
    truth = (rng.rand(n) < 0.5).astype(float)
    oof = np.clip(truth * 0.9 + 0.05 + 0.03 * rng.randn(n), 0.01, 0.99)    # confident, correct probabilities
    y = np.stack([truth] * 4, axis=1)
    wrong = np.arange(10, 50)                                              # 40 wrong labels
    y[wrong, 0] = 1 - y[wrong, 0]
    y[3, 0] = np.nan                                                       # one missing label
    flagged = label_issues(y, np.stack([oof] * 4, axis=1), 0)
    assert len(set(wrong) & set(flagged)) >= 35 and 3 not in flagged       # most wrong ones found, NaN skipped
    assert len(set(flagged) - set(wrong)) <= 5                             # few false alarms


def test_drop_flagged_labels_only_blanks_flagged_cells():
    y = np.ones((5, 2), dtype=np.float32)
    out = drop_flagged_labels(y, [np.array([1]), np.array([2, 3])])
    assert np.isnan(out[1, 0]) and np.isnan(out[2, 1]) and np.isnan(out[3, 1])
    assert np.isnan(out).sum() == 3 and not np.isnan(y).any()


def test_soft_labels_stay_in_unit_interval_and_keep_known_labels():
    y = np.array([[1, np.nan], [0, np.nan]], dtype=np.float32)
    oof = np.array([[0.3, 0.7], [0.2, 0.4]], dtype=np.float32)
    s = soft_labels(y, oof)
    assert s.min() >= 0 and s.max() <= 1
    assert s[0, 0] == 1 and s[1, 0] == 0 and np.isclose(s[0, 1], 0.7)
