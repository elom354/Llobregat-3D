import numpy as np
import pandas as pd

from geolith.pipeline import (
    entropy_normalized,
    evi_score,
    multiclass_brier_score,
    make_spatial_blocks,
)


def test_entropy_normalized_bounds():
    p = np.array([[1.0, 0.0, 0.0], [1 / 3, 1 / 3, 1 / 3]])
    h = entropy_normalized(p)
    assert np.isclose(h[0], 0.0)
    assert np.isclose(h[1], 1.0)


def test_evi_combines_entropy_and_distance_support():
    h = np.array([0.0, 0.5, 1.0])
    d = np.array([0.0, 0.5, 1.0])
    evi = evi_score(h, d)
    assert np.all(evi >= 0)
    assert evi[0] == 0.0
    assert evi[-1] == 1.0


def test_brier_score_multiclass_zero_for_perfect_predictions():
    y = np.array([0, 1, 2])
    p = np.eye(3)
    assert multiclass_brier_score(y, p, 3) == 0.0


def test_spatial_blocks_keep_boreholes_together():
    df = pd.DataFrame(
        {
            "Codi": ["a", "a", "b", "b"],
            "UTM_X": [0.0, 0.0, 10.0, 10.0],
            "UTM_Y": [0.0, 0.0, 10.0, 10.0],
        }
    )
    blocks = make_spatial_blocks(df, n_x=2, n_y=2)
    assert blocks.groupby(df["Codi"]).nunique().max() == 1

