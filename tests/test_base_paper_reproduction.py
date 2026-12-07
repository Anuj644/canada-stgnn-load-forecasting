import numpy as np
import pandas as pd

from scripts.reproduce_base_paper import paper_windows, author_features


def test_reference_windows_need_24_hours_not_seven_days():
    index = pd.date_range("2017-01-01", periods=24*10, freq="h")
    windows = paper_windows(index, "2017-01-01", "2017-01-11")
    assert windows[0] == 23
    assert windows[-1] == len(index)-25
    assert (windows[:, None] - np.arange(23, -1, -1) >= 0).all()
    assert (windows[:, None] + np.array([1, 6, 24]) < len(index)).all()


def test_reference_windows_never_cross_split_boundaries():
    index = pd.date_range("2018-12-01", "2019-07-02", freq="h")
    windows = paper_windows(index, "2019-01-01", "2019-07-01")
    assert (index[windows-23] >= pd.Timestamp("2019-01-01")).all()
    assert (index[windows+24] < pd.Timestamp("2019-07-01")).all()


def test_author_feature_list_is_read_without_executing_source(tmp_path):
    expected = ["load", "pv_value", "on_wind_value", "off_wind_value", "is_holiday"]
    (tmp_path / "data_preprocessing.py").write_text(
        f"raise RuntimeError('must not execute')\ndef preprocess():\n    features_to_scale = {expected!r}\n",
        encoding="utf-8",
    )
    assert author_features(tmp_path) == expected
