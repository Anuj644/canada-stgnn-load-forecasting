"""Dataset/protocol pages render their real local evidence without fitting models."""
import pytest
from streamlit.testing.v1 import AppTest


@pytest.mark.parametrize("name", ["datasets_page", "methods_page", "eda_page"])
def test_study_page_renders(name):
    app = AppTest.from_string(f"from dashboard.study_pages import {name}; {name}()").run(timeout=60)
    assert not app.exception
    assert not app.error
    # Pages open visual-first; dense tables sit behind "Show details".
    for toggle in app.toggle:
        if toggle.label.startswith("Show details"):
            toggle.set_value(True)
    app.run(timeout=60)
    assert not app.exception
    assert len(app.dataframe) >= 2


def test_eda_switches_dataset_and_variable():
    app = AppTest.from_string("from dashboard.study_pages import eda_page; eda_page()").run(timeout=60)
    app.selectbox[0].set_value("canada").run(timeout=60)
    app.selectbox[1].set_value("temperature_c").run(timeout=60)
    assert not app.exception
    assert set(app.dataframe[-1].value.entity) == {"AB", "BC", "NB", "NL", "NS", "ON", "PE", "QC"}
    assert app.dataframe[-1].value.field.eq("temperature_c").all()
