import pytest
from streamlit.testing.v1 import AppTest


@pytest.mark.parametrize("page",["forecast_page","models_page","results_page"])
def test_new_pages_render_without_old_model_results(page):
    app=AppTest.from_string(f"from dashboard.coherent_pages import {page}; {page}()").run(timeout=60)
    assert not app.exception
    assert not app.error
    # Pages open with the shared hero banner instead of st.title.
    assert any('class="hero"' in md.value for md in app.markdown)
    assert all("CNN" not in heading.value for heading in app.subheader)


def test_models_page_displays_all_five_retained_groups():
    app=AppTest.from_string("from dashboard.coherent_pages import models_page; models_page()").run(timeout=60)
    assert len(app.subheader)==5
    assert any("Multi-Scale Temporal STGNN" in h.value for h in app.subheader)
