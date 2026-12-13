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


def _forecast_app():
    return AppTest.from_string(
        "from dashboard.coherent_pages import forecast_page; forecast_page()"
    ).run(timeout=120)


def test_forecast_page_starts_blank_with_prompt():
    app = _forecast_app()
    assert not app.exception
    assert not app.error
    values = {sb.label: sb.value for sb in app.selectbox}
    assert values["Province"] is None
    assert values["Model"] is None
    assert values["Input configuration"] is None
    assert values["Seed"] is None
    assert values["Observation source"] is None
    assert app.date_input[0].value is None
    # Friendly prompt instead of a forecast on first load.
    assert any("Choose your options above" in md.value
               for md in app.markdown)
    assert not app.success


def test_forecast_generate_with_blanks_warns_and_generates_nothing():
    app = _forecast_app()
    app.button[0].click().run(timeout=120)
    assert not app.exception
    warnings = [w.value for w in app.warning]
    assert any("missing option" in w and "Province" in w
               and "Forecast day" in w and "Model" in w
               and "Observation source" in w for w in warnings)
    assert not app.success


def test_forecast_full_selection_generates_real_v7():
    import datetime
    app = _forecast_app()
    by_label = {sb.label: sb for sb in app.selectbox}
    by_label["Province"].set_value("ON")
    app.date_input[0].set_value(datetime.date(2025, 12, 30))
    by_label["Model"].set_value("dyn_gcn_intertie").run(timeout=120)
    by_label = {sb.label: sb for sb in app.selectbox}
    by_label["Input configuration"].set_value("D")
    by_label["Seed"].set_value(42)
    by_label["Observation source"].set_value("Automatic")
    app.button[0].click().run(timeout=180)
    assert not app.exception
    assert not app.error
    assert any("real v7 STGNN" in s.value for s in app.success)
