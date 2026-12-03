# runs the app with its default inputs and a few options. Imagery is not fetched (plain background)
import os

import pytest
from streamlit.testing.v1 import AppTest

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'app.py')


def _run_button(at):
    return [b for b in at.button if b.label == 'Run'][0]


def test_app_default_run(monkeypatch):
    monkeypatch.delenv('UPSTASH_REDIS_REST_URL', raising=False)
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception
    assert len(at.error) == 0
    _run_button(at).click().run()
    assert not at.exception, at.exception
    assert len(at.error) == 0, [e.value for e in at.error]
    assert any(h.value.startswith('8. Results') for h in at.header)
    # plain background so no tiles are needed
    at.selectbox(key='map_base').select('None (white background)').run()
    assert not at.exception
    at.selectbox(key='map_layout').select('Stacked').run()
    assert not at.exception


def test_app_options(monkeypatch):
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    at.radio(key='coord_mode').set_value('Local x and y (no map background)').run()
    assert not at.exception
    at.radio(key='sched_kind').set_value('Repeating season').run()
    at.checkbox(key='jacob').check().run()
    at.checkbox(key='correlated').check().run()
    at.selectbox(key='T_umode').select('Median with a factor (× and ÷)').run()
    at.selectbox(key='S_umode').select('Fixed').run()
    at.radio(key='t_mode').set_value('Hydraulic conductivity K and saturated thickness b').run()
    assert not at.exception
    assert len(at.error) == 0, [e.value for e in at.error]
    _run_button(at).click().run()
    assert not at.exception, at.exception
    assert len(at.error) == 0, [e.value for e in at.error]
    assert any(h.value.startswith('8. Results') for h in at.header)


def test_app_projected_no_uncertainty():
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    at.radio(key='coord_mode').set_value('Projected coordinates (eastings and northings in metres)').run()
    at.selectbox(key='crs_system').select('MGA, GDA2020 (Australia)').run()
    at.selectbox(key='T_umode').select('Fixed').run()
    at.selectbox(key='S_umode').select('Fixed').run()
    assert not at.exception
    _run_button(at).click().run()
    assert not at.exception, at.exception
    assert len(at.error) == 0, [e.value for e in at.error]
