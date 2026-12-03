# runs the app with its default inputs and a few options. Imagery is not fetched here (white background)
import os

from streamlit.testing.v1 import AppTest

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'app.py')


def _ok(at):
    assert not at.exception, at.exception
    assert len(at.error) == 0, [e.value for e in at.error]


def _has_outputs(at):
    labels = [s.value for s in at.subheader]
    assert 'Maps' in labels and 'Time series' in labels
    assert any(h.value == 'Downloads' for h in at.header)


def test_app_default():
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    _ok(at)
    _has_outputs(at)
    for lay in ['Three equal maps, side by side', 'Three equal maps, stacked']:
        at.selectbox(key='map_layout').select(lay).run()
        _ok(at)
    at.selectbox(key='map_locator').select('State or province').run()
    _ok(at)
    at.selectbox(key='map_locator').select('Set by hand').run()
    _ok(at)
    at.number_input(key='loc_w').set_value(120.0).run()
    _ok(at)
    at.selectbox(key='letters').select('A').run()
    at.number_input(key='map_time').set_value(3.0).run()
    _ok(at)
    at.checkbox(key='line0_on').check().run()
    _ok(at)
    at.checkbox(key='line1_on').check().run()
    _ok(at)
    _has_outputs(at)


def test_app_options():
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    at.radio(key='coord_mode').set_value('Local x and y (no map background)').run()
    _ok(at)
    at.radio(key='sched_kind').set_value('Repeating season').run()
    at.checkbox(key='jacob').check().run()
    at.checkbox(key='correlated').check().run()
    at.selectbox(key='T_umode').select('Median with a factor (× and ÷)').run()
    at.selectbox(key='S_umode').select('Fixed').run()
    at.radio(key='t_mode').set_value('K and saturated thickness b').run()
    _ok(at)
    _has_outputs(at)


def test_app_projected_no_uncertainty():
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    at.radio(key='coord_mode').set_value('Projected coordinates (eastings and northings in metres)').run()
    at.selectbox(key='crs_system').select('MGA, GDA2020 (Australia)').run()
    at.selectbox(key='T_umode').select('Fixed').run()
    at.selectbox(key='S_umode').select('Fixed').run()
    _ok(at)
    _has_outputs(at)
