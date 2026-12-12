from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def run():
    return AppTest.from_file(APP, default_timeout=120).run()


def has_result(at):
    return any("Estimated price" in m.value for m in at.markdown)


def test_first_load_shows_form_and_no_result():
    at = run()
    assert not at.exception
    assert len(at.selectbox) == 3 and len(at.number_input) == 1 and len(at.radio) == 2
    assert not has_result(at)


def test_submit_shows_estimate():
    at = run()
    at.button[0].click().run()
    assert not at.exception and has_result(at)


def test_unusual_size_warns():
    at = run()
    at.number_input[0].set_value(10000)
    at.button[0].click().run()
    assert at.warning
