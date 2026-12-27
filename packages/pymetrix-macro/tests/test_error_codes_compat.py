"""pymetrix-macro's reason codes on any core it runs on (issue #22): a core from before ``ModelError`` took ``code=`` and
``details=`` would turn ``ModelError(message, code=...)`` into a ``TypeError``; the plugin's ``model_error`` sets
them as attributes there instead."""

from pymetrix import ModelError


def test_macro_raises_its_codes_on_a_core_whose_model_error_takes_none(monkeypatch):
    """pymetrix-macro on a pymetrix from before reason codes: ModelError(message, code=...) would be a TypeError, so the
    plugin makes the plain error and sets code and details on it."""
    from pymetrix_macro import _errors

    class OldModelError(Exception):  # the core's ModelError before codes: no keywords
        pass

    made = _errors.model_error("no stable solution", code="determinacy_explosive", details={"stable": 0, "predetermined": 1})
    assert type(made) is ModelError and made.code == "determinacy_explosive"
    monkeypatch.setattr(_errors, "ModelError", OldModelError)
    old = _errors.model_error("no stable solution", code="determinacy_explosive", details={"stable": 0, "predetermined": 1})
    assert type(old) is OldModelError and str(old) == "no stable solution"
    assert (old.code, old.details) == ("determinacy_explosive", {"stable": 0, "predetermined": 1})
