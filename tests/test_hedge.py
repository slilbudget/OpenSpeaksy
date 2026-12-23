"""
A main model that hangs must not hold the take for its whole timeout: the
fallback is asked in parallel and the first text wins (transcriber._first_answer).
"""
import threading
import time
from unittest.mock import patch

import numpy as np
import pytest

import transcriber as t

MAIN, BACKUP = "voxtral-small-transcribe-3", "voxtral-mini-latest"


def _error(code=None, cls=t.TranscriptionError, text="failed"):
    error = cls(text)
    error.code = code
    return error


@pytest.fixture
def take(monkeypatch, tmp_path):
    """
    transcribe() with scripted models: each is a function of no arguments.
    `calls` lists the models asked, in order.
    """
    monkeypatch.setattr(t, "MISTRAL_MODEL", MAIN)
    monkeypatch.setattr(t, "MISTRAL_FALLBACK_MODEL", BACKUP)
    monkeypatch.setattr(t, "HEDGE_AFTER_SEC", 0.05)
    monkeypatch.setattr(t, "HEDGE_UPLOAD_BYTES_PER_SEC", 10**9)    # no upload to wait out
    wav = tmp_path / "take.wav"
    t.write_wav(np.full(16000, 0.1, np.float32), wav)

    class Take:
        calls = []

        def transcribe(self, main, backup):
            self.calls = []

            def fake(_self, wav_path, language=None, terms=(), model=None, fail_fast=False):
                self.calls.append(model)
                return (main if model == MAIN else backup)()

            with patch.object(t.Transcriber, "_transcribe_mistral", fake):
                return t.Transcriber().transcribe_wav_sync(str(wav))

    return Take()


def _raises(error):
    def call():
        raise error
    return call


def _waits(event, then):
    def call():
        assert event.wait(5)
        return then()
    return call


def test_a_hung_main_model_is_overtaken(take):
    release = threading.Event()
    try:
        started = time.monotonic()
        assert take.transcribe(_waits(release, lambda: "late"), lambda: "backup") == "backup "
        assert time.monotonic() - started < 1.0
        assert take.calls == [MAIN, BACKUP]
    finally:
        release.set()


def test_an_ordinary_answer_costs_one_request(take, monkeypatch):
    monkeypatch.setattr(t, "HEDGE_AFTER_SEC", 5.0)
    assert take.transcribe(lambda: "main", lambda: "backup") == "main "
    assert take.calls == [MAIN]


def test_the_main_model_still_wins_if_it_answers_first(take):
    asked, release = threading.Event(), threading.Event()

    def backup():
        asked.set()
        release.wait(5)
        return "backup"

    try:
        assert take.transcribe(_waits(asked, lambda: "main"), backup) == "main "
    finally:
        release.set()


def test_a_failed_fallback_leaves_the_main_model_to_finish(take):
    failed = threading.Event()

    def backup():
        failed.set()
        raise _error(500)

    def main():
        assert failed.wait(5)
        time.sleep(0.05)                       # after the failure is filed
        return "main"

    assert take.transcribe(main, backup) == "main "


def test_a_hung_main_model_that_then_fails_waits_for_the_fallback(take):
    """Also when it lost its connection: the fallback has its own, still alive."""
    for error in (_error(500), _error(cls=t.ProviderUnavailableError)):
        asked, failed = threading.Event(), threading.Event()

        def main(error=error):
            assert asked.wait(5)
            failed.set()
            raise error

        def backup():
            asked.set()
            assert failed.wait(5)
            time.sleep(0.05)
            return "backup"

        assert take.transcribe(main, backup) == "backup "


def test_an_outage_outranks_the_other_error(take):
    """ProviderUnavailableError pauses; anything else counts toward quarantine."""
    outage, other = _error(cls=t.ProviderUnavailableError), _error(500)
    for main_error, backup_error in ((outage, other), (other, outage)):
        asked = threading.Event()

        def backup(error=backup_error):
            asked.set()
            raise error

        with pytest.raises(t.ProviderUnavailableError):
            take.transcribe(_waits(asked, _raises(main_error)), backup)


def test_both_failing_ends_the_take(take):
    with pytest.raises(t.TranscriptionError, match="backup"):
        take.transcribe(_raises(_error(500)), _raises(_error(500, text="backup")))
    assert take.calls == [MAIN, BACKUP]


def test_a_rejected_key_ends_it_even_with_the_fallback_running(take):
    asked, release = threading.Event(), threading.Event()

    def backup():
        asked.set()
        release.wait(5)

    try:
        with pytest.raises(t.TranscriptionError) as raised:
            take.transcribe(_waits(asked, _raises(_error(401))), backup)
        assert raised.value.code == 401
    finally:
        release.set()


def test_a_late_quota_refusal_still_skips_the_main_model(take):
    asked = threading.Event()
    refused = threading.Event()

    def main():
        assert asked.wait(5)
        refused.set()
        raise _error(403)

    def backup():
        asked.set()
        assert refused.wait(5)
        time.sleep(0.05)
        return "backup"

    assert take.transcribe(main, backup) == "backup "
    assert take.transcribe(lambda: "main", lambda: "backup") == "backup "
    assert take.calls == [BACKUP]


def test_the_wait_grows_with_the_audio_and_the_text(monkeypatch, tmp_path):
    monkeypatch.setattr(t, "MISTRAL_FALLBACK_MODEL", BACKUP)
    waits = []
    monkeypatch.setattr(
        t, "_first_answer", lambda main, backup, after, label, failed, **_: waits.append(after) or "x"
    )
    for seconds in (1, 120):
        wav = tmp_path / f"{seconds}.wav"
        t.write_wav(np.full(seconds * 16000, 0.1, np.float32), wav)
        t.Transcriber().transcribe_wav_sync(str(wav))
    assert waits[0] == pytest.approx(t.HEDGE_AFTER_SEC, abs=0.1)
    assert waits[1] == pytest.approx(t.HEDGE_AFTER_SEC + 2 * t.HEDGE_AFTER_SEC_PER_AUDIO_MIN, abs=0.1)
    waits.clear()
    for length in (10, 2000):
        t.Transcriber()._translate_mistral("я" * length)
    assert waits[1] - waits[0] == pytest.approx(1990 / t.TRANSLATION_HEDGE_CHARS_PER_SEC)


def test_a_hung_translation_is_overtaken(monkeypatch):
    monkeypatch.setattr(t, "TRANSLATION_HEDGE_AFTER_SEC", 0.05)
    release = threading.Event()

    def chat(_self, system, text, label, model=None, **_):
        if model is None:
            release.wait(5)
            return "late"
        return "backup"

    try:
        with patch.object(t.Transcriber, "_chat_completion", chat):
            started = time.monotonic()
            assert t.Transcriber()._translate_mistral("Привет") == "backup"
            assert time.monotonic() - started < 1.0
    finally:
        release.set()


def test_one_empty_answer_does_not_condemn_the_take(take):
    """
    The fallback died of a server error, then the late main model returned no
    text. NothingRecognizedError would quarantine the take on that alone.
    """
    failed = threading.Event()

    def backup():
        failed.set()
        raise _error(500, text="backup")

    def main():
        assert failed.wait(5)
        time.sleep(0.05)
        raise _error(cls=t.NothingRecognizedError)

    with pytest.raises(t.TranscriptionError, match="backup") as raised:
        take.transcribe(main, backup)
    assert not isinstance(raised.value, t.RequestRejectedError)


def _hedge_times(upload, answer, upload_sec, hedge_after=0.1):
    """When the fallback was asked, for a main call that uploads, then thinks."""
    asked = []
    started = time.monotonic()

    def main():
        time.sleep(upload)
        t._provider_call.on_sent()
        time.sleep(answer)
        return "main"

    def backup():
        asked.append(time.monotonic() - started)
        return "backup"

    text = t._first_answer(main, backup, hedge_after, "x", None, upload_sec=upload_sec)
    return text, asked


def test_a_slow_upload_is_not_a_hung_model():
    assert _hedge_times(upload=0.4, answer=0.0, upload_sec=5.0) == ("main", [])


def test_the_clock_starts_when_the_upload_ends():
    text, asked = _hedge_times(upload=0.2, answer=1.0, upload_sec=5.0)
    assert text == "backup"
    assert 0.25 < asked[0] < 0.6


def test_an_upload_that_never_ends_is_hedged_too():
    text, asked = _hedge_times(upload=1.0, answer=0.0, upload_sec=0.2)
    assert text == "backup"
    assert 0.25 < asked[0] < 0.6


def test_the_connection_reports_the_request_as_sent():
    """Through the real HTTPS client: once, after the body, before the answer."""
    import http.client

    events = []
    conn = t._FastConnectHTTPSConnection("api.example")
    t._provider_call.on_sent = lambda: events.append("sent")
    try:
        with patch.object(
            http.client.HTTPSConnection, "getresponse", lambda self: events.append("waiting")
        ):
            conn.getresponse()
    finally:
        del t._provider_call.on_sent
    assert events == ["sent", "waiting"]
