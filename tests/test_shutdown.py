import numpy as np
import pytest

import main


class ExitCalled(Exception):
    pass


def test_shutdown_preserves_active_recording(monkeypatch, tmp_path):
    class StubRecorder:
        def stop(self):
            return np.zeros(main.MIN_AUDIO_SAMPLES, dtype=np.float32)

    saved = []

    def exit_process(code):
        raise ExitCalled(code)

    monkeypatch.setattr(main, "state", "recording")
    monkeypatch.setattr(main, "current_hotkey", main.HOTKEY_KEYCODE)
    monkeypatch.setattr(main, "current_mode", main.MODE_DICTATE)
    monkeypatch.setattr(main, "recorder", StubRecorder())
    monkeypatch.setattr(
        main,
        "save_pending_recording",
        lambda audio, mode: saved.append((len(audio), mode)) or tmp_path / "saved.wav",
    )
    monkeypatch.setattr(main.os, "_exit", exit_process)
    main._jobs[1] = main.Job(1, main.MODE_DICTATE)

    with pytest.raises(ExitCalled):
        main.handle_shutdown(15, None)

    assert main._jobs == {}     # no worker may paste while the process goes down
    assert saved == [(main.MIN_AUDIO_SAMPLES, main.MODE_DICTATE)]
    assert main.state == "idle"
    assert main.current_hotkey is None
    assert main.current_mode is None


def test_recovery_cannot_delete_the_file_a_shutdown_is_writing(monkeypatch, tmp_path):
    """recover_pending_recordings removes every .tmp while _save_gate is free."""
    class StubRecorder:
        def stop(self):
            return np.full(main.MIN_AUDIO_SAMPLES, 0.1, dtype=np.float32)

    pending, fallback = tmp_path / "pending", tmp_path / "fallback"
    write = main.write_wav

    def write_with_recovery_midway(audio, path):
        write(audio, path)
        main.recover_pending_recordings()

    def exit_process(code):
        raise ExitCalled(code)

    monkeypatch.setattr(main, "PENDING_DIR", pending)
    monkeypatch.setattr(main, "FALLBACK_PENDING_DIR", fallback)
    monkeypatch.setattr(main, "state", "recording")
    monkeypatch.setattr(main, "current_mode", main.MODE_DICTATE)
    monkeypatch.setattr(main, "recorder", StubRecorder())
    monkeypatch.setattr(main, "write_wav", write_with_recovery_midway)
    monkeypatch.setattr(main.os, "_exit", exit_process)

    with pytest.raises(ExitCalled):
        main.handle_shutdown(15, None)

    assert len(list(pending.glob("*.wav"))) == 1
    assert not fallback.exists()
    assert main._save_gate.acquire(blocking=False)      # and free again
    main._save_gate.release()


def test_signal_waiter_routes_sigterm_to_preserving_shutdown(monkeypatch):
    calls = []

    def stop_after_one_signal(signum, frame):
        calls.append((signum, frame))
        raise ExitCalled(signum)

    monkeypatch.setattr(main, "shutdown_read_fd", 123)
    monkeypatch.setattr(
        main.os, "read", lambda fd, count: bytes([main.signal.SIGTERM])
    )
    monkeypatch.setattr(main, "handle_shutdown", stop_after_one_signal)

    with pytest.raises(ExitCalled):
        main.shutdown_signal_loop()

    assert calls == [(main.signal.SIGTERM, None)]
