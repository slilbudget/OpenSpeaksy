import ctypes
import threading

import numpy as np
import pytest

import recorder as recorder_module


class FakeStream:
    def __init__(self, *, stop_error=None, close_error=None, on_samples=None, flush_chunk=None):
        self.active = False
        self.stop_error = stop_error
        self.close_error = close_error
        self.on_samples = on_samples
        self.flush_chunk = flush_chunk
        self.started = False
        self.closed = False

    def start(self):
        self.started = True
        self.active = True

    def stop(self):
        self.active = False
        if self.flush_chunk is not None and self.on_samples is not None:
            self.on_samples(self.flush_chunk)
        if self.stop_error:
            raise self.stop_error

    def close(self):
        self.closed = True
        if self.close_error:
            raise self.close_error


def test_audio_queue_configures_16khz_mono_float_lpcm(monkeypatch):
    """AudioQueue requests 16 kHz mono float32 LPCM without PortAudio/AUHAL."""
    captured = {}

    class FakeAudioToolbox:
        def __init__(self):
            self.allocated = []
            self.enqueued = []
            self.started = False
            self.stopped = None
            self.disposed = None

        def AudioQueueNewInput(self, asbd_ptr, cb, ud, rl, rlm, flags, out_q):
            asbd = asbd_ptr._obj
            captured["asbd"] = (
                asbd.mSampleRate,
                asbd.mFormatID,
                asbd.mFormatFlags,
                asbd.mBytesPerPacket,
                asbd.mFramesPerPacket,
                asbd.mBytesPerFrame,
                asbd.mChannelsPerFrame,
                asbd.mBitsPerChannel,
            )
            captured["runloop"] = rl
            out_q._obj.value = 0x1234
            return 0

        def AudioQueueAllocateBuffer(self, q, nbytes, out_buf):
            buf = recorder_module._AudioQueueBuffer(mAudioDataBytesCapacity=nbytes)
            out_buf._obj.contents = buf
            self.allocated.append(nbytes)
            return 0

        def AudioQueueEnqueueBuffer(self, q, buf, npk, pdescs):
            self.enqueued.append(buf)
            return 0

        def AudioQueueStart(self, q, start_time):
            self.started = True
            return 0

        def AudioQueueStop(self, q, immediate):
            self.stopped = immediate
            return 0

        def AudioQueueDispose(self, q, immediate):
            self.disposed = immediate
            return 0

    fake_at = FakeAudioToolbox()
    monkeypatch.setattr(recorder_module, "_load_audio_toolbox", lambda: fake_at)

    recorder = recorder_module.Recorder()
    recorder.start()
    recorder.stop()

    assert captured["asbd"] == (
        16000.0,
        recorder_module._FORMAT_LPCM,
        recorder_module._FORMAT_FLAGS_FLOAT_PACKED,
        4,
        1,
        4,
        1,
        32,
    )
    assert captured["runloop"] is None
    assert len(fake_at.allocated) == recorder_module.BUFFER_COUNT
    assert len(fake_at.enqueued) == recorder_module.BUFFER_COUNT
    assert fake_at.started is True
    assert fake_at.stopped == 1
    assert fake_at.disposed == 1


def test_audio_queue_disposes_queue_if_buffer_allocation_fails(monkeypatch):
    disposed = []

    class FailingAllocToolbox:
        def AudioQueueNewInput(self, asbd_ptr, cb, ud, rl, rlm, flags, out_q):
            out_q._obj.value = 0x5678
            return 0

        def AudioQueueAllocateBuffer(self, q, nbytes, out_buf):
            return -50

        def AudioQueueDispose(self, q, immediate):
            disposed.append((q.value, immediate))
            return 0

    monkeypatch.setattr(recorder_module, "_load_audio_toolbox", lambda: FailingAllocToolbox())

    with pytest.raises(RuntimeError, match="AudioQueueAllocateBuffer"):
        recorder_module._AudioQueueStream(16000, lambda s: None)

    assert disposed == [(0x5678, 1)]


def test_audio_queue_callback_delivers_float32_samples_and_stops_reenqueue(monkeypatch):
    """Samples arrive as float32 copies, and stop() halts buffer re-enqueueing."""
    delivered = []
    enqueued = []
    cb_holder = {}

    class CallbackToolbox:
        def AudioQueueNewInput(self, asbd_ptr, cb, ud, rl, rlm, flags, out_q):
            cb_holder["cb"] = cb
            out_q._obj.value = 0x9999
            return 0

        def AudioQueueAllocateBuffer(self, q, nbytes, out_buf):
            out_buf._obj.contents = recorder_module._AudioQueueBuffer(mAudioDataBytesCapacity=nbytes)
            return 0

        def AudioQueueEnqueueBuffer(self, q, buf, npk, pdescs):
            enqueued.append(buf)
            return 0

        def AudioQueueStart(self, q, start_time):
            return 0

        def AudioQueueStop(self, q, immediate):
            return 0

        def AudioQueueDispose(self, q, immediate):
            return 0

    monkeypatch.setattr(recorder_module, "_load_audio_toolbox", lambda: CallbackToolbox())
    stream = recorder_module._AudioQueueStream(16000, delivered.append)
    stream.start()
    enqueued.clear()

    payload = (ctypes.c_float * 4)(0.25, -0.5, 0.75, 1.0)
    buf = recorder_module._AudioQueueBuffer(
        mAudioDataBytesCapacity=16,
        mAudioData=ctypes.addressof(payload),
        mAudioDataByteSize=16,
    )
    cb_holder["cb"](None, stream._queue, ctypes.pointer(buf), None, 0, None)
    assert len(delivered) == 1
    np.testing.assert_allclose(delivered[0], [0.25, -0.5, 0.75, 1.0])
    assert len(enqueued) == 1

    stream.stop()
    cb_holder["cb"](None, stream._queue, ctypes.pointer(buf), None, 0, None)
    assert len(delivered) == 2           # flushed tail buffer is still captured
    assert len(enqueued) == 1            # never re-enqueued after stop began
    stream.close()


def test_stop_preserves_flushed_tail_buffer_from_audio_queue(monkeypatch):
    """AudioQueueStop(q, 1) flushes the partial buffer before returning; stop() keeps it."""
    tail = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    streams = []

    def fake_open(samplerate, on_samples):
        s = FakeStream(on_samples=on_samples, flush_chunk=tail)
        streams.append(s)
        return s

    monkeypatch.setattr(recorder_module, "_open_stream", fake_open)
    recorder = recorder_module.Recorder()
    recorder.start()
    streams[0].on_samples(np.array([0.5, 0.6], dtype=np.float32))

    audio = recorder.stop()

    np.testing.assert_allclose(audio, [0.5, 0.6, 0.1, 0.2, 0.3])


def test_stop_preserves_audio_when_device_cleanup_fails(monkeypatch):
    holder = {}

    def fake_open(samplerate, on_samples):
        stream = FakeStream(
            stop_error=RuntimeError("device disconnected"),
            close_error=RuntimeError("device unavailable"),
            on_samples=on_samples,
        )
        holder["stream"] = stream
        return stream

    errors = []
    monkeypatch.setattr(recorder_module, "_open_stream", fake_open)
    monkeypatch.setattr(recorder_module.logger, "error", errors.append)

    recorder = recorder_module.Recorder()
    recorder.start()
    holder["stream"].on_samples(np.ones(4, dtype=np.float32))

    audio = recorder.stop()

    np.testing.assert_array_equal(audio, np.ones(4, dtype=np.float32))
    assert any("stream stop error" in message for message in errors)
    assert any("stream close error" in message for message in errors)


def test_failed_stream_creation_resets_recording_state(monkeypatch):
    def fail_open(samplerate, on_samples):
        raise RuntimeError("microphone unavailable")

    monkeypatch.setattr(recorder_module, "_open_stream", fail_open)
    monkeypatch.setattr(recorder_module, "START_RETRY_DELAY_SEC", 0)
    recorder = recorder_module.Recorder()

    with pytest.raises(RuntimeError, match="microphone unavailable"):
        recorder.start()

    assert recorder._recording is False
    assert recorder._stream is None
    assert recorder.stop().size == 0


def test_transient_stream_creation_failure_is_retried(monkeypatch):
    stream = FakeStream()
    calls = {"count": 0}

    def flaky_open(samplerate, on_samples):
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("default input is switching")
        return stream

    monkeypatch.setattr(recorder_module, "_open_stream", flaky_open)
    monkeypatch.setattr(recorder_module, "START_RETRY_DELAY_SEC", 0)

    recorder = recorder_module.Recorder()
    recorder.start()

    assert calls["count"] == 2
    assert stream.started
    recorder.stop()


def test_a_stream_that_never_stops_does_not_hold_the_audio(monkeypatch):
    """If a driver ever wedges in stop: the take keeps its audio, the caller
    moves on, and the flag asks the app to restart."""
    release = threading.Event()
    holder = {}

    class HangingStream(FakeStream):
        def stop(self):
            release.wait(5)                 # stuck inside driver

    def fake_open(samplerate, on_samples):
        s = HangingStream(on_samples=on_samples)
        holder["stream"] = s
        return s

    monkeypatch.setattr(recorder_module, "_open_stream", fake_open)
    monkeypatch.setattr(recorder_module, "STREAM_CLOSE_WAIT_SEC", 0.05)
    recorder_module.audio_stuck.clear()

    recorder = recorder_module.Recorder()
    recorder.start()
    holder["stream"].on_samples(np.ones(160, dtype="float32"))
    audio = recorder.stop()

    assert len(audio) == 160
    assert recorder_module.audio_stuck.is_set()
    release.set()
    recorder_module.audio_stuck.clear()


def test_late_samples_from_a_previous_stream_do_not_pollute_the_next_take(monkeypatch):
    callbacks = []

    def fake_open(samplerate, on_samples):
        callbacks.append(on_samples)
        return FakeStream(on_samples=on_samples)

    monkeypatch.setattr(recorder_module, "_open_stream", fake_open)
    recorder = recorder_module.Recorder()
    recorder.start()
    recorder.stop()

    recorder.start()
    callbacks[0](np.full(10, 9.0, dtype=np.float32))   # late from take 1
    callbacks[1](np.full(4, 1.0, dtype=np.float32))    # live take 2
    audio = recorder.stop()

    np.testing.assert_array_equal(audio, np.full(4, 1.0, dtype=np.float32))


def test_a_normal_stop_is_not_stuck(monkeypatch):
    stream = FakeStream()
    monkeypatch.setattr(recorder_module, "_open_stream", lambda sr, cb: stream)
    recorder_module.audio_stuck.clear()
    recorder = recorder_module.Recorder()
    recorder.start()
    recorder.stop()
    assert stream.closed and not recorder_module.audio_stuck.is_set()
