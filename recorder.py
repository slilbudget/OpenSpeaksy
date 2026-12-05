import ctypes
import logging
import threading
import time

import numpy as np

logger = logging.getLogger("openspeaksy")

START_MAX_ATTEMPTS = 2
START_RETRY_DELAY_SEC = 0.1
# How long stop() waits for Core Audio to let go of the queue. Normally a
# few milliseconds; see audio_stuck for when a driver wedges it.
STREAM_CLOSE_WAIT_SEC = 2.0

# Native macOS Audio Queue Services (AudioToolbox). Avoids PortAudio's AUHAL
# backend, whose kAudioOutputUnitProperty_IsRunning listener (startStopCallback)
# calls AudioUnitGetProperty from Core Audio's IO thread and deadlocks against
# AudioOutputUnitStop's AUHAL -> HALB_Mutex lock order. AudioQueue captures
# directly through Core Audio's HAL + converter in shared mode (never altering
# hardware sample rate or taking exclusive access), runs callbacks off the
# real-time IO thread, and flushes the final partial buffer synchronously on
# AudioQueueStop(queue, True).
AUDIO_TOOLBOX_PATH = "/System/Library/Frameworks/AudioToolbox.framework/AudioToolbox"
BUFFER_COUNT = 4
BUFFER_DURATION_SEC = 0.1

_FORMAT_LPCM = int.from_bytes(b"lpcm", "big")
_FORMAT_FLAGS_FLOAT_PACKED = (1 << 0) | (1 << 3)  # IsFloat | IsPacked
_ERR_ENQUEUE_DURING_RESET = -66632                # kAudioQueueErr_EnqueueDuringReset

# Set when a stream never finished closing. Kept as a safety net against a
# wedged Bluetooth/Continuity driver: the close runs on its own thread so the
# captured audio is never held hostage, and the app restarts once idle (main.py).
audio_stuck = threading.Event()


class _AudioStreamBasicDescription(ctypes.Structure):
    _fields_ = [
        ("mSampleRate", ctypes.c_double),
        ("mFormatID", ctypes.c_uint32),
        ("mFormatFlags", ctypes.c_uint32),
        ("mBytesPerPacket", ctypes.c_uint32),
        ("mFramesPerPacket", ctypes.c_uint32),
        ("mBytesPerFrame", ctypes.c_uint32),
        ("mChannelsPerFrame", ctypes.c_uint32),
        ("mBitsPerChannel", ctypes.c_uint32),
        ("mReserved", ctypes.c_uint32),
    ]


class _AudioQueueBuffer(ctypes.Structure):
    _fields_ = [
        ("mAudioDataBytesCapacity", ctypes.c_uint32),
        ("mAudioData", ctypes.c_void_p),
        ("mAudioDataByteSize", ctypes.c_uint32),
        ("mUserData", ctypes.c_void_p),
        ("mPacketDescriptionCapacity", ctypes.c_uint32),
        ("mPacketDescriptions", ctypes.c_void_p),
        ("mPacketDescriptionCount", ctypes.c_uint32),
    ]


_AQ_INPUT_CALLBACK = ctypes.CFUNCTYPE(
    None,
    ctypes.c_void_p,                    # inUserData
    ctypes.c_void_p,                    # inAQ
    ctypes.POINTER(_AudioQueueBuffer),  # inBuffer
    ctypes.c_void_p,                    # inStartTime
    ctypes.c_uint32,                    # inNumberPacketDescriptions
    ctypes.c_void_p,                    # inPacketDescs
)

_audio_toolbox = None
_audio_toolbox_lock = threading.Lock()


def _load_audio_toolbox():
    global _audio_toolbox
    with _audio_toolbox_lock:
        if _audio_toolbox is not None:
            return _audio_toolbox
        at = ctypes.cdll.LoadLibrary(AUDIO_TOOLBOX_PATH)
        at.AudioQueueNewInput.argtypes = [
            ctypes.POINTER(_AudioStreamBasicDescription),
            _AQ_INPUT_CALLBACK,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        at.AudioQueueNewInput.restype = ctypes.c_int32

        at.AudioQueueAllocateBuffer.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.POINTER(_AudioQueueBuffer)),
        ]
        at.AudioQueueAllocateBuffer.restype = ctypes.c_int32

        at.AudioQueueEnqueueBuffer.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_AudioQueueBuffer),
            ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        at.AudioQueueEnqueueBuffer.restype = ctypes.c_int32

        at.AudioQueueStart.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        at.AudioQueueStart.restype = ctypes.c_int32

        at.AudioQueueStop.argtypes = [ctypes.c_void_p, ctypes.c_uint8]
        at.AudioQueueStop.restype = ctypes.c_int32

        at.AudioQueueDispose.argtypes = [ctypes.c_void_p, ctypes.c_uint8]
        at.AudioQueueDispose.restype = ctypes.c_int32

        _audio_toolbox = at
        return at


class _AudioQueueStream:
    """One macOS AudioQueue input capture session (mono float32 LPCM)."""

    def __init__(self, samplerate, on_samples):
        self._at = _load_audio_toolbox()
        self._queue = ctypes.c_void_p()
        self._buffers = []
        self._stopping = threading.Event()
        self.active = False

        def on_input(_user_data, aq, buf_ptr, _start_time, _num_packets, _packet_descs):
            try:
                buf = buf_ptr.contents
                nbytes = buf.mAudioDataByteSize
                if buf.mAudioData and nbytes >= 4:
                    aligned = nbytes - (nbytes % 4)
                    raw = ctypes.string_at(buf.mAudioData, aligned)
                    on_samples(np.frombuffer(raw, dtype="<f4").copy())
                if not self._stopping.is_set():
                    err = self._at.AudioQueueEnqueueBuffer(aq, buf_ptr, 0, None)
                    if (
                        err != 0
                        and err != _ERR_ENQUEUE_DURING_RESET
                        and not self._stopping.is_set()
                    ):
                        logger.warning(f"audio buffer enqueue failed (OSStatus {err})")
            except Exception as e:
                logger.error(f"audio callback error: {e}")

        # Keep a strong reference to the C callback for the queue's full life.
        self._callback_ref = _AQ_INPUT_CALLBACK(on_input)

        asbd = _AudioStreamBasicDescription(
            mSampleRate=float(samplerate),
            mFormatID=_FORMAT_LPCM,
            mFormatFlags=_FORMAT_FLAGS_FLOAT_PACKED,
            mBytesPerPacket=4,
            mFramesPerPacket=1,
            mBytesPerFrame=4,
            mChannelsPerFrame=1,
            mBitsPerChannel=32,
            mReserved=0,
        )
        err = self._at.AudioQueueNewInput(
            ctypes.byref(asbd),
            self._callback_ref,
            None,
            None,
            None,
            0,
            ctypes.byref(self._queue),
        )
        if err != 0 or not self._queue.value:
            self._queue = None
            raise RuntimeError(f"AudioQueueNewInput failed (OSStatus {err})")

        buffer_bytes = max(1, int(round(samplerate * BUFFER_DURATION_SEC))) * 4
        try:
            for _ in range(BUFFER_COUNT):
                buf_ptr = ctypes.POINTER(_AudioQueueBuffer)()
                err = self._at.AudioQueueAllocateBuffer(
                    self._queue, buffer_bytes, ctypes.byref(buf_ptr)
                )
                if err != 0:
                    raise RuntimeError(f"AudioQueueAllocateBuffer failed (OSStatus {err})")
                err = self._at.AudioQueueEnqueueBuffer(self._queue, buf_ptr, 0, None)
                if err != 0:
                    raise RuntimeError(f"AudioQueueEnqueueBuffer failed (OSStatus {err})")
                self._buffers.append(buf_ptr)
        except Exception:
            self.close()
            raise

    def start(self):
        err = self._at.AudioQueueStart(self._queue, None)
        if err != 0:
            raise RuntimeError(f"AudioQueueStart failed (OSStatus {err})")
        self.active = True

    def stop(self):
        self._stopping.set()
        queue = self._queue
        if not queue or not self.active:
            return
        self.active = False
        err = self._at.AudioQueueStop(queue, 1)
        if err != 0:
            raise RuntimeError(f"AudioQueueStop failed (OSStatus {err})")

    def close(self):
        self._stopping.set()
        self.active = False
        queue = self._queue
        self._queue = None
        if not queue:
            return
        err = self._at.AudioQueueDispose(queue, 1)
        if err != 0:
            raise RuntimeError(f"AudioQueueDispose failed (OSStatus {err})")


def _open_stream(samplerate, on_samples):
    return _AudioQueueStream(samplerate, on_samples)


class Recorder:
    def __init__(self, samplerate=16000):
        self.samplerate = samplerate
        self._stream = None
        self._chunks = []
        self._lock = threading.Lock()
        self._recording = False

    def _append_samples(self, samples, session_chunks=None):
        with self._lock:
            if self._recording and (
                session_chunks is None or session_chunks is self._chunks
            ):
                self._chunks.append(samples)

    @staticmethod
    def _close_stream(stream, context):
        try:
            if stream.active:
                stream.stop()
        except Exception as e:
            logger.error(f"{context} stream stop error: {e}")
        try:
            stream.close()
        except Exception as e:
            logger.error(f"{context} stream close error: {e}")

    def _close_aside(self, stream, context):
        """
        Close the stream on its own thread and wait up to
        STREAM_CLOSE_WAIT_SEC. Returns whether it closed; if not, the thread
        stays blocked where Core Audio holds it, and audio_stuck is set.
        """
        closed = threading.Event()

        def close():
            self._close_stream(stream, context)
            closed.set()

        threading.Thread(target=close, name="audio-close", daemon=True).start()
        if closed.wait(STREAM_CLOSE_WAIT_SEC):
            return True
        audio_stuck.set()
        logger.error(
            f"{context} stream did not stop within {STREAM_CLOSE_WAIT_SEC:g} s "
            "(Core Audio stuck); continuing without it"
        )
        return False

    def start(self):
        # Defensive: clean up orphan stream if previous recording was abandoned
        # (watchdog reset, lost key-up event)
        with self._lock:
            orphan = self._stream
            self._stream = None
            self._recording = False
        if orphan is not None:
            self._close_aside(orphan, "orphan")

        # Core Audio stays in shared mode: AudioQueue uses the system's default
        # input and converts its native rate -> 16 kHz PCM without changing
        # hardware parameters or taking exclusive ownership from FaceTime,
        # browser calls, or recording apps. A Bluetooth/Continuity device switch
        # can make the first open/start fail transiently (e.g.
        # kAudioQueueErr_CannotStartYet) while Core Audio refreshes its default
        # input. Retry once before abandoning the cycle.
        for attempt in range(1, START_MAX_ATTEMPTS + 1):
            chunks = []
            with self._lock:
                self._chunks = chunks
                self._recording = True

            stream = None
            try:
                stream = _open_stream(
                    self.samplerate,
                    lambda samples, target=chunks: self._append_samples(samples, target),
                )
                with self._lock:
                    self._stream = stream
                stream.start()
                return
            except Exception as error:
                with self._lock:
                    self._stream = None
                    self._recording = False
                    self._chunks = []
                if stream is not None:
                    self._close_stream(stream, "failed-start")
                if attempt == START_MAX_ATTEMPTS:
                    raise
                logger.warning(
                    f"audio input start failed on attempt "
                    f"{attempt}/{START_MAX_ATTEMPTS}: {error}; retrying"
                )
                time.sleep(START_RETRY_DELAY_SEC)

    def stop(self):
        with self._lock:
            stream = self._stream
            self._stream = None
        if stream is not None:
            # Keep _recording True across stop so AudioQueueStop(q, 1) flushes
            # the final partial buffer into _chunks before returning. Device
            # changes and Continuity/Bluetooth disconnects can make stop/close
            # fail or hang; preserve already-captured audio regardless.
            self._close_aside(stream, "recording")

        with self._lock:
            self._recording = False
            chunks = self._chunks
            self._chunks = []
        if chunks:
            return np.concatenate(chunks, axis=0).flatten()
        return np.array([], dtype="float32")
