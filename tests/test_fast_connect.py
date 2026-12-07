import socket
import time
from unittest.mock import patch
from urllib.error import URLError

import transcriber as t

# RFC 5737 TEST-NET-1: never answers. Depending on the host's routes a connect
# either hangs (the case that cost 61 s live) or fails at once; both must
# leave the next address to win quickly.
SILENT = "192.0.2.1"


def _listener():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(4)
    return server


def _closed_port():
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    return port


def _infos(*addresses):
    return [
        (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", address)
        for address in addresses
    ]


def test_a_silent_first_address_does_not_hold_the_connection():
    server = _listener()
    port = server.getsockname()[1]
    try:
        with patch.object(t.socket, "getaddrinfo", return_value=_infos((SILENT, port), ("127.0.0.1", port))):
            started = time.monotonic()
            sock = t._connect_fast(("api.example", port), timeout=30)
            elapsed = time.monotonic() - started
        try:
            assert sock.getpeername() == ("127.0.0.1", port)
            assert elapsed < 1.5
            assert sock.gettimeout() == 30
        finally:
            sock.close()
    finally:
        server.close()


def test_a_refused_address_hands_over_at_once():
    server = _listener()
    port = server.getsockname()[1]
    try:
        with patch.object(
            t.socket, "getaddrinfo",
            return_value=_infos(("127.0.0.1", _closed_port()), ("127.0.0.1", port)),
        ), patch.object(t, "CONNECT_ATTEMPT_DELAY_SEC", 5.0):
            started = time.monotonic()
            sock = t._connect_fast(("api.example", port), timeout=30)
            elapsed = time.monotonic() - started
        sock.close()
        assert elapsed < 1.0
    finally:
        server.close()


def test_a_dead_network_fails_fast_as_a_connect_failure():
    with patch.object(t.socket, "getaddrinfo", return_value=_infos((SILENT, 443), (SILENT, 444))), \
            patch.object(t, "CONNECT_TIMEOUT_SEC", 0.6):
        started = time.monotonic()
        try:
            t._connect_fast(("api.example", 443), timeout=30)
        except OSError as error:
            failure = error
        else:
            raise AssertionError("connected to a silent address")
        elapsed = time.monotonic() - started
    assert elapsed < 1.5
    # Raised as a connect failure: paused and retried later, never counted
    # against the recording.
    assert t._is_connect_failure(URLError(failure))


def test_a_win_by_a_later_address_is_logged():
    server = _listener()
    port = server.getsockname()[1]
    try:
        with patch.object(
            t.socket, "getaddrinfo",
            return_value=_infos(("127.0.0.1", _closed_port()), ("127.0.0.1", port)),
        ), patch.object(t.logger, "info") as info:
            t._connect_fast(("api.example", port), timeout=30).close()
        assert "address 2 of 2" in info.call_args[0][0]
    finally:
        server.close()


def test_families_alternate_from_the_resolvers_first_choice():
    v6a, v6b = (socket.AF_INET6, 1), (socket.AF_INET6, 2)
    v4a, v4b = (socket.AF_INET, 3), (socket.AF_INET, 4)
    ordered = t._interleaved([v6a, v6b, v4a, v4b])
    assert ordered == [v6a, v4a, v6b, v4b]
    assert t._interleaved([v4a, v4b]) == [v4a, v4b]
    assert t._interleaved([]) == []


def test_provider_requests_use_the_racing_connection():
    handlers = [type(handler) for handler in t._OPENER.handlers]
    assert t._FastConnectHTTPSHandler in handlers
    assert t.HTTPSHandler not in handlers
    conn = t._FastConnectHTTPSConnection("api.mistral.ai")
    assert conn._create_connection is t._connect_fast
