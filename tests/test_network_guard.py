"""The guard that keeps the tests off the network (tests/network_guard.py)."""

from __future__ import annotations

import os
import socket
import threading

import pytest

import network_guard
from network_guard import NetworkUsedInTest


def _take_mine() -> list[str]:
    """The hosts this test reached for, taken off the record (so the guard does not fail the test for them)."""
    me = os.environ["PYTEST_CURRENT_TEST"].split(" (")[0]
    with network_guard._lock:
        mine = [host for test, host in network_guard._attempts if test.split(" (")[0] == me]
        network_guard._attempts[:] = [(t, h) for t, h in network_guard._attempts if t.split(" (")[0] != me]
    return mine


def test_other_hosts_are_refused_and_recorded():
    with pytest.raises(NetworkUsedInTest):
        socket.getaddrinfo("example.com", 443)
    with pytest.raises(NetworkUsedInTest):
        socket.create_connection(("192.0.2.1", 80), timeout=0.1)  # TEST-NET-1: nothing is there anyway
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(NetworkUsedInTest):
            sock.connect(("198.51.100.7", 443))
        with pytest.raises(NetworkUsedInTest):
            sock.connect_ex(("203.0.113.9", 443))
    finally:
        sock.close()
    assert sorted(_take_mine()) == ["192.0.2.1", "198.51.100.7", "203.0.113.9", "example.com"]


def test_the_refusal_is_an_oserror_so_code_takes_its_offline_path():
    try:
        socket.getaddrinfo("pypi.org", 443)
    except OSError as exc:  # what code that handles being offline catches
        assert isinstance(exc, NetworkUsedInTest) and "pypi.org" in str(exc)
    assert _take_mine() == ["pypi.org"]


def test_a_refusal_in_another_thread_is_recorded_too():
    def fetch():
        try:
            socket.getaddrinfo("data-api.ecb.europa.eu", 443)
        except OSError:
            pass

    worker = threading.Thread(target=fetch)
    worker.start()
    worker.join()
    assert _take_mine() == ["data-api.ecb.europa.eu"]


def test_this_machine_is_allowed():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    try:
        client = socket.create_connection(server.getsockname(), timeout=5)
        client.close()
    finally:
        server.close()
    socket.getaddrinfo("localhost", 80)
    for host in ("localhost", "127.0.0.1", "::1", "[::1]", "0.0.0.0", "app.localhost", None):
        network_guard._refuse(host)  # nothing raised
    assert _take_mine() == []


@pytest.mark.network
def test_a_test_marked_network_may_reach_other_hosts():
    network_guard._refuse("example.com")  # nothing raised, nothing recorded (no lookup is made here)
    assert _take_mine() == []


def test_a_request_through_a_proxy_on_this_machine_is_caught_by_the_host_asked_for():
    import http.client

    connection = http.client.HTTPSConnection("127.0.0.1", 9)  # a proxy here: the socket would be local
    connection.set_tunnel("api.worldbank.org", 443)
    with pytest.raises(NetworkUsedInTest):
        connection.connect()
    connection.close()
    local = http.client.HTTPConnection("127.0.0.1", 9)
    with pytest.raises(OSError) as refused:  # nothing listens on the discard port: an ordinary refusal, not the guard's
        local.connect()
    assert not isinstance(refused.value, NetworkUsedInTest)
    assert _take_mine() == ["api.worldbank.org"]
