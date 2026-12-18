"""No test reaches the network: a connection to anything but this machine is refused, and the test that tried fails.

CI's runners have the network and a developer's machine usually does, so a test that fetches something for real
passes there and fails, or skips quietly, everywhere else, and checks a provider's answer of the day rather than
pymetrix. Tests use fakes and recorded fixtures instead (the ``net`` fixture of tests/test_connector_search.py, the
connectors' recorded answers, scripts/fetch_dynare_examples.py for files that may not be kept here).

Importing this module puts the guard on ``socket``: a name lookup or a connection to a host that is not this machine
raises :class:`NetworkUsedInTest` (an ``OSError``, so the code under test takes its offline path, as it would without
a network) and is recorded with the test it happened in. The autouse fixture :func:`no_network` then fails that test,
naming the host, even when the code under test caught the error. HTTP connections are checked by
the host asked for as well, so a request through a proxy on this machine is caught too. Connections to this machine
(``localhost``, loopback addresses, Unix sockets) are allowed: some tests run a local server. A test that must use the network says
so with ``@pytest.mark.network``.

tests/conftest.py and each plugin's tests/conftest.py import the fixture from here.
"""

from __future__ import annotations

import http.client
import ipaddress
import os
import socket
import threading

import pytest

__all__ = ["NetworkUsedInTest", "no_network"]


class NetworkUsedInTest(OSError):
    """A test tried to reach a host other than this machine."""


_attempts: list[tuple[str, str]] = []  # (the test running then, from PYTEST_CURRENT_TEST; the host)
_lock = threading.Lock()
_allowed = threading.local()  # set while a test marked network runs (the test's own thread)
_allowed_all = False  # ... and for its other threads


def _local(host: object) -> bool:
    if host is None:
        return True
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    host = str(host).strip("[]").split("%")[0].lower()
    if host in ("", "localhost") or host.endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.is_loopback or address.is_unspecified


def _refuse(host: object) -> None:
    if _allowed_all or getattr(_allowed, "on", False) or _local(host):
        return
    with _lock:
        _attempts.append((os.environ.get("PYTEST_CURRENT_TEST", ""), str(host)))
    raise NetworkUsedInTest(f"tests do not use the network: {host} refused (use a fake, or mark the test network)")


def _host(address: object) -> object:
    return address[0] if isinstance(address, tuple) and address else None  # (host, port[, ...]); a path is local


_real_getaddrinfo = socket.getaddrinfo
_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex


def _getaddrinfo(host, *args, **kwargs):
    _refuse(host)
    return _real_getaddrinfo(host, *args, **kwargs)


def _connect(self, address):
    if self.family in (socket.AF_INET, socket.AF_INET6):
        _refuse(_host(address))
    return _real_connect(self, address)


def _connect_ex(self, address):
    if self.family in (socket.AF_INET, socket.AF_INET6):
        _refuse(_host(address))
    return _real_connect_ex(self, address)


_real_http_connect = http.client.HTTPConnection.connect


def _http_connect(self):
    # behind a proxy the socket goes to the proxy (often on this machine): the host asked for is the tunnel's (HTTPS)
    # or, for plain HTTP through a proxy, the absolute URL's, which http.client does not keep; urllib3 and urllib both
    # tunnel HTTPS, the case that matters
    _refuse(getattr(self, "_tunnel_host", None) or self.host)
    return _real_http_connect(self)


if socket.getaddrinfo is not _getaddrinfo:  # once, however many conftests import this
    socket.getaddrinfo = _getaddrinfo
    socket.socket.connect = _connect
    socket.socket.connect_ex = _connect_ex
    http.client.HTTPConnection.connect = _http_connect  # HTTPSConnection's connect calls this one first


@pytest.fixture(autouse=True)
def no_network(request):
    """Fail the test if it (or a fixture set up for it) tried to reach another host; let it if it is marked network."""
    global _allowed_all
    marked = request.node.get_closest_marker("network") is not None
    _allowed.on = _allowed_all = marked
    try:
        yield
    finally:
        _allowed.on = _allowed_all = False
    with _lock:
        mine = [host for test, host in _attempts if test.split(" (")[0] == request.node.nodeid]
        _attempts[:] = [(test, host) for test, host in _attempts if test.split(" (")[0] != request.node.nodeid]
    if mine:
        pytest.fail(f"the test reached for the network: {', '.join(sorted(set(mine)))} (use a fake or a recorded "
                    "fixture; tests/network_guard.py)", pytrace=False)
