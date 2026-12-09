import errno
import json
import socket
import struct
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import server


@pytest.mark.parametrize('error', (ConnectionResetError, BrokenPipeError, OSError))
@pytest.mark.parametrize('stage', ('end_headers', 'write'))
def test_response_disconnect_is_narrowly_handled(error, stage):
    handler = object.__new__(server.PathSCRequestHandler)
    handler.close_connection = False
    handler.send_response = Mock()
    handler.send_header = Mock()
    handler.end_headers = Mock()
    handler.wfile = Mock()
    target = handler.end_headers if stage == 'end_headers' else handler.wfile.write
    target.side_effect = error(errno.EIO if error is OSError else errno.ECONNRESET, 'test')
    if error is OSError:
        with pytest.raises(OSError, match='test'):
            handler._send_json({'test': True})
        assert not handler.close_connection
    else:
        handler._send_json({'test': True})
        assert handler.close_connection


def test_http_validation_concurrency_and_static_files(monkeypatch):
    started, release = Event(), Event()

    def simulate(**params):
        started.set()
        assert release.wait(5)
        return params

    monkeypatch.setattr(server, 'ENGINE', SimpleNamespace(run_interactive_simulation=simulate, cached_metrics={}))
    with server.ThreadingHTTPServer(('127.0.0.1', 0), server.PathSCRequestHandler) as httpd:
        thread = Thread(target=httpd.serve_forever, daemon=True)
        thread.start()

        def fetch(path):
            conn = HTTPConnection(*httpd.server_address, timeout=5)
            try:
                conn.request('GET', path)
                response = conn.getresponse()
                return response.status, response.read()
            finally:
                conn.close()

        try:
            for query in ('snr_db=NaN', 'seed=-1', 'uav_idx=16', 'seed=', 'seed=1&seed=2', 'biome=other'):
                assert fetch('/api/simulate?' + query)[0] == 400
            assert fetch('/')[0] == 200
            assert fetch('/results/evaluation_metrics.json')[0] == 200
            with ThreadPoolExecutor(max_workers=1) as pool:
                first = pool.submit(fetch, '/api/simulate?channel_type=awgn&seed=7')
                try:
                    assert started.wait(5)
                    assert fetch('/api/simulate')[0] == 503
                    assert fetch('/api/metrics')[0] == 200
                finally:
                    release.set()
                status, body = first.result(timeout=5)
                assert status == 200 and json.loads(body)['seed'] == 7
            assert fetch('/api/simulate')[0] == 200
        finally:
            httpd.shutdown()
            thread.join(timeout=5)


def test_client_can_reset_before_simulation_response(monkeypatch):
    started, release, finished = Event(), Event(), Event()

    def simulate(**params):
        started.set()
        assert release.wait(5)
        return {'payload': 'x' * 1_000_000}

    class Handler(server.PathSCRequestHandler):
        def finish(self):
            try:
                super().finish()
            finally:
                finished.set()

    monkeypatch.setattr(server, 'ENGINE', SimpleNamespace(run_interactive_simulation=simulate))
    with server.ThreadingHTTPServer(('127.0.0.1', 0), Handler) as httpd:
        httpd.handle_error = Mock()
        thread = Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            with socket.create_connection(httpd.server_address, timeout=5) as client:
                client.sendall(b'GET /api/simulate HTTP/1.1\r\nHost: localhost\r\n\r\n')
                assert started.wait(5)
                client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack('ii', 1, 0))
            release.set()
            assert finished.wait(5)
            httpd.handle_error.assert_not_called()
        finally:
            release.set()
            httpd.shutdown()
            thread.join(timeout=5)
