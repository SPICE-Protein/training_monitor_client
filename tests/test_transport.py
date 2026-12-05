# SPDX-License-Identifier: AGPL-3.0-or-later

import httpx

from training_monitor_client.transport import (USER_AGENT, AsyncTransport,
                                               Backoff, SyncTransport,
                                               upload_timeout)


def _sync(handler, retries=3):
    client = httpx.Client(transport=httpx.MockTransport(handler),
                          base_url="https://m.example")
    return SyncTransport("https://m.example", "tok", retries=retries,
                         backoff=Backoff(base=0), client=client)


def _async(handler, retries=3):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler),
                               base_url="https://m.example")
    return AsyncTransport("https://m.example", "tok", retries=retries,
                          backoff=Backoff(base=0), client=client)


def test_a_transient_status_is_retried_until_it_succeeds():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(204 if len(seen) == 3 else 503)

    reply = _sync(handler).post_json("/x", {"a": 1})
    assert reply.ok
    assert len(seen) == 3


def test_the_same_body_is_sent_on_each_attempt():
    bodies = []

    def handler(request):
        bodies.append(request.content)
        return httpx.Response(503 if len(bodies) < 2 else 204)

    _sync(handler).post_json("/x", {"a": 1})
    assert bodies[0] == bodies[1]


def test_retries_run_out_and_the_last_reply_is_returned():
    def handler(request):
        return httpx.Response(503)

    reply = _sync(handler, retries=2).post_json("/x", {})
    assert reply.status == 503
    assert not reply.ok


def test_a_rejected_body_is_not_repeated():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(422)

    reply = _sync(handler).post_json("/x", {})
    assert reply.status == 422
    assert len(seen) == 1


def test_a_connection_error_becomes_a_reply_not_an_exception():
    seen = []

    def handler(request):
        seen.append(request)
        raise httpx.ConnectError("down")

    reply = _sync(handler, retries=2).post_json("/x", {})
    assert reply.status == 0
    assert not reply.ok
    assert len(seen) == 3


def test_json_is_parsed_and_a_non_json_body_is_empty():
    def handler(request):
        return httpx.Response(200, json={"id": "abc"})

    reply = _sync(handler).get_json("/x")
    assert reply.json() == {"id": "abc"}

    def text(request):
        return httpx.Response(200, text="<html>")

    assert _sync(text).get_json("/x").json() == {}


def test_bytes_carry_their_content_type_and_query():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(201)

    reply = _sync(handler).post_bytes(
        "/media", b"pdb", "chemical/x-pdb", {"run": "1hyq"})
    assert reply.status == 201
    assert seen[0].headers["content-type"] == "chemical/x-pdb"
    assert seen[0].url.params["run"] == "1hyq"


def test_a_file_is_streamed_with_its_size_and_type(tmp_path):
    path = tmp_path / "1hyq.pdb"
    path.write_bytes(b"ATOM")
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(201)

    reply = _sync(handler).post_file("/media", str(path), "chemical/x-pdb",
                                     {"run": "r"})
    assert reply.status == 201
    assert seen[0].content == b"ATOM"
    assert seen[0].headers["content-length"] == "4"
    assert seen[0].headers["content-type"] == "chemical/x-pdb"
    assert seen[0].url.params["run"] == "r"


def test_a_file_is_reopened_for_a_retry(tmp_path):
    path = tmp_path / "weights.bin"
    path.write_bytes(b"x" * 10)
    bodies = []

    def handler(request):
        bodies.append(request.content)
        return httpx.Response(503 if len(bodies) < 2 else 201)

    reply = _sync(handler, retries=2).post_file("/a", str(path), "application/x")
    assert reply.ok
    assert bodies == [b"x" * 10, b"x" * 10]


def test_upload_timeout_grows_with_the_body():
    assert upload_timeout(1 << 20, 10.0) == 60.0
    assert upload_timeout(512 << 20, 10.0) == 512.0


def test_a_file_upload_gets_a_read_timeout_for_the_hash(tmp_path):
    path = tmp_path / "ckpt.bin"
    path.write_bytes(b"x" * (2 << 20))
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(201)

    assert _sync(handler).post_file("/a", str(path), "application/x").ok
    assert seen[0].extensions["timeout"]["read"] == 60.0


def test_a_missing_file_is_a_reply_not_an_exception(tmp_path):
    reply = _sync(lambda request: httpx.Response(201)).post_file(
        "/a", str(tmp_path / "missing"), "application/x")
    assert reply.status == 0
    assert not reply.ok


def test_the_user_agent_names_the_installed_version():
    import training_monitor_client

    assert USER_AGENT == (f"training-monitor-client/"
                          f"{training_monitor_client.__version__}")


def test_the_token_and_user_agent_are_on_every_request():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(204)

    _sync(handler).post_json("/x", {})
    assert seen[0].headers["authorization"] == "Bearer tok"
    assert seen[0].headers["user-agent"].startswith("training-monitor-client/")


def test_retry_after_sets_the_wait(monkeypatch):
    slept = []
    monkeypatch.setattr("training_monitor_client.transport.time.sleep",
                        lambda seconds: slept.append(seconds))

    def handler(request):
        if len(slept) == 0:
            return httpx.Response(429, headers={"Retry-After": "7"})
        return httpx.Response(204)

    _sync(handler).post_json("/x", {})
    assert slept == [7.0]


async def test_async_retries_the_same_way():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(204 if len(seen) == 2 else 500)

    reply = await _async(handler).post_json("/x", {"a": 1})
    assert reply.ok
    assert len(seen) == 2


async def test_async_streams_a_file_too(tmp_path):
    path = tmp_path / "mesh.glb"
    path.write_bytes(b"glTF")
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(201)

    reply = await _async(handler).post_file("/media", str(path),
                                           "model/gltf-binary")
    assert reply.ok
    assert seen[0].content == b"glTF"
    assert seen[0].headers["content-length"] == "4"


async def test_async_connection_errors_do_not_propagate():
    def handler(request):
        raise httpx.ConnectError("down")

    reply = await _async(handler, retries=1).post_json("/x", {})
    assert reply.status == 0


def test_post_files_sends_multipart_with_destinations(tmp_path):
    first = tmp_path / "a.log"; first.write_bytes(b"one")
    second = tmp_path / "b.log"; second.write_bytes(b"two")

    class Recorder(httpx.BaseTransport):
        """MockTransport buffers the body, which cannot join a multipart
        stream, so keep the request and read the stream ourselves."""

        def __init__(self):
            self.requests = []

        def handle_request(self, request):
            self.requests.append(request)
            return httpx.Response(201)

    recorder = Recorder()
    client = httpx.Client(transport=recorder, base_url="https://m.example")
    sender = SyncTransport("https://m.example", "tok", backoff=Backoff(base=0),
                           client=client)
    reply = sender.post_files("/files/upload", {
        "runs/r/a.log": str(first), "runs/r/b.log": str(second)})
    assert reply.status == 201
    def flatten(chunk):
        if isinstance(chunk, bytes):
            return chunk
        if isinstance(chunk, str):
            return chunk.encode()
        return b"".join(flatten(part) for part in chunk)

    request = recorder.requests[0]
    body = b"".join(flatten(chunk) for chunk in request.stream)
    assert b"runs/r/a.log" in body and b"runs/r/b.log" in body
    assert b'filename="a.log"' in body and b'filename="b.log"' in body
