"""Verify an installed xAI package with local mock transports only.

Run this file from outside the source checkout after installing the exact
Core and xAI artifacts being evaluated. The checker intentionally uses only
the standard library until distribution versions and installed-file
provenance have passed validation.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import importlib.metadata as metadata
import importlib.util
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import sys
from typing import Any


MODELS = ("grok-4.7", "grok-4.6", "grok-4.5")
CORE_DIST = "llm-api-adapter"
XAI_DIST = "llm-api-adapter-xai"
ENTRY_POINT_GROUP = "llm_api_adapter.organizations"
FROZEN_CATALOGUE_CANONICAL_SHA256 = "8af241d8dcdb3e66bbf8be4c63846981840bb323eb48f040523f65d00ea748b2"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-core", required=True, help="Exact Core distribution version")
    parser.add_argument("--expected-xai", required=True, help="Exact xAI distribution version")
    parser.add_argument("--mode", required=True, choices=("base", "extras"))
    return parser


def _fail(message: str) -> None:
    raise RuntimeError(message)


def _distribution(name: str, expected: str):
    try:
        distribution = metadata.distribution(name)
    except metadata.PackageNotFoundError as error:
        _fail(f"distribution {name!r} is not installed")
        raise AssertionError from error
    actual = distribution.version
    if actual != expected:
        _fail(f"{name} version mismatch: expected {expected!r}, found {actual!r}")
    return distribution


def _recorded_files(distribution) -> set[Path]:
    files = distribution.files
    if not files:
        _fail(f"{distribution.metadata['Name']} has no installed RECORD/file inventory")
    return {Path(distribution.locate_file(item)).resolve() for item in files}


def _verify_provenance(core, xai) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    installed_roots = (Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve())
    checkout_root = Path(__file__).resolve().parents[5]
    artifact_details: dict[str, dict[str, Any]] = {}
    for distribution in (core, xai):
        name = distribution.metadata["Name"]
        direct_url = distribution.read_text("direct_url.json")
        safe_direct_url: dict[str, Any] | None = None
        if direct_url:
            try:
                direct = json.loads(direct_url)
            except json.JSONDecodeError as error:
                _fail(f"{name} has invalid direct_url.json: {error}")
            if direct.get("dir_info", {}).get("editable") is True:
                _fail(f"{name} is installed in editable mode")
            safe_direct_url = {
                "archive_info": direct.get("archive_info"),
                "dir_info": direct.get("dir_info"),
                "vcs_info": direct.get("vcs_info"),
                "url_present": bool(direct.get("url")),
            }
        files = _recorded_files(distribution)
        if any(path == checkout_root or checkout_root in path.parents for path in files):
            _fail(f"{name} RECORD includes the checker checkout")
        if not any(root == path or root in path.parents for root in installed_roots for path in files):
            _fail(f"{name} RECORD files are outside the active Python installation")
        metadata_path = Path(distribution._path).resolve()
        if not any(root == metadata_path or root in metadata_path.parents for root in installed_roots):
            _fail(f"{name} metadata is outside the active Python installation")
        record_text = distribution.read_text("RECORD")
        if not record_text:
            _fail(f"{name} has no readable RECORD")
        artifact_details[name] = {
            "dist_info": str(metadata_path),
            "record_sha256": hashlib.sha256(record_text.encode("utf-8")).hexdigest(),
            "recorded_files": len(files),
            "direct_url": safe_direct_url,
        }

    core_spec = importlib.util.find_spec("llm_api_adapter")
    xai_spec = importlib.util.find_spec("llm_api_adapter_xai")
    if core_spec is None or not core_spec.origin or xai_spec is None or not xai_spec.origin:
        _fail("SDK package module could not be resolved")
    origins = {
        "core": str(Path(core_spec.origin).resolve()),
        "xai": str(Path(xai_spec.origin).resolve()),
    }
    for name, origin, distribution in (
        ("Core", origins["core"], core),
        ("xAI", origins["xai"], xai),
    ):
        if origin not in {str(path) for path in _recorded_files(distribution)}:
            _fail(f"{name} module origin is not owned by its installed distribution RECORD: {origin}")
        if checkout_root == Path(origin) or checkout_root in Path(origin).parents:
            _fail(f"{name} module resolves inside the checker checkout: {origin}")
        artifact_details[distribution.metadata["Name"]]["module_origin"] = origin
        artifact_details[distribution.metadata["Name"]]["module_sha256"] = hashlib.sha256(Path(origin).read_bytes()).hexdigest()
    return origins, artifact_details


def _verify_loaded_runtime_modules(core, xai) -> dict[str, int]:
    counts: dict[str, int] = {}
    for package, distribution in (("llm_api_adapter", core), ("llm_api_adapter_xai", xai)):
        owned = {str(path) for path in _recorded_files(distribution)}
        loaded = 0
        for name, module in tuple(sys.modules.items()):
            if name != package and not name.startswith(package + "."):
                continue
            origin = getattr(module, "__file__", None)
            if origin is None:
                continue
            resolved = str(Path(origin).resolve())
            if resolved not in owned:
                _fail(f"loaded runtime module {name!r} is not owned by {distribution.metadata['Name']} RECORD: {resolved}")
            loaded += 1
        if loaded == 0:
            _fail(f"no runtime modules were loaded for {distribution.metadata['Name']}")
        counts[distribution.metadata["Name"]] = loaded
    return counts


def _clean_environment(mode: str) -> None:
    sensitive = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL|WORKSPACE)", re.I)
    removed = [name for name in os.environ if sensitive.search(name)]
    for name in removed:
        os.environ.pop(name, None)
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    if mode == "base":
        httpx_loaded = [name for name in sys.modules if name == "httpx" or name.startswith("httpx.")]
        pydantic_loaded = [name for name in sys.modules if name == "pydantic" or name.startswith("pydantic.")]
        if httpx_loaded or pydantic_loaded:
            _fail(f"base checker preloaded optional modules: HTTPX={httpx_loaded}, Pydantic={pydantic_loaded}")
        if importlib.util.find_spec("httpx") is not None:
            _fail("base mode requires HTTPX to be genuinely absent")


def _block_external_network() -> list[tuple[str, str]]:
    blocked: list[tuple[str, str]] = []

    def is_loopback(value: Any) -> bool:
        if isinstance(value, (tuple, list)):
            value = value[0] if value else None
        if isinstance(value, bytes):
            value = value.decode("ascii", errors="replace")
        if value in (None, "", "localhost"):
            return True
        try:
            return ipaddress.ip_address(str(value).split("%", 1)[0]).is_loopback
        except ValueError:
            return False

    def audit(event: str, args: tuple[Any, ...]) -> None:
        if event not in {"socket.connect", "socket.connect_ex", "socket.getaddrinfo", "socket.sendto"}:
            return
        target = args[0] if event == "socket.getaddrinfo" else args[1]
        if not is_loopback(target):
            blocked.append((event, repr(target)))
            raise RuntimeError(f"external network access blocked: {target!r}")

    sys.addaudithook(audit)
    return blocked


class _LocalTransport:
    """Collect facts from the real transport clients routed to local mocks."""

    def __init__(self):
        self.requests: list[tuple[str, dict[str, Any], bool]] = []
        self.uploads: list[tuple[str, dict[str, Any]]] = []
        self.operations: list[tuple[str, str, bool]] = []

    @staticmethod
    def _response(model: str, stream: bool, request: dict[str, Any]):
        usage = {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10,
                 "input_tokens_details": {"cached_tokens": 2}, "cost_in_usd_ticks": 2500000000}
        text = (
            '{"answer":"ok"}'
            if request.get("text", {}).get("format")
            else f"mocked {'stream' if stream else 'chat'} {model}"
        )
        return {
            "object": "response", "id": "local-response", "model": model,
            "status": "completed", "output": [{"type": "message", "role": "assistant",
                "status": "completed", "content": [{"type": "output_text", "text": text}]}],
            "usage": usage,
        }

class _MockRequestsResponse:
    def __init__(self, body: dict[str, Any], *, stream: bool):
        self.body = body
        self.stream = stream

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self.body

    def iter_lines(self, decode_unicode: bool = False):
        text = self.body["output"][0]["content"][0]["text"]
        for frame in _sse_frames(self.body, text):
            yield frame if decode_unicode else frame.encode("utf-8")

    def close(self) -> None:
        return None


def _sse_frames(body: dict[str, Any], text: str) -> tuple[str, ...]:
    return (
        "event: response.reasoning_summary_text.delta",
        "data: " + json.dumps({"type": "response.reasoning_summary_text.delta", "delta": "local reasoning"}),
        "",
        "event: response.output_text.delta",
        "data: " + json.dumps({"type": "response.output_text.delta", "delta": text}),
        "",
        "event: response.completed",
        "data: " + json.dumps({"type": "response.completed", "response": body}),
        "",
    )


def _install_local_http_mocks(local: _LocalTransport, mode: str):
    """Route real Requests/HTTPX transports to in-process mock handlers."""
    restorers = []
    import requests

    original_requests_post = requests.post

    def requests_post(url, **kwargs):
        timeout = kwargs.get("timeout")
        if str(url).endswith("/v1/files"):
            raw_fields = kwargs.get("data") or ()
            field_items = raw_fields.items() if hasattr(raw_fields, "items") else raw_fields
            fields = tuple((name, str(value)) for name, value in field_items)
            files = kwargs.get("files") or {}
            file_rows = []
            file_items = files.items() if hasattr(files, "items") else files
            for field, value in file_items:
                filename, content, content_type = value
                file_rows.append(type("FilePart", (), {"field_name": field, "filename": filename, "content": content, "content_type": content_type})())
            prepared = requests.Request("POST", str(url), data=raw_fields, files=files).prepare()
            multipart_body = prepared.body.decode("utf-8", errors="replace")
            local.uploads.append((str(url), {"fields": fields, "files": file_rows, "timeout": timeout, "body": multipart_body}))
            local.operations.append(("upload", str(url), False))
            return _MockRequestsResponse({"id": f"file-{len(local.uploads)}"}, stream=False)
        payload = dict(kwargs.get("json") or {})
        stream = bool(kwargs.get("stream", False))
        local.requests.append((str(url), payload, stream))
        local.operations.append(("request", str(url), stream))
        return _MockRequestsResponse(local._response(payload["model"], stream, payload), stream=stream)

    requests.post = requests_post
    restorers.append(lambda: setattr(requests, "post", original_requests_post))

    if mode == "extras":
        import httpx

        original_client = httpx.Client
        original_async_client = httpx.AsyncClient

        def handler(request):
            timeout = request.extensions.get("timeout")
            if request.url.path.endswith("/v1/files"):
                raw_body = request.read()
                body_text = raw_body.decode("utf-8", errors="replace")
                expiry = re.search(r'name="expires_after"\r\n\r\n([^\r]+)', body_text)
                file_content = re.search(r'filename="document\.pdf"\r\nContent-Type: application/pdf\r\n\r\n(.*?)\r\n--', body_text, re.S)
                if expiry is None or file_content is None:
                    raise AssertionError("HTTPX multipart request did not contain ordered expiry and PDF fields")
                local.uploads.append((str(request.url), {
                    "fields": (("expires_after", expiry.group(1)),),
                    "files": [type("FilePart", (), {"content": file_content.group(1).encode("utf-8")})()],
                    "timeout": timeout.get("write") if isinstance(timeout, dict) else timeout,
                    "body": body_text,
                }))
                local.operations.append(("upload", str(request.url), False))
                return httpx.Response(200, json={"id": f"file-{len(local.uploads)}"})
            payload = json.loads(request.read().decode("utf-8"))
            stream = bool(payload.get("stream", False))
            local.requests.append((str(request.url), payload, stream))
            local.operations.append(("request", str(request.url), stream))
            body = local._response(payload["model"], stream, payload)
            if stream:
                text = body["output"][0]["content"][0]["text"]
                content = "\n".join(_sse_frames(body, text)).encode("utf-8")
                return httpx.Response(200, content=content, headers={"content-type": "text/event-stream"})
            return httpx.Response(200, json=body)

        def local_httpx_client(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            return original_client(*args, **kwargs)

        def local_httpx_async_client(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            return original_async_client(*args, **kwargs)

        httpx.Client = local_httpx_client
        httpx.AsyncClient = local_httpx_async_client
        restorers.append(lambda: setattr(httpx, "Client", original_client))
        restorers.append(lambda: setattr(httpx, "AsyncClient", original_async_client))
    return restorers


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _pydantic_available() -> bool:
    try:
        return importlib.util.find_spec("pydantic") is not None
    except ModuleNotFoundError:
        return False


def _assert_pdf_result(local, model: str, prior_uploads: int, prior_operations: int, *, timeout: float, streaming: bool) -> None:
    _assert(len(local.uploads) == prior_uploads + 2, "byte-backed PDFs were not uploaded exactly once each")
    operation_kinds = [operation[0] for operation in local.operations[prior_operations:]]
    _assert(operation_kinds == ["upload", "upload", "request"], "PDF uploads did not precede generation")
    uploads = local.uploads[prior_uploads:prior_uploads + 2]
    _assert(all(item[0].endswith("/v1/files") for item in uploads), "native Files endpoint mismatch")
    expected_fields = [(('expires_after', '86400'),)] * 2
    _assert([item[1]["fields"] for item in uploads] == expected_fields, "native PDF expiry field changed")
    _assert(all(item[1]["timeout"] == timeout for item in uploads), "native PDF upload timeout was not preserved")
    _assert([item[1]["files"][0].content for item in uploads] == [b"first-pdf", b"second-pdf"], "PDF bytes changed order")
    if all("body" in item[1] for item in uploads):
        for item in uploads:
            body = item[1]["body"]
            _assert(body.index('name="expires_after"') < body.index('filename="document.pdf"'), "multipart expiry field followed file content")
    request_url, request_payload, request_stream = local.requests[-1]
    _assert(request_url == "https://api.x.ai/v1/responses", "PDF generation endpoint mismatch")
    _assert(request_payload["model"] == model and request_stream is streaming, "PDF generation mode/model mismatch")
    parts = request_payload["input"][0]["content"]
    _assert(parts[1].get("file_url") == "https://example.invalid/public.pdf", "public PDF URL order changed")
    expected_ids = [f"file-{prior_uploads + 1}", f"file-{prior_uploads + 2}"]
    _assert([part.get("file_id") for part in parts[2:]] == expected_ids, "uploaded PDF IDs were not bound to their ordered input slots")
    _assert(not any("_xai_" in key for key in request_payload), "private request data reached transport")


def _run_behavior(mode: str) -> dict[str, Any]:
    from llm_api_adapter.adapters.base_adapter import LLMAdapterBase
    from llm_api_adapter.adapters.openai_compatible.adapter import OpenAICompatibleAdapter
    from llm_api_adapter.llms.httpx_transport import HttpxSyncTransport
    from llm_api_adapter.llms.openai_compatible.async_client import OpenAICompatibleAsyncClient
    from llm_api_adapter.llms.requests_transport import RequestsSyncTransport
    from llm_api_adapter.llms.openai_compatible.sync_client import OpenAICompatibleSyncClient
    from llm_api_adapter.models.messages.chat_message import UserMessage
    from llm_api_adapter.models.messages.file_parts import DocumentPart
    from llm_api_adapter.organization_registry import ORGANIZATION_PLUGIN_ENTRY_POINT_GROUP
    from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter
    from llm_api_adapter_xai.adapter import XAIAdapter
    from llm_api_adapter_xai.clients.async_client import XAIResponsesAsyncClient
    from llm_api_adapter_xai.clients.sync_client import XAIResponsesSyncClient

    _assert(XAIAdapter.__bases__ == (OpenAICompatibleAdapter,), "xAI adapter is not a direct compatible adapter")
    _assert(XAIResponsesSyncClient.__bases__ == (OpenAICompatibleSyncClient,), "sync client direct base mismatch")
    _assert(XAIResponsesAsyncClient.__bases__ == (OpenAICompatibleAsyncClient,), "async client direct base mismatch")
    _assert(LLMAdapterBase in XAIAdapter.__mro__, "LLMAdapterBase is absent from xAI adapter MRO")
    from llm_api_adapter_xai.registry import MODEL_METADATA

    catalogue = MODEL_METADATA.organization_data
    _assert(tuple(catalogue["models"]) == MODELS, "installed model catalogue differs from frozen profile order")
    canonical_catalogue = json.dumps(catalogue, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    catalogue_digest = hashlib.sha256(canonical_catalogue).hexdigest()
    _assert(catalogue_digest == FROZEN_CATALOGUE_CANONICAL_SHA256, "installed model catalogue differs from frozen canonical digest")

    local = _LocalTransport()
    restore_http_mocks = _install_local_http_mocks(local, mode)
    ep_group = ORGANIZATION_PLUGIN_ENTRY_POINT_GROUP
    entry_points = metadata.entry_points()
    xai_eps = list(entry_points.select(group=ep_group, name="xai"))
    _assert(len(xai_eps) == 1, f"expected one installed xAI entry point, found {len(xai_eps)}")
    _assert(xai_eps[0].dist.metadata["Name"].lower() == XAI_DIST, "xAI entry point is not owned by the installed xAI distribution")
    plugin = xai_eps[0].load()
    _assert(plugin is importlib.import_module("llm_api_adapter_xai.plugin").PLUGIN, "entry point did not load installed plugin")

    discovered = []
    route_failures: list[str] = []
    observed = {"adapter": 0, "sync_request": 0, "sync_stream": 0}
    original_chat = OpenAICompatibleAdapter.chat
    original_stream = OpenAICompatibleAdapter.stream_chat
    original_send = OpenAICompatibleSyncClient._send_request
    original_stream_request = OpenAICompatibleSyncClient._stream_request

    def reached_chat(self, *args, **kwargs):
        observed["adapter"] += 1
        return original_chat(self, *args, **kwargs)

    def reached_stream(self, *args, **kwargs):
        observed["adapter"] += 1
        return original_stream(self, *args, **kwargs)

    def reached_send(self, *args, **kwargs):
        observed["sync_request"] += 1
        return original_send(self, *args, **kwargs)

    def reached_stream_request(self, *args, **kwargs):
        observed["sync_stream"] += 1
        return original_stream_request(self, *args, **kwargs)

    OpenAICompatibleAdapter.chat = reached_chat
    OpenAICompatibleAdapter.stream_chat = reached_stream
    OpenAICompatibleSyncClient._send_request = reached_send
    OpenAICompatibleSyncClient._stream_request = reached_stream_request

    try:
        for model in MODELS:
            for transport in (("requests",) if mode == "base" else ("requests", "httpx")):
                facade_kwargs = {"organization": "xai", "api_key": "local-only", "model": model}
                if transport == "httpx":
                    facade_kwargs["transport"] = "httpx"
                facade = UniversalLLMAPIAdapter(**facade_kwargs)
                discovered.append((model, type(facade.adapter).__name__))
                _assert(isinstance(facade.adapter, XAIAdapter), f"plugin discovery selected wrong adapter for {model}")
                expected_transport = HttpxSyncTransport if transport == "httpx" else RequestsSyncTransport
                _assert(isinstance(facade.adapter._client._sync_transport, expected_transport), f"Core selected the wrong {transport} sync transport for {model}")
                _assert(facade.adapter._async_client._sync_transport is None, "async initialization created a sync transport")
                schema = {
                    "type": "object",
                    "properties": {"answer": {"type": "string"}},
                    "required": ["answer"],
                    "additionalProperties": False,
                }
                adapter_calls = observed["adapter"]
                request_calls = observed["sync_request"]
                result = facade.chat([UserMessage("local prompt")], json_schema=schema, reasoning_level="low", timeout_s=3.5)
                expected = '{"answer":"ok"}'
                _assert(result.content == expected, f"chat content mismatch for {model}/{transport}")
                _assert(result.parsed_json == {"answer": "ok"}, f"parsed JSON mismatch for {model}/{transport}")
                _assert(result.usage is not None and result.usage.input_tokens == 7 and result.usage.cached_tokens == 2, "native usage normalization mismatch")
                _assert(result.cost_total == 0.25 and result.cost_input is None and result.cost_output is None and result.currency == "USD", "reported tick total did not remain authoritative")
                chat_payload = local.requests[-1][1]
                _assert(local.requests[-1][0] == "https://api.x.ai/v1/responses", "native Responses endpoint mismatch")
                _assert(local.requests[-1][2] is False and chat_payload["model"] == model, "chat request route/model mismatch")
                _assert("stream_options" not in chat_payload, "chat unexpectedly included streaming options")
                _assert(observed["adapter"] == adapter_calls + 1 and observed["sync_request"] == request_calls + 1, f"inherited chat engines were not reached for {model}/{transport}")
                _assert(chat_payload.get("text", {}).get("format", {}).get("schema") == schema, "JSON Schema was not sent on the native Responses path")
                _assert(chat_payload.get("reasoning", {}).get("effort") == "low", "reasoning effort was not sent")
                before = len(local.requests)
                adapter_calls = observed["adapter"]
                stream_calls = observed["sync_stream"]
                reasoning_seen = []
                completed = []
                streamed = "".join(facade.stream_chat(
                    [UserMessage("local prompt")], reasoning_level="low",
                    capture_reasoning=True, on_reasoning=reasoning_seen.append,
                    on_done=completed.append, timeout_s=2.75,
                ))
                _assert(streamed == f"mocked stream {model}", f"SSE content mismatch for {model}/{transport}")
                _assert([event.text for event in reasoning_seen] == ["local reasoning"], "reasoning observation was not surfaced")
                _assert(len(completed) == 1 and completed[0].cost_total == 0.25, "stream completion usage/cost mismatch")
                _assert(len(local.requests) == before + 1 and local.requests[-1][2], "stream did not reach mocked SSE transport")
                _assert(local.requests[-1][1].get("stream") is True, "native stream flag was not sent")
                _assert(observed["adapter"] == adapter_calls + 1 and observed["sync_stream"] == stream_calls + 1, f"inherited stream engines were not reached for {model}/{transport}")
                stream_payload = local.requests[-1][1]
                _assert(stream_payload.get("stream_options") == {"include_usage": True}, "native stream usage option was lost")

                adapter = facade.adapter
                mixed = [UserMessage("first", files=[
                    DocumentPart(url="https://example.invalid/public.pdf"),
                    DocumentPart(data=b"first-pdf", media_type="application/pdf"),
                    DocumentPart(data=b"second-pdf", media_type="application/pdf"),
                ])]
                prior_uploads = len(local.uploads)
                prior_operations = len(local.operations)
                try:
                    pdf_result = adapter.chat(mixed, timeout_s=4.25)
                except TypeError as error:
                    if transport != "httpx" or "sequence item 0" not in str(error):
                        raise
                    route_failures.append(f"{model}/httpx sync PDF chat: {type(error).__name__}: {error}")
                else:
                    _assert(pdf_result.content == f"mocked chat {model}", f"mixed-PDF chat failed for {model}/{transport}")
                    _assert_pdf_result(local, model, prior_uploads, prior_operations, timeout=4.25, streaming=False)

                prior_uploads = len(local.uploads)
                prior_operations = len(local.operations)
                pdf_stream = adapter.stream_chat(mixed, timeout_s=4.25)
                _assert(len(local.uploads) == prior_uploads, "byte PDF streamed before first source consumption")
                try:
                    pdf_chunks = list(pdf_stream)
                except TypeError as error:
                    if transport != "httpx" or "sequence item 0" not in str(error):
                        raise
                    route_failures.append(f"{model}/httpx sync PDF stream: {type(error).__name__}: {error}")
                else:
                    _assert("".join(pdf_chunks) == f"mocked stream {model}", f"PDF stream result mismatch for {model}/{transport}")
                    _assert_pdf_result(local, model, prior_uploads, prior_operations, timeout=4.25, streaming=True)

                with __import__("warnings").catch_warnings(record=True) as warnings_seen:
                    __import__("warnings").simplefilter("always")
                    fallback = adapter.chat([UserMessage("reasoning fallback")], reasoning_level="none")
                _assert(fallback.content == f"mocked chat {model}", "reasoning fallback call failed")
                _assert(any("reasoning" in str(w.message).lower() for w in warnings_seen), "reasoning minimum fallback warning missing")
        if mode == "extras":
            _run_async_matrix(local, observed)
    finally:
        OpenAICompatibleAdapter.chat = original_chat
        OpenAICompatibleAdapter.stream_chat = original_stream
        OpenAICompatibleSyncClient._send_request = original_send
        OpenAICompatibleSyncClient._stream_request = original_stream_request
        for restore in reversed(restore_http_mocks):
            restore()

    if mode == "base":
        _verify_missing_httpx_boundary()

    _assert(observed["adapter"] >= len(MODELS) * 2, "inherited sync adapter methods were not reached")
    _assert(observed["sync_request"] >= len(MODELS), "inherited sync JSON dispatch was not reached")
    _assert(observed["sync_stream"] >= len(MODELS), "inherited sync SSE dispatch was not reached")
    if mode == "base":
        _assert(not any(name == "httpx" or name.startswith("httpx.") for name in sys.modules), "base mode imported HTTPX")
        _assert(not any(name == "pydantic" or name.startswith("pydantic.") for name in sys.modules), "base mode imported Pydantic")
    return {"models": list(MODELS), "discovered": discovered, "reached": observed,
            "requests_mocked": len(local.requests), "uploads_mocked": len(local.uploads),
            "catalogue_canonical_sha256": catalogue_digest,
            "pydantic_available": _pydantic_available(),
            "route_failures": route_failures}


def _run_async_matrix(local, observed: dict[str, int]) -> None:
    from llm_api_adapter.adapters.openai_compatible.adapter import OpenAICompatibleAdapter
    from llm_api_adapter.llms.openai_compatible.async_client import OpenAICompatibleAsyncClient
    from llm_api_adapter.models.messages.chat_message import UserMessage
    from llm_api_adapter.models.messages.file_parts import DocumentPart
    from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter

    original_send = OpenAICompatibleAsyncClient._send_request
    original_stream = OpenAICompatibleAsyncClient._stream_request
    original_achat = OpenAICompatibleAdapter.achat
    original_astream = OpenAICompatibleAdapter.astream_chat

    async def reached_achat(self, *args, **kwargs):
        observed["async_adapter_chat"] = observed.get("async_adapter_chat", 0) + 1
        return await original_achat(self, *args, **kwargs)

    def reached_astream(self, *args, **kwargs):
        observed["async_adapter_stream"] = observed.get("async_adapter_stream", 0) + 1
        return original_astream(self, *args, **kwargs)

    async def reached_send(self, *args, **kwargs):
        observed["async_dispatch"] = observed.get("async_dispatch", 0) + 1
        return await original_send(self, *args, **kwargs)

    def reached_stream(self, *args, **kwargs):
        observed["async_stream_dispatch"] = observed.get("async_stream_dispatch", 0) + 1
        return original_stream(self, *args, **kwargs)

    OpenAICompatibleAsyncClient._send_request = reached_send
    OpenAICompatibleAsyncClient._stream_request = reached_stream
    OpenAICompatibleAdapter.achat = reached_achat
    OpenAICompatibleAdapter.astream_chat = reached_astream
    try:
        for model in MODELS:
            facade = UniversalLLMAPIAdapter(organization="xai", api_key="local-only", model=model)
            adapter = facade.adapter
            _assert(adapter._async_client._sync_transport is None, "async client constructed a synchronous transport")
            schema = {
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
                "additionalProperties": False,
            }
            mixed = [UserMessage("async first", files=[
                DocumentPart(url="https://example.invalid/public.pdf"),
                DocumentPart(data=b"first-pdf", media_type="application/pdf"),
                DocumentPart(data=b"second-pdf", media_type="application/pdf"),
            ])]
            prior_uploads = len(local.uploads)
            prior_operations = len(local.operations)
            async def check_chat_and_stream():
                response = await facade.achat(mixed, json_schema=schema, reasoning_level="low", timeout_s=4.25)
                _assert(response.content == '{"answer":"ok"}', f"async chat mismatch for {model}")
                _assert(response.parsed_json == {"answer": "ok"}, f"async parsed JSON mismatch for {model}")
                _assert(response.usage is not None and response.usage.input_tokens == 7 and response.usage.cached_tokens == 2, "async usage normalization mismatch")
                _assert(response.cost_total == 0.25 and response.cost_input is None and response.cost_output is None, "async exact USD cost mismatch")
                _assert(observed.get("async_adapter_chat", 0) == adapter_chat_calls + 1, f"compatible async adapter chat was not reached for {model}")
                _assert_pdf_result(local, model, prior_uploads, prior_operations, timeout=4.25, streaming=False)
                request_payload = local.requests[-1][1]
                _assert(request_payload.get("text", {}).get("format", {}).get("schema") == schema, "async JSON Schema was not sent")
                _assert(request_payload.get("reasoning", {}).get("effort") == "low", "async reasoning effort was not sent")
                reasoning_seen = []
                completed = []
                async def on_reasoning(event):
                    reasoning_seen.append(event)
                async def on_done(response):
                    completed.append(response)
                stream_dispatch_calls = observed.get("async_stream_dispatch", 0)
                adapter_stream_calls = observed.get("async_adapter_stream", 0)
                chunks = []
                async for part in facade.astream_chat(
                    [UserMessage("async local prompt")], reasoning_level="low",
                    capture_reasoning=True, on_reasoning=on_reasoning, on_done=on_done,
                ):
                    chunks.append(part)
                _assert("".join(chunks) == f"mocked stream {model}", f"async SSE mismatch for {model}")
                _assert(observed.get("async_adapter_stream", 0) == adapter_stream_calls + 1, f"compatible async adapter stream entry was not reached for {model}")
                _assert([event.text for event in reasoning_seen] == ["local reasoning"], "async reasoning observation missing")
                _assert(len(completed) == 1 and completed[0].cost_total == 0.25, "async SSE final cost mismatch")
                _assert(observed.get("async_stream_dispatch", 0) == stream_dispatch_calls + 1, f"inherited async stream dispatch not reached for {model}")
                _assert(local.requests[-1][2] and local.requests[-1][1].get("stream_options") == {"include_usage": True}, "async native SSE payload mismatch")
                stream_uploads = len(local.uploads)
                stream_operations = len(local.operations)
                pdf_stream_dispatches = observed.get("async_stream_dispatch", 0)
                pdf_adapter_stream_calls = observed.get("async_adapter_stream", 0)
                pending_pdf_stream = facade.astream_chat(mixed, timeout_s=4.25)
                _assert(len(local.uploads) == stream_uploads, "async byte PDF streamed before first consumption")
                pdf_chunks = []
                async for part in pending_pdf_stream:
                    pdf_chunks.append(part)
                _assert("".join(pdf_chunks) == f"mocked stream {model}", f"async PDF SSE mismatch for {model}")
                _assert(observed.get("async_adapter_stream", 0) == pdf_adapter_stream_calls + 1, f"compatible async PDF stream entry was not reached for {model}")
                _assert_pdf_result(local, model, stream_uploads, stream_operations, timeout=4.25, streaming=True)
                _assert(observed.get("async_stream_dispatch", 0) == pdf_stream_dispatches + 1, f"inherited async PDF stream dispatch not reached for {model}")
            before_async_dispatch = observed.get("async_dispatch", 0)
            adapter_chat_calls = observed.get("async_adapter_chat", 0)
            asyncio.run(check_chat_and_stream())
            _assert(observed.get("async_dispatch", 0) == before_async_dispatch + 1, f"inherited async chat dispatch not reached for {model}")
    finally:
        OpenAICompatibleAsyncClient._send_request = original_send
        OpenAICompatibleAsyncClient._stream_request = original_stream
        OpenAICompatibleAdapter.achat = original_achat
        OpenAICompatibleAdapter.astream_chat = original_astream
    _assert(observed.get("async_dispatch", 0) == len(MODELS), "inherited async JSON dispatch was not reached")
    _assert(observed.get("async_stream_dispatch", 0) == len(MODELS) * 2, "inherited async SSE/PDF stream dispatch was not reached for all profiles")
    _assert(observed.get("async_adapter_chat", 0) == len(MODELS), "compatible async adapter chat entry was not reached for all profiles")
    _assert(observed.get("async_adapter_stream", 0) == len(MODELS) * 2, "compatible async adapter stream entry was not reached for all profiles")


def _verify_missing_httpx_boundary() -> None:
    from llm_api_adapter.models.messages.chat_message import UserMessage
    from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter

    expected_async = (
        "Async HTTP transport requires the optional 'httpx' dependency. "
        "Install it with: pip install 'llm-api-adapter[async]'."
    )
    expected_sync = (
        "Synchronous HTTPX transport requires the optional 'httpx' dependency. "
        "Install it with: pip install 'llm-api-adapter[httpx]'."
    )
    try:
        UniversalLLMAPIAdapter(organization="xai", api_key="local-only", model=MODELS[0], transport="httpx")
    except ImportError as error:
        _assert(str(error) == expected_sync, "explicit HTTPX selection failed with the wrong message")
    else:
        raise AssertionError("explicit HTTPX selection succeeded without HTTPX")

    facade = UniversalLLMAPIAdapter(organization="xai", api_key="local-only", model=MODELS[0])
    pending_chat = facade.achat([UserMessage("offline")])
    try:
        asyncio.run(pending_chat)
    except ImportError as error:
        _assert(str(error) == expected_async, "async chat failed with the wrong message")
    else:
        raise AssertionError("async chat succeeded without HTTPX")

    pending_stream = facade.astream_chat([UserMessage("offline")])
    async def consume_first():
        return await anext(pending_stream)
    try:
        asyncio.run(consume_first())
    except ImportError as error:
        _assert(str(error) == expected_async, "async streaming failed with the wrong message")
    else:
        raise AssertionError("async streaming succeeded without HTTPX")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    report: dict[str, Any] = {"mode": args.mode}
    try:
        core = _distribution(CORE_DIST, args.expected_core)
        xai = _distribution(XAI_DIST, args.expected_xai)
        report["versions"] = {CORE_DIST: core.version, XAI_DIST: xai.version}
        _clean_environment(args.mode)
        checkout_root = Path(__file__).resolve().parents[5]
        if Path.cwd().resolve() == checkout_root or checkout_root in Path.cwd().resolve().parents:
            _fail(f"run outside the source checkout (detected cwd {Path.cwd().resolve()})")
        origins, artifacts = _verify_provenance(core, xai)
        report["module_origins"] = origins
        report["artifact_provenance"] = artifacts
        blocked = _block_external_network()
        results = _run_behavior(args.mode)
        results["loaded_runtime_modules"] = _verify_loaded_runtime_modules(core, xai)
        report["results"] = results
        report["entry_point"] = f"{ENTRY_POINT_GROUP}:xai"
        _assert(not results.get("route_failures"), f"one or more sync HTTPX PDF routes failed: {results['route_failures']}")
        _assert(not blocked, f"external network attempts were blocked: {blocked}")
        report["external_network"] = "blocked; no attempts"
        report["status"] = "passed"
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    except Exception as error:
        report["status"] = "failed"
        report["error"] = str(error)
        print(json.dumps(report, indent=2, sort_keys=True), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
