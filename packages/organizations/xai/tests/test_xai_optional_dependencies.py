"""Isolated optional-HTTPX and plugin-discovery checks for xAI."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys

import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[4]

_CHILD_GUARDS = r'''
import importlib.abc
import ipaddress
from pathlib import Path
import sys

repository_root = Path(sys.argv[1])
sys.path.insert(0, str(repository_root / "packages/organizations/xai/src"))
sys.path.insert(0, str(repository_root / "src"))

httpx_attempts = []
blocked_external_io = []
class BlockHTTPX(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "httpx" or fullname.startswith("httpx."):
            httpx_attempts.append(fullname)
            raise ModuleNotFoundError("blocked optional HTTPX", name=fullname)
        return None
sys.meta_path.insert(0, BlockHTTPX())

def is_local(address):
    if isinstance(address, (tuple, list)):
        address = address[0] if address else None
    if isinstance(address, bytes):
        address = address.decode("ascii", errors="replace")
    if address in {None, "", "localhost"}:
        return True
    try:
        return ipaddress.ip_address(str(address).split("%", 1)[0]).is_loopback
    except ValueError:
        return False

def block_external_network(event, args):
    if event not in {"socket.connect", "socket.connect_ex", "socket.getaddrinfo", "socket.sendto"}:
        return
    address = args[0] if event == "socket.getaddrinfo" else args[1]
    if not is_local(address):
        blocked_external_io.append((event, repr(address)))
        raise AssertionError(f"external network access attempted: {address!r}")
sys.addaudithook(block_external_network)

def assert_httpx_absent():
    loaded = [name for name in sys.modules if name == "httpx" or name.startswith("httpx.")]
    assert not loaded, f"HTTPX modules were preloaded or imported: {loaded}"
assert_httpx_absent()
'''


def _run_isolated(source: str) -> None:
    environment = {
        key: value
        for key, value in os.environ.items()
        if not re.search(r"(KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL|WORKSPACE)", key, re.I)
    }
    environment.update(
        PYTHONNOUSERSITE="1",
        PYTHON_DOTENV_DISABLED="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-B", "-c", _CHILD_GUARDS + source, str(REPOSITORY_ROOT)],
        cwd=REPOSITORY_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, (
        f"isolated process failed ({completed.returncode})\n"
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )


@pytest.mark.unit
def test_requests_discovery_and_native_async_setup_do_not_import_httpx():
    _run_isolated(
        r'''
import json
from importlib.metadata import EntryPoint

from llm_api_adapter.llms.openai_compatible.sync_client import OpenAICompatibleSyncClient
from llm_api_adapter.llms.requests_transport import RequestsSyncTransport
from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.organization_registry import ORGANIZATION_PLUGIN_ENTRY_POINT_GROUP
import llm_api_adapter.organization_registry as organization_registry
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter
from llm_api_adapter_xai.adapter import XAIAdapter
from llm_api_adapter_xai.clients.async_client import XAIResponsesAsyncClient
from llm_api_adapter_xai.clients.sync_client import XAIResponsesSyncClient

entry_point = EntryPoint(
    name="xai",
    value="llm_api_adapter_xai.plugin:PLUGIN",
    group=ORGANIZATION_PLUGIN_ENTRY_POINT_GROUP,
)
enumerations = []
def enumerate_plugins(*, group):
    enumerations.append(group)
    return [entry_point]
organization_registry.entry_points = enumerate_plugins

sync_factory_calls = []
native_factory_calls = []
inherited_factory = OpenAICompatibleSyncClient._create_sync_transport
native_factory = XAIResponsesSyncClient._create_sync_transport
def record_inherited_factory(self, transport):
    sync_factory_calls.append(("inherited", transport))
    return inherited_factory(self, transport)
def record_native_factory(self, transport):
    native_factory_calls.append(("native", transport))
    return native_factory(self, transport)
OpenAICompatibleSyncClient._create_sync_transport = record_inherited_factory
XAIResponsesSyncClient._create_sync_transport = record_native_factory
raw_async = XAIResponsesAsyncClient("offline-key")
assert raw_async._sync_transport is None
assert sync_factory_calls == []
assert native_factory_calls == []
assert_httpx_absent()

import requests

class FakeResponse:
    def __init__(self, body, *, stream=False):
        self.body = body
        self.stream = stream
    def raise_for_status(self):
        return None
    def json(self):
        return self.body
    def iter_lines(self, decode_unicode=False):
        assert self.stream
        response = self.body
        frames = [
            "event: response.output_text.delta",
            "data: " + json.dumps({
                "type": "response.output_text.delta",
                "delta": response["output"][0]["content"][0]["text"],
            }),
            "",
            "event: response.completed",
            "data: " + json.dumps({
                "type": "response.completed", "response": response,
            }),
            "",
            "data: [DONE]",
            "",
        ]
        for line in frames:
            yield line
    def close(self):
        pass

requests_seen = []
def mocked_post(url, **kwargs):
    requests_seen.append((url, kwargs))
    model = kwargs["json"]["model"]
    is_stream = kwargs.get("stream", False)
    body = {
        "object": "response", "id": "mock-response", "model": model,
        "status": "completed", "output": [{"type": "message", "role": "assistant",
            "content": [{"type": "output_text", "text": f"mocked {'stream' if is_stream else 'chat'} {model}"}]}],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }
    return FakeResponse(body, stream=is_stream)
requests.post = mocked_post

for model in ("grok-4.7", "grok-4.6", "grok-4.5"):
    facade = UniversalLLMAPIAdapter(organization="xai", api_key="offline-key", model=model)
    assert isinstance(facade.adapter, XAIAdapter)
    assert isinstance(facade.adapter._client._sync_transport, RequestsSyncTransport)
    assert facade.adapter._async_client._sync_transport is None
    assert facade.chat([UserMessage("hello")]).content == f"mocked chat {model}"
    assert "".join(facade.stream_chat([UserMessage("hello")])) == f"mocked stream {model}"

assert enumerations == [ORGANIZATION_PLUGIN_ENTRY_POINT_GROUP]
assert entry_point.load() is __import__("llm_api_adapter_xai.plugin", fromlist=["PLUGIN"]).PLUGIN
assert len(requests_seen) == 6
for model in ("grok-4.7", "grok-4.6", "grok-4.5"):
    matching = [(url, kwargs) for url, kwargs in requests_seen if kwargs["json"]["model"] == model]
    assert len(matching) == 2, (model, matching)
    json_calls = [(url, kwargs) for url, kwargs in matching if not kwargs.get("stream", False)]
    stream_calls = [(url, kwargs) for url, kwargs in matching if kwargs.get("stream", False)]
    assert len(json_calls) == len(stream_calls) == 1
    assert json_calls[0][0] == stream_calls[0][0] == "https://api.x.ai/v1/responses"
assert not httpx_attempts, f"HTTPX import was attempted during default Requests use: {httpx_attempts}"
assert_httpx_absent()
assert not blocked_external_io, blocked_external_io
'''
    )


@pytest.mark.unit
def test_httpx_missing_errors_are_deferred_until_async_use_and_sync_selection():
    _run_isolated(
        r'''
import asyncio
from importlib.metadata import EntryPoint

from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.organization_registry import ORGANIZATION_PLUGIN_ENTRY_POINT_GROUP
import llm_api_adapter.organization_registry as organization_registry
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter

entry_point = EntryPoint(
    name="xai",
    value="llm_api_adapter_xai.plugin:PLUGIN",
    group=ORGANIZATION_PLUGIN_ENTRY_POINT_GROUP,
)
organization_registry.entry_points = lambda *, group: [entry_point]
expected_async = (
    "Async HTTP transport requires the optional 'httpx' dependency. "
    "Install it with: pip install 'llm-api-adapter[async]'."
)
expected_sync = (
    "Synchronous HTTPX transport requires the optional 'httpx' dependency. "
    "Install it with: pip install 'llm-api-adapter[httpx]'."
)

try:
    UniversalLLMAPIAdapter(
        organization="xai", api_key="offline-key", model="grok-4.7", transport="httpx"
    )
except ImportError as error:
    assert str(error) == expected_sync
else:
    raise AssertionError("sync HTTPX selection succeeded without optional HTTPX")
assert len(httpx_attempts) == 1 and httpx_attempts[-1] == "httpx"
assert_httpx_absent()

facade = UniversalLLMAPIAdapter(organization="xai", api_key="offline-key", model="grok-4.7")
assert len(httpx_attempts) == 1
assert_httpx_absent()

pending_chat = facade.achat([UserMessage("hello")])
assert len(httpx_attempts) == 1
assert_httpx_absent()
try:
    asyncio.run(pending_chat)
except ImportError as error:
    assert str(error) == expected_async
else:
    raise AssertionError("achat succeeded without optional HTTPX")
assert len(httpx_attempts) == 2 and httpx_attempts[-1] == "httpx"
assert_httpx_absent()

before_stream = len(httpx_attempts)
async_stream = facade.astream_chat([UserMessage("hello")])
assert len(httpx_attempts) == before_stream
assert_httpx_absent()

try:
    async def first_item():
        return await anext(async_stream)
    asyncio.run(first_item())
except ImportError as error:
    assert str(error) == expected_async
else:
    raise AssertionError("astream_chat produced data without optional HTTPX")
assert len(httpx_attempts) == 3 and httpx_attempts[-1] == "httpx"
assert_httpx_absent()
assert not blocked_external_io, blocked_external_io
'''
    )
