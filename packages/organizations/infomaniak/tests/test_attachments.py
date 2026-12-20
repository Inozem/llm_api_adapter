from __future__ import annotations

from unittest.mock import Mock

import pytest
import requests
import requests_mock
import base64

from llm_api_adapter.errors import LLMConfigError
from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.models.messages.file_parts import DocumentPart, ImagePart
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter


def _facade(organization="mistral", model="mistral-small-2603"):
    return UniversalLLMAPIAdapter(
        organization=organization,
        service_provider="infomaniak",
        model=model,
        api_key="test-key",
    )


@pytest.mark.unit
def test_image_url_rejected_before_transport(monkeypatch):
    post = Mock()
    monkeypatch.setattr(requests, "post", post)
    with pytest.raises(LLMConfigError):
        _facade().chat(
            [UserMessage("image", files=[ImagePart(url="https://example.test/a.png")])],
            product_id=42,
        )
    post.assert_not_called()


@pytest.mark.unit
def test_pdf_url_rejected_before_transport(monkeypatch):
    post = Mock()
    monkeypatch.setattr(requests, "post", post)
    with pytest.raises(LLMConfigError):
        _facade().chat(
            [UserMessage("pdf", files=[DocumentPart(url="https://example.test/a.pdf")])],
            product_id=42,
        )
    post.assert_not_called()


@pytest.mark.unit
@pytest.mark.parametrize("part", [
    {"type": "input_file", "file_url": "https://example.test/a.pdf"},
    {"type": "input_file", "file_data": "data:application/pdf;base64,JVBERg=="},
])
def test_dictionary_pdf_forms_rejected_before_transport(monkeypatch, part):
    post = Mock()
    monkeypatch.setattr(requests, "post", post)
    with pytest.raises(LLMConfigError):
        _facade().chat([{"role": "user", "content": "pdf", "files": [part]}], product_id=42)
    post.assert_not_called()


@pytest.mark.unit
def test_dictionary_external_image_url_is_rejected_before_transport(monkeypatch):
    post = Mock()
    monkeypatch.setattr(requests, "post", post)
    message = {"role": "user", "content": "image", "files": [
        {"type": "image_url", "image_url": {"url": "https://example.test/a.png"}}
    ]}
    with pytest.raises(LLMConfigError, match="inline image"):
        _facade().chat([message], product_id=42)
    post.assert_not_called()


@pytest.mark.unit
def test_dictionary_inline_data_url_is_serialized_exactly():
    encoded = "aGVsbG8="
    message = {"role": "user", "content": "image", "files": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}}
    ]}
    with requests_mock.Mocker() as mocker:
        mocker.post(
            "https://api.infomaniak.com/2/ai/42/openai/v1/chat/completions",
            json={"choices": [{"message": {"role": "assistant", "content": "received"}, "finish_reason": "stop"}]},
        )
        response = _facade().chat([message], product_id=42)
    assert response.content == "received"
    assert mocker.last_request.json()["messages"][0]["content"][1]["image_url"]["url"] == f"data:image/png;base64,{encoded}"


@pytest.mark.unit
@pytest.mark.e2e
@pytest.mark.e2e_infomaniak
def test_infomaniak_pdf_bytes_rejected_before_transport(monkeypatch):
    post = Mock()
    monkeypatch.setattr(requests, "post", post)
    with pytest.raises(LLMConfigError):
        _facade().chat(
            [
                UserMessage(
                    "pdf",
                    files=[DocumentPart(data=b"%PDF", media_type="application/pdf")],
                )
            ],
            product_id=42,
        )
    post.assert_not_called()


@pytest.mark.unit
@pytest.mark.parametrize("as_data_url", [False, True], ids=["bytes", "data-url"])
@pytest.mark.parametrize("organization, model", [
    ("mistral", "mistral-small-2603"),
    ("kimi", "kimi-k2.6"),
], ids=["mistral", "kimi"])
def test_inline_image_forms_are_serialized_and_return_provider_reply(
    request, organization, model, as_data_url
):
    if organization == "kimi":
        request.getfixturevalue("infomaniak_kimi_profile")
    image = b"\x89PNG\r\nsynthetic-image"
    encoded = base64.b64encode(image).decode("ascii")
    data_url = f"data:image/png;base64,{encoded}"
    part = (
        ImagePart(url=data_url)
        if as_data_url
        else ImagePart(data=image, media_type="image/png")
    )
    with requests_mock.Mocker() as mocker:
        mocker.post(
            "https://api.infomaniak.com/2/ai/42/openai/v1/chat/completions",
            json={
                "id": "reply-1",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "received"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )
        response = _facade(organization, model).chat(
            [UserMessage("describe", files=[part])], product_id=42
        )
        body = mocker.last_request.json()
    assert response.content == "received"
    assert body["model"] == (
        "moonshotai/Kimi-K2.6" if organization == "kimi" else "mistralai/Mistral-Small-4-119B-2603"
    )
    assert body["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        }
    ]


@pytest.mark.unit
@pytest.mark.parametrize(
    "messages, error_match",
    [
        pytest.param(
            [UserMessage("attachment", files=[ImagePart(url="https://example.test/a.png")])],
            "Infomaniak does not support external image URLs",
            id="external-image-url",
        ),
        pytest.param(
            [
                UserMessage(
                    "attachment",
                    files=[DocumentPart(data=b"%PDF", media_type="application/pdf")],
                )
            ],
            "Infomaniak does not support PDF attachments",
            id="pdf-bytes",
        ),
        pytest.param(
            [
                {
                    "role": "user",
                    "content": "attachment",
                    "files": [
                        {
                            "type": "input_file",
                            "file_data": "data:application/pdf;base64,JVBERg==",
                        }
                    ],
                }
            ],
            "Infomaniak does not support PDF attachments",
            id="pdf-data-url",
        ),
        pytest.param(
            [
                {
                    "role": "user",
                    "content": "attachment",
                    "files": [
                        {
                            "type": "input_file",
                            "file_url": "https://example.test/a.pdf",
                        }
                    ],
                }
            ],
            "Infomaniak does not support PDF attachments",
            id="pdf-remote-url",
        ),
    ],
)
def test_kimi_unsupported_attachments_rejected_before_transport(
    infomaniak_kimi_profile, monkeypatch, messages, error_match
):
    post = Mock()
    monkeypatch.setattr(requests, "post", post)
    with pytest.raises(LLMConfigError, match=error_match):
        _facade("kimi", "kimi-k2.6").chat(messages, product_id=42)
    post.assert_not_called()
