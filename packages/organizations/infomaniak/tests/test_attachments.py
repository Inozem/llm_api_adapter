from __future__ import annotations

from unittest.mock import Mock
from typing import NamedTuple

import pytest
import requests
import requests_mock
import base64

from llm_api_adapter.errors import LLMConfigError
from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.models.messages.file_parts import DocumentPart, ImagePart
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter


class Profile(NamedTuple):
    organization: str
    public_model: str
    hosted_model: str
    fixture: str | None


PROFILES = {
    "glm": Profile("zai", "glm-5.3-flash", "zai-org/GLM-5.3-Flash", None),
    "mistral": Profile("mistral", "mistral-small-2603", "mistralai/Mistral-Small-4-119B-2603", None),
    "kimi": Profile("kimi", "kimi-k2.6", "moonshotai/Kimi-K2.6", "infomaniak_kimi_profile"),
    "apertus": Profile("swiss-ai", "apertus-v1.5-70b", "swiss-ai/Apertus-v1.5-70B", "infomaniak_apertus_profile"),
}


def _activate_profile(request, profile):
    fixture = PROFILES[profile].fixture
    if fixture is not None:
        request.getfixturevalue(fixture)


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
    for profile_name in ("glm", "mistral", "kimi", "apertus"):
        selected_profile = PROFILES[profile_name]
        selected = _facade(
            selected_profile.organization, selected_profile.public_model
        )
        assert selected.adapter.model_spec.provider_model == selected_profile.hosted_model
        with pytest.raises(LLMConfigError):
            selected.chat(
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
@pytest.mark.parametrize("profile", list(PROFILES), ids=list(PROFILES))
def test_inline_image_forms_are_serialized_and_return_provider_reply(
    request, profile, as_data_url
):
    _activate_profile(request, profile)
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
        selected = PROFILES[profile]
        response = _facade(selected.organization, selected.public_model).chat(
            [UserMessage("describe", files=[part])], product_id=42
        )
        body = mocker.last_request.json()
    assert response.content == "received"
    assert body["model"] == selected.hosted_model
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
@pytest.mark.parametrize("profile", ["glm", "kimi", "apertus"], ids=["glm", "kimi", "apertus"])
def test_unsupported_attachments_rejected_before_transport(
    request, monkeypatch, messages, error_match, profile
):
    _activate_profile(request, profile)
    post = Mock()
    monkeypatch.setattr(requests, "post", post)
    with pytest.raises(LLMConfigError, match=error_match):
        selected = PROFILES[profile]
        _facade(selected.organization, selected.public_model).chat(messages, product_id=42)
    post.assert_not_called()
