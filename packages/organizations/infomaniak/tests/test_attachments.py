from __future__ import annotations

from unittest.mock import Mock

import pytest
import requests

from llm_api_adapter.errors import LLMConfigError
from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.models.messages.file_parts import DocumentPart, ImagePart
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter


def _facade():
    return UniversalLLMAPIAdapter(
        organization="mistral",
        service_provider="infomaniak",
        model="mistral-small-2603",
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
