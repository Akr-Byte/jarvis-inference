"""Conformance of the inference gateway to the canonical Core protocol v1."""

from __future__ import annotations

import pytest
from jarvis_core.protocol import (
    INFERENCE_PROTOCOL,
    INFERENCE_PROTOCOL_HEADER,
    INFERENCE_PROTOCOL_VERSION,
    REQUEST_ID_HEADER,
    TENANT_ID_HEADER,
    negotiate,
    parse_protocol_header,
)

from inference import api


def test_inference_protocol_constants_match_core():
    assert api.INFERENCE_PROTOCOL_HEADER == INFERENCE_PROTOCOL_HEADER
    assert api.INFERENCE_PROTOCOL_VERSION == INFERENCE_PROTOCOL_VERSION
    assert api.REQUEST_ID_HEADER == REQUEST_ID_HEADER
    assert api.TENANT_ID_HEADER == TENANT_ID_HEADER


def test_negotiation_accepts_current_and_rejects_future():
    assert negotiate(INFERENCE_PROTOCOL, INFERENCE_PROTOCOL_VERSION) == INFERENCE_PROTOCOL_VERSION
    with pytest.raises(ValueError):
        negotiate(INFERENCE_PROTOCOL, INFERENCE_PROTOCOL_VERSION + 1)


def test_header_parser_rejects_non_integer():
    assert (
        parse_protocol_header(str(INFERENCE_PROTOCOL_VERSION), header=INFERENCE_PROTOCOL_HEADER)
        == INFERENCE_PROTOCOL_VERSION
    )
    assert parse_protocol_header(None, header=INFERENCE_PROTOCOL_HEADER) is None
    with pytest.raises(ValueError):
        parse_protocol_header("v1", header=INFERENCE_PROTOCOL_HEADER)
