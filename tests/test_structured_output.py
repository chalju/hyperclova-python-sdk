"""Tests for Structured Output feature (camelCase only)."""

import pytest
import json
from pydantic import ValidationError as PydanticValidationError
from hyperclovax import (
    Model, Message, Role,
    ResponseFormat, ThinkingEffort
)
from hyperclovax.exceptions import ValidationError as SDKValidationError


class TestStructuredOutput:
    """Minimal tests to verify camelCase enforcement and snake_case rejection."""

    def test_structured_output_camel_ok(self, client):
        """camelCase responseFormat with type='json' succeeds and returns JSON content."""
        schema = {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "number"}
            }
        }

        messages = [
            Message(role=Role.USER, content="Extract: John is 20.")
        ]

        resp = client.chat_completion(
            model=Model.HCX_007,
            messages=messages,
            response_format=ResponseFormat(type="json", schema=schema),
            thinking_effort=ThinkingEffort.NONE,
            max_completion_tokens=128,
            temperature=0.1
        )

        assert resp.message.content
        data = json.loads(resp.message.content)
        assert "name" in data and "age" in data

    def test_structured_output_reject_json_schema(self, client):
        """type='json_schema' must fail early (Pydantic or SDK ValidationError)."""
        schema = {
            "type": "object",
            "properties": {
                "name": {"type": "string"}
            }
        }

        # Construction should fail due to Literal['json']
        with pytest.raises((PydanticValidationError, SDKValidationError)):
            _ = ResponseFormat(type="json_schema", schema=schema)