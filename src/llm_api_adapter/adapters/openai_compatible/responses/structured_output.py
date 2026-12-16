"""Responses structured-output wire fields."""


def build_structured_output_fields(schema: dict) -> dict:
    """Build ``text.format`` from an already converted schema."""
    return {
        "text": {
            "format": {
                "type": "json_schema",
                "name": "response",
                "strict": True,
                "schema": schema,
            }
        }
    }
