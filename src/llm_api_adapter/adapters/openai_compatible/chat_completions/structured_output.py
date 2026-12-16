"""Chat Completions structured-output wire fields."""


def build_structured_output_fields(schema: dict) -> dict:
    """Build ``response_format`` from an already converted schema."""
    return {
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "response",
                "strict": True,
                "schema": schema,
            },
        }
    }
