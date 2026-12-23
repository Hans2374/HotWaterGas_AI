"""Groq-compatible strict JSON Schema for the translation draft.

Groq's Strict Structured Outputs accept a narrower JSON Schema dialect than
Pydantic emits. The rules that matter here are:

* every object must set ``additionalProperties`` to ``false``;
* every property must be listed in ``required``;
* ``default`` and the string/number bound keywords are not supported;
* an optional value is expressed as a nullable type, not as an omitted
  property.

This module converts an application schema into that dialect. It is kept
apart from :mod:`app.schemas.description` on purpose: the Pydantic models
remain the authority on what a payload means, and nothing here changes
them. The conversion only shapes what the provider is asked to produce -
the result is still validated by ``DescriptionTranslationDraft``.

The conversion is deliberately structural rather than hard-coded to one
model, so a schema change does not silently bypass it. Constraints that
are dropped (lengths, bounds, defaults) are all still enforced by
Pydantic after parsing, so nothing is lost from the application's point of
view - only from the provider's.
"""

from __future__ import annotations

from typing import Any, Dict

#: Keywords strict mode does not accept. They are removed from the
#: provider-facing copy and stay enforced by Pydantic.
#:
#: ``default`` is included because a strict schema must not let the server
#: fill a value in: every property is required and the model must emit it.
_UNSUPPORTED_KEYWORDS = frozenset(
    {
        "default",
        "title",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "pattern",
        "format",
        "minItems",
        "maxItems",
        "uniqueItems",
        "minProperties",
        "maxProperties",
        "examples",
    }
)

#: Keys whose value maps a *name* to a subschema.
_SCHEMA_MAP_KEYS = frozenset(
    {"properties", "$defs", "definitions", "patternProperties", "dependentSchemas"}
)

#: Keys whose value is a list of subschemas.
_SCHEMA_LIST_KEYS = frozenset({"anyOf", "oneOf", "allOf", "prefixItems"})

#: Keys whose value is a single subschema.
_SCHEMA_KEY_KEYS = frozenset(
    {
        "items",
        "not",
        "contains",
        "propertyNames",
        "if",
        "then",
        "else",
        "additionalProperties",
        "unevaluatedProperties",
        "unevaluatedItems",
    }
)


def _is_object_schema(node: Dict[str, Any]) -> bool:
    """Whether a schema node describes an object.

    ``properties`` is checked as well as ``type``: a node that lists
    properties is an object even when the type is implied.
    """

    return node.get("type") == "object" or "properties" in node


def _convert_schema(schema: Any) -> Any:
    """Return the strict-mode form of one schema node."""

    if not isinstance(schema, dict):
        return schema

    # An optional value is ``anyOf: [<schema>, {"type": "null"}]``. Strict
    # mode wants one node with a nullable type instead, so the two are
    # folded together when the non-null branch is a simple typed schema.
    branches = schema.get("anyOf")
    if isinstance(branches, list) and len(branches) == 2:
        non_null = [
            branch
            for branch in branches
            if not (isinstance(branch, dict) and branch.get("type") == "null")
        ]
        if len(non_null) == 1 and isinstance(non_null[0], dict):
            inner = _convert_schema(non_null[0])
            inner_type = inner.get("type")
            if isinstance(inner_type, str):
                merged = {
                    key: value
                    for key, value in schema.items()
                    if key != "anyOf" and key not in _UNSUPPORTED_KEYWORDS
                }
                merged.update(inner)
                merged["type"] = [inner_type, "null"]
                return merged

    converted: Dict[str, Any] = {}
    for key, value in schema.items():
        if key in _UNSUPPORTED_KEYWORDS:
            continue
        if key in _SCHEMA_MAP_KEYS and isinstance(value, dict):
            converted[key] = {
                name: _convert_schema(subschema) for name, subschema in value.items()
            }
        elif key in _SCHEMA_LIST_KEYS and isinstance(value, list):
            converted[key] = [_convert_schema(subschema) for subschema in value]
        elif key in _SCHEMA_KEY_KEYS:
            converted[key] = _convert_schema(value)
        else:
            converted[key] = value

    if _is_object_schema(converted):
        properties = converted.get("properties")
        if isinstance(properties, dict):
            # Every property is required in strict mode. Optionality is
            # carried by a nullable type instead.
            converted["required"] = list(properties.keys())
        converted["additionalProperties"] = False

    return converted


def to_strict_json_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Convert an application JSON Schema into Groq's strict dialect.

    The input is never mutated: the returned value is a new structure.
    """

    converted = _convert_schema(schema)
    if not isinstance(converted, dict):  # pragma: no cover - defensive
        return {"type": "object", "additionalProperties": False}
    return converted


__all__ = ["to_strict_json_schema"]
