# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Validate contract documents against the generated JSON Schemas shipped in the package. Schemas are read on first call."""
import functools

import jsonschema
from referencing import Registry, Resource

from oraql.contracts import resources


@functools.cache
def _registry() -> tuple[dict, Registry]:
    schemas = resources.schemas()
    reg = Registry()
    for s in schemas.values():
        reg = reg.with_resource(s["$id"], Resource.from_contents(s))
    for fn, s in schemas.items():
        reg = reg.with_resource(fn, Resource.from_contents(s))
    return schemas, reg


def validator(name: str) -> jsonschema.Draft202012Validator:
    """Validator for one schema file, for example `native_program.json`, with cross-file references resolved."""
    schemas, reg = _registry()
    return jsonschema.Draft202012Validator(schemas[name], registry=reg)


def errors(doc: dict, name: str) -> list:
    return list(validator(name).iter_errors(doc))


def validator_for(s: dict) -> jsonschema.Draft202012Validator:
    """Validator for a schema shipped by another package, whose references
    into these schemas resolve through the same registry."""
    _, reg = _registry()
    return jsonschema.Draft202012Validator(s, registry=reg.with_resource(s["$id"], Resource.from_contents(s)))
