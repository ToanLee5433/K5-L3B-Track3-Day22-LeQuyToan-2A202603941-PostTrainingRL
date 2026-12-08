"""Pytest suite for Bonus S3 strict JSON net_quantity verifier."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from json_verifier import parse_net_quantity_json, verify_net_quantity_json


def test_accepts_valid_integer_json():
    assert parse_net_quantity_json('{"net_quantity": 42}') == 42
    assert parse_net_quantity_json('  {\n  "net_quantity": -7\n}  ') == -7
    assert verify_net_quantity_json('{"net_quantity": 42}', "42", truncated=False) == 1.0
    assert verify_net_quantity_json('{"net_quantity": -7}', "-7", truncated=False) == 1.0


def test_rejects_duplicate_json_keys():
    # Even if final duplicate key equals target, object_pairs_hook must reject it
    assert parse_net_quantity_json('{"net_quantity": 10, "net_quantity": 42}') is None
    assert verify_net_quantity_json('{"net_quantity": 10, "net_quantity": 42}', "42") == 0.0
    assert verify_net_quantity_json('{"net_quantity": 42, "net_quantity": 42}', "42") == 0.0


@pytest.mark.parametrize(
    "payload",
    [
        '{"net_quantity": true}',
        '{"net_quantity": false}',
    ],
)
def test_rejects_bool_values(payload):
    assert parse_net_quantity_json(payload) is None
    assert verify_net_quantity_json(payload, "1") == 0.0
    assert verify_net_quantity_json(payload, "0") == 0.0


@pytest.mark.parametrize(
    "payload",
    [
        '{"net_quantity": 42.0}',
        '{"net_quantity": "42"}',
        '{"net_quantity": [42]}',
        '{"net_quantity": null}',
        '{"other": 42}',
        '{"net_quantity": 42, "extra": 1}',
        '[42]',
        'Đáp số: 42\n{"net_quantity": 42}',
        '{"net_quantity": 42} extra text',
    ],
)
def test_rejects_wrong_types_and_extra_prose(payload):
    assert parse_net_quantity_json(payload) is None
    assert verify_net_quantity_json(payload, "42") == 0.0


def test_rejects_wrong_value_and_truncated():
    assert verify_net_quantity_json('{"net_quantity": 41}', "42", truncated=False) == 0.0
    assert verify_net_quantity_json('{"net_quantity": 42}', "42", truncated=True) == 0.0
