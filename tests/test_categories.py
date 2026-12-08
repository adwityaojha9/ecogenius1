"""Tests for configurable 7-category loading and normalization."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from waste_classifier.categories import load_categories_config
from waste_classifier.config import PROJECT_ROOT
from waste_classifier.exceptions import ConfigurationError


def test_default_categories_config_has_exactly_seven_slots() -> None:
    config = load_categories_config(PROJECT_ROOT / "config" / "categories.json")
    assert len(config.categories) == 7
    assert config.fallback_category == "unknown"
    assert config.allowed_categories == [*config.category_names, "unknown"]
    for name in config.category_names:
        assert config.resolve_recyclability(name) is None
    assert config.resolve_recyclability("unknown") is None


def test_explicit_recyclability_policy(tmp_path: Path) -> None:
    path = tmp_path / "policy.json"
    path.write_text(
        json.dumps(
            {
                "fallback_category": "unknown",
                "categories": [
                    {"name": "Cat_A", "recyclable": True},
                    {"name": "Cat_B", "recyclable": False},
                    {"name": "Cat_C", "recyclable": None},
                    {"name": "Cat_D", "recyclable": True},
                    {"name": "Cat_E", "recyclable": False},
                    {"name": "Cat_F", "recyclable": None},
                    {"name": "Cat_G", "recyclable": True},
                ],
            }
        ),
        encoding="utf-8",
    )
    config = load_categories_config(path)
    assert config.resolve_recyclability("Cat_A") is True
    assert config.resolve_recyclability("Cat_B") is False
    assert config.resolve_recyclability("Cat_C") is None
    assert config.resolve_recyclability("unknown") is None
    assert config.resolve_recyclability("Unrecognized") is None


def test_custom_string_list_categories_config(tmp_path: Path) -> None:
    path = tmp_path / "cats.json"
    path.write_text(
        json.dumps(
            {
                "categories": ["C1", "C2", "C3", "C4", "C5", "C6", "C7"],
                "fallback_category": "unknown",
            }
        ),
        encoding="utf-8",
    )
    config = load_categories_config(path)
    assert config.category_names == ["C1", "C2", "C3", "C4", "C5", "C6", "C7"]
    assert config.resolve_category("  c3 ") == "C3"
    assert config.resolve_category("UNKNOWN") == "unknown"
    assert config.resolve_category("Unrelated") == "unknown"


def test_rejects_wrong_category_count(tmp_path: Path) -> None:
    path = tmp_path / "bad_count.json"
    path.write_text(json.dumps({"categories": ["A", "B", "C"]}), encoding="utf-8")
    with pytest.raises(ConfigurationError) as exc_info:
        load_categories_config(path)
    assert exc_info.value.code == "invalid_category_count"


def test_rejects_duplicate_categories_case_insensitive(tmp_path: Path) -> None:
    path = tmp_path / "dup.json"
    path.write_text(
        json.dumps({"categories": ["A", "a", "B", "C", "D", "E", "F"]}),
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError) as exc_info:
        load_categories_config(path)
    assert exc_info.value.code == "duplicate_category"


def test_rejects_missing_or_malformed_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError) as missing_exc:
        load_categories_config(tmp_path / "does_not_exist.json")
    assert missing_exc.value.code == "missing_category_config"

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigurationError) as json_exc:
        load_categories_config(bad_json)
    assert json_exc.value.code == "invalid_category_config"
