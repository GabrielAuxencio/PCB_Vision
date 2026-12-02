"""Carregamento da definição canônica de classes (configs/classes.yaml)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "classes.yaml"


@dataclass(frozen=True)
class ClassInfo:
    id: int
    key: str
    name_pt: str
    plural_pt: str
    required: bool
    color: str  # "#RRGGBB"

    @property
    def bgr(self) -> tuple[int, int, int]:
        h = self.color.lstrip("#")
        r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
        return (b, g, r)


@dataclass(frozen=True)
class ClassConfig:
    classes: tuple[ClassInfo, ...]
    raw_mapping: dict
    background: frozenset
    ignore: frozenset
    external_mapping: dict

    @property
    def keys(self) -> list[str]:
        return [c.key for c in self.classes]

    @property
    def names_pt(self) -> dict[str, str]:
        return {c.key: c.name_pt for c in self.classes}

    def by_key(self, key: str) -> ClassInfo:
        for c in self.classes:
            if c.key == key:
                return c
        raise KeyError(key)

    def id_of(self, key: str) -> int:
        return self.by_key(key).id

    def map_raw(self, raw_type: str) -> tuple[str, str | None]:
        """Retorna (papel, classe) com papel em {'target','background','ignore','unmapped'}."""
        t = normalize_type(raw_type)
        if t in self.raw_mapping:
            return "target", self.raw_mapping[t]
        if t in self.background:
            return "background", None
        if t in self.ignore:
            return "ignore", None
        return "unmapped", None


def normalize_type(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace('"', " ").strip().lower())


@lru_cache(maxsize=4)
def load_class_config(path: str | Path = DEFAULT_CONFIG) -> ClassConfig:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    classes = tuple(
        ClassInfo(id=i, key=c["key"], name_pt=c["name_pt"], plural_pt=c["plural_pt"],
                  required=bool(c["required"]), color=c["color"])
        for i, c in enumerate(cfg["classes"])
    )
    keys = {c.key for c in classes}
    raw_mapping = {normalize_type(k): v for k, v in cfg.get("raw_mapping", {}).items()}
    bad = set(raw_mapping.values()) - keys
    if bad:
        raise ValueError(f"raw_mapping aponta para classes inexistentes: {bad}")
    ext = {normalize_type(k): v for k, v in (cfg.get("external_mapping") or {}).items()}
    return ClassConfig(
        classes=classes,
        raw_mapping=raw_mapping,
        background=frozenset(normalize_type(x) for x in cfg.get("background", [])),
        ignore=frozenset(normalize_type(x) for x in cfg.get("ignore", [])),
        external_mapping=ext,
    )
