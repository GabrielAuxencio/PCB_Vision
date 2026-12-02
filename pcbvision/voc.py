"""Leitura robusta de anotações Pascal VOC do PCB-WACV-2019."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from lxml import etree

# object.name = 'TIPO RÓTULO' ou '"tipo composto" RÓTULO'; separador pode ser espaço ou TAB.
_NAME_RE = re.compile(r'^\s*(?:"([^"]+)"|(\S+))\s*(.*)$', re.S)


@dataclass
class VocObject:
    raw_name: str
    raw_type: str
    text_label: str
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    difficult: int = 0
    truncated: int = 0
    malformed_name: bool = False


@dataclass
class VocAnnotation:
    xml_path: Path
    filename: str
    width: int
    height: int
    depth: int
    objects: list[VocObject] = field(default_factory=list)


def split_name(raw: str) -> tuple[str, str, bool]:
    """Separa tipo e rótulo textual. Retorna (tipo, rótulo, malformado?)."""
    m = _NAME_RE.match(raw)
    if not m:
        return raw.strip(), "", True
    typ = (m.group(1) or m.group(2) or "").strip()
    label = (m.group(3) or "").strip().strip('"').strip()
    malformed = ("\t" in raw) or (raw.count('"') % 2 == 1) or raw != raw.strip()
    return typ, label, malformed


def _num(node, tag) -> float:
    txt = node.findtext(tag)
    return float(txt) if txt is not None and txt.strip() != "" else float("nan")


def parse_voc(xml_path: str | Path) -> VocAnnotation:
    xml_path = Path(xml_path)
    parser = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=False)
    root = etree.parse(str(xml_path), parser).getroot()
    size = root.find("size")
    ann = VocAnnotation(
        xml_path=xml_path,
        filename=(root.findtext("filename") or "").strip(),
        width=int(float(size.findtext("width"))) if size is not None else 0,
        height=int(float(size.findtext("height"))) if size is not None else 0,
        depth=int(float(size.findtext("depth") or 3)) if size is not None else 3,
    )
    for o in root.findall("object"):
        raw = o.findtext("name") or ""
        typ, label, malformed = split_name(raw)
        bb = o.find("bndbox")
        ann.objects.append(VocObject(
            raw_name=raw, raw_type=typ, text_label=label,
            xmin=_num(bb, "xmin"), ymin=_num(bb, "ymin"), xmax=_num(bb, "xmax"), ymax=_num(bb, "ymax"),
            difficult=int(float(o.findtext("difficult") or 0)),
            truncated=int(float(o.findtext("truncated") or 0)),
            malformed_name=malformed,
        ))
    return ann
