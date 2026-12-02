from pcbvision.classes import load_class_config
from pcbvision.voc import parse_voc, split_name

XML = """<annotation><filename>b.jpg</filename><size><width>100</width><height>80</height><depth>3</depth></size>
<object><name>resistor R10</name><bndbox><xmin>1</xmin><ymin>2</ymin><xmax>10</xmax><ymax>12</ymax></bndbox></object>
<object><name>"emi filter" EM5</name><bndbox><xmin>5</xmin><ymin>5</ymin><xmax>20</xmax><ymax>20</ymax></bndbox></object>
<object><name>connector\t"Port 2"</name><bndbox><xmin>30</xmin><ymin>30</ymin><xmax>60</xmax><ymax>50</ymax></bndbox></object>
<object><name>"electrolytic capacitor" C3</name><bndbox><xmin>60</xmin><ymin>10</ymin><xmax>80</xmax><ymax>30</ymax></bndbox></object>
</annotation>"""


def test_split_name_variants():
    assert split_name("resistor R10")[:2] == ("resistor", "R10")
    assert split_name('"emi filter" EM5')[:2] == ("emi filter", "EM5")
    t, lab, bad = split_name('connector\t"Port 2"')
    assert t == "connector" and lab == "Port 2" and bad


def test_parse_and_map(tmp_path):
    p = tmp_path / "b.xml"
    p.write_text(XML)
    ann = parse_voc(p)
    assert (ann.width, ann.height) == (100, 80) and len(ann.objects) == 4
    cfg = load_class_config()
    roles = [cfg.map_raw(o.raw_type) for o in ann.objects]
    assert roles == [("target", "resistor"), ("background", None), ("target", "connector"), ("target", "capacitor")]
