import json
import zipfile

import numpy as np
import pytest
import trimesh

from shore import calibrate
from shore.catalogue import entry
from shore.cli import DEFAULT_CATALOGUE, MATERIALS, compile_mesh, main
from shore.export3mf import write_3mf
from shore.meshes import read_mesh
from shore.voxelize import voxelize

CAT = json.load(open(DEFAULT_CATALOGUE))
CONTRAST = json.loads(calibrate.OUT.read_text())["rows"]
BOX = trimesh.creation.box((40, 10, 8))

ORCA = """<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06">
<resources><object id="5" type="model"><components>
<component p:path="/3D/Objects/part_1.model" objectid="1" transform="-1 0 0 0 1 0 0 0 1 0 0 0"/>
<component p:path="/3D/Objects/part_1.model" objectid="2" transform="1 0 0 0 1 0 0 0 1 60 0 0"/></components></object>
<object id="6" type="model"><mesh><vertices>{small_v}</vertices><triangles>{small_f}</triangles></mesh></object></resources>
<build><item objectid="6"/><item objectid="5" transform="0 1 0 -1 0 0 0 0 1 100 100 4"/></build></model>"""


def _mesh_xml(m):
    return ("".join(f'<vertex x="{x}" y="{y}" z="{z}"/>' for x, y, z in m.vertices),
            "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in m.faces))


def orca_3mf(path):
    """As Bambu Studio and Orca save: meshes in their own files, a modifier, a mirrored part, two objects on the plate."""
    v, f = _mesh_xml(BOX)
    small_v, small_f = _mesh_xml(trimesh.creation.box((5, 5, 5)))
    objects = "".join(f'<object id="{n}" type="model"><mesh><vertices>{v}</vertices><triangles>{f}</triangles></mesh></object>' for n in (1, 2))
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("3D/3dmodel.model", ORCA.format(small_v=small_v, small_f=small_f))
        z.writestr("3D/Objects/part_1.model", f'<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources>{objects}</resources></model>')
        z.writestr("Metadata/model_settings.config", '<config><object id="5"><part id="1" subtype="normal_part"/><part id="2" subtype="modifier_part"/></object></config>')


def test_obj_and_3mf_hold_the_same_model_as_the_stl(tmp_path):
    for name in ("m.stl", "m.obj", "m.3mf"):
        BOX.export(tmp_path / name)
        v, f = read_mesh(str(tmp_path / name))
        assert np.allclose(np.ptp(v, axis=0), (40, 10, 8), atol=1e-4), name
        assert voxelize(v, f, 0.5)[0].sum() == 80 * 20 * 16, name


def test_an_orca_plate_gives_its_biggest_object_without_the_modifier(tmp_path):
    orca_3mf(tmp_path / "o.3mf")
    v, f = read_mesh(str(tmp_path / "o.3mf"))
    assert np.allclose(v.min(axis=0), (95, 80, 0)) and np.allclose(v.max(axis=0), (105, 120, 8))
    assert trimesh.Trimesh(v, f).volume == pytest.approx(3200)       # the mirrored part keeps its faces outwards


def test_units_are_converted(tmp_path):
    v, f = _mesh_xml(trimesh.creation.box((1, 1, 1)))
    with zipfile.ZipFile(tmp_path / "i.3mf", "w") as z:
        z.writestr("3D/3dmodel.model", f'<model unit="inch"><resources><object id="1"><mesh><vertices>{v}</vertices><triangles>{f}</triangles></mesh></object></resources><build><item objectid="1"/></build></model>')
    assert np.allclose(np.ptp(read_mesh(str(tmp_path / "i.3mf"))[0], axis=0), 25.4)


def test_own_3mf_reads_back(tmp_path):
    write_3mf(str(tmp_path / "s.3mf"), [("PLA", 1, BOX.vertices, BOX.faces)])
    assert np.allclose(np.ptp(read_mesh(str(tmp_path / "s.3mf"))[0], axis=0), (40, 10, 8), atol=1e-3)


def test_damaged_files_get_a_message(tmp_path):
    orca_3mf(tmp_path / "o.3mf")
    (tmp_path / "cut.3mf").write_bytes((tmp_path / "o.3mf").read_bytes()[:400])
    (tmp_path / "text.3mf").write_text("hello")
    (tmp_path / "bad.obj").write_text("v 0 0 0\nf 1 2 3\n")
    (tmp_path / "z.json").write_text('{"base": 8}')
    for name in ("cut.3mf", "text.3mf", "bad.obj"):
        with pytest.raises(SystemExit, match="shore: "):
            main([str(tmp_path / name), str(tmp_path / "z.json"), "-o", str(tmp_path / "x.3mf")])


def test_bend_modulus_matches_beam_theory_and_refuses_large_sags():
    # A 12 x 4 mm bar on an 80 mm span with E = 20 MPa under 0.2 N: sag = F L^3 / (48 E I)
    sag = 0.2 * 80 ** 3 / (48 * 20 * 64)
    assert calibrate.bend_modulus(0.2 / 9.80665 * 1000, sag, 80, 12, 4) == pytest.approx(20)
    with pytest.raises(ValueError, match="tenth"):
        calibrate.bend_modulus(20, 9, 80, 12, 4)
    with pytest.raises(ValueError, match="above 0"):
        calibrate.bend_modulus(20, 0, 80, 12, 4)


@pytest.mark.parametrize("stiff,soft,measured", [("PLA", "TPU 95A", {"PLA": 2600, "TPU 95A": 31}), ("TPU 95A", "TPU 85A", {"TPU 85A": 19}),
                                                 ("PLA", "PETG", {"PETG": 1500}), ("PETG", "air", {"PETG": 1500})])
def test_rescaled_rows_match_a_new_simulation(stiff, soft, measured):
    materials = calibrate.check_moduli(measured, MATERIALS)
    rows = calibrate.rescale(CAT["rows"], CONTRAST, MATERIALS, materials)
    for level in (0.55, 1.05):
        row = next(r for r in rows if (r["stiff"], r["soft"], r["param"]) == (stiff, soft, level))
        assert row["Ez"] == pytest.approx(entry(materials[stiff], materials[soft], "gyroid", level)["Ez"], rel=0.02)


def test_implausible_or_crossed_measurements_are_refused():
    for measured, message in (({"PLA": 90}, "outside"), ({"ABS": 2000}, "No filament"), ({"PLA": 1800, "PETG": 2500}, "as stiff as")):
        with pytest.raises(ValueError, match=message):
            calibrate.check_moduli(measured, MATERIALS)


def test_a_softer_filament_gets_more_of_the_stiff_one(tmp_path):
    BOX.export(tmp_path / "b.stl")
    volumes = []
    for measured in (None, {"PLA": 2200.0}):
        rep = compile_mesh(str(tmp_path / "b.stl"), {"base": 700}, ["TPU 95A", "PLA"], str(tmp_path / "b.3mf"), CAT, measured=measured)
        volumes.append({p["material"]: p["volume_cm3"] for p in rep["parts"]}["PLA"])
    assert volumes[1] > volumes[0] * 1.03


def test_vtk_field_holds_what_was_asked(tmp_path):
    BOX.export(tmp_path / "b.stl")
    (tmp_path / "z.json").write_text(json.dumps({"base": 15, "zones": [{"type": "gradient", "axis": "x", "from": 15, "to": 3000}]}))
    main([str(tmp_path / "b.stl"), str(tmp_path / "z.json"), "-m", "PLA,TPU 85A", "-o", str(tmp_path / "b.3mf"), "--vtk", str(tmp_path / "b.vtk"), "--measured", "PLA=3000"])
    data = (tmp_path / "b.vtk").read_bytes()
    assert b"DIMENSIONS 101 26 21" in data
    body = data.split(b"LOOKUP_TABLE default\n")
    e = np.frombuffer(body[1][:4 * 100 * 25 * 20], ">f4").reshape((100, 25, 20), order="F")
    heads = np.frombuffer(body[2][:2 * 100 * 25 * 20], ">i2").reshape((100, 25, 20), order="F")
    assert e[0].max() < 17 and e[-1].min() > 2700
    assert (heads[0] == 1).mean() > 0.9 and (heads[-1] == 0).mean() > 0.8
