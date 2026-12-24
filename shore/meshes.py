"""Model files in: STL, OBJ and 3MF -> (vertices, faces) in mm. Mirrors web/src/formats.js."""
from __future__ import annotations

import re
import zipfile
import zlib
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

UNIT_MM = {"micron": 0.001, "millimeter": 1.0, "centimeter": 10.0, "inch": 25.4, "foot": 304.8, "meter": 1000.0}
MAIN = "3D/3dmodel.model"


def read_stl(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Binary or ASCII STL -> (vertices, faces) with shared vertices."""
    with open(path, "rb") as f:
        data = f.read()
    count = int(np.frombuffer(data[80:84], "<u4")[0]) if len(data) >= 84 else 0
    if count and 84 + 50 * count <= len(data):
        rec = np.frombuffer(data[84:84 + 50 * count], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
        tri = rec["v"].astype(float)
    elif data.lstrip()[:5].lower() == b"solid":
        nums = [ln.split()[1:4] for ln in data.decode(errors="ignore").splitlines() if ln.strip().lower().startswith("vertex")]
        tri = np.array(nums, dtype=float).reshape(-1, 3, 3)
    else:
        raise ValueError(f"{path} is cut short or isn't an STL file.")
    if len(tri) < 4 or not np.isfinite(tri).all():
        raise ValueError(f"{path} holds no closed model.")
    verts, inv = np.unique(tri.reshape(-1, 3).round(6), axis=0, return_inverse=True)
    return verts, inv.reshape(-1, 3)


def read_obj(path: str) -> tuple[np.ndarray, np.ndarray]:
    verts, faces = [], []
    for line in Path(path).read_text(errors="replace").splitlines():
        p = line.split()
        if p[:1] == ["v"]:
            verts.append([float(c) for c in p[1:4]])
        elif p[:1] == ["f"]:
            face = [int(c.split("/")[0]) for c in p[1:]]
            face = [len(verts) + i if i < 0 else i - 1 for i in face]
            faces += [[face[0], face[k - 1], face[k]] for k in range(2, len(face))]
    v, f = np.array(verts, dtype=float).reshape(-1, 3), np.array(faces, dtype=int).reshape(-1, 3)
    if len(f) < 4 or f.min() < 0 or f.max() >= len(v) or not np.isfinite(v).all():
        raise ValueError(f"{path} holds no closed model.")
    return v, f


def _matrix(element: ElementTree.Element) -> np.ndarray:
    """A 3MF transform as a 4 x 3 array: rows for x, y, z and the shift."""
    m = np.array([float(c) for c in element.get("transform", "1 0 0 0 1 0 0 0 1 0 0 0").split()])
    if len(m) != 12:
        raise ValueError("damaged 3MF")
    return m.reshape(4, 3)


def _strip(root: ElementTree.Element) -> ElementTree.Element:
    """Drop XML namespaces, so that every vendor's 3MF reads the same."""
    for e in root.iter():
        e.tag = e.tag.rpartition("}")[2]
        for key in [k for k in e.attrib if "}" in k]:
            e.attrib[key.rpartition("}")[2]] = e.attrib.pop(key)
    return root


def read_3mf(path: str) -> tuple[np.ndarray, np.ndarray]:
    """The biggest object on the plate, without modifiers, blockers and cut-outs."""
    with zipfile.ZipFile(path) as z:
        names = {n.lower(): n for n in z.namelist()}
        models: dict[str, ElementTree.Element] = {}

        def model(name: str) -> ElementTree.Element:
            key = name.lstrip("/").lower()
            if key not in models:
                models[key] = _strip(ElementTree.fromstring(z.read(names[key])))
            return models[key]

        helpers = set()
        if "metadata/model_settings.config" in names:
            for part in _strip(ElementTree.fromstring(z.read(names["metadata/model_settings.config"]))).iter("part"):
                if part.get("subtype", "normal_part") != "normal_part":
                    helpers.add(part.get("id"))
        if "metadata/slic3r_pe_model.config" in names and re.search(
                rb'key="volume_type"\s+value="(?!ModelPart)', z.read(names["metadata/slic3r_pe_model.config"])):
            raise ValueError(f"{path} has modifiers or blockers. Remove them in PrusaSlicer, or export the model as STL.")

        def collect(name: str, oid: str, place: np.ndarray, out: list, depth: int = 0) -> None:
            obj = next(o for o in model(name).iter("object") if o.get("id") == oid)
            if depth > 16 or obj.get("type", "model") != "model":
                return
            v = np.array([[float(e.get(a)) for a in "xyz"] for e in obj.iter("vertex")]).reshape(-1, 3)
            f = np.array([[int(e.get(a)) for a in ("v1", "v2", "v3")] for e in obj.iter("triangle")], dtype=int).reshape(-1, 3)
            if len(f):
                if f.min() < 0 or f.max() >= len(v) or not np.isfinite(v).all():
                    raise ValueError("damaged 3MF")
                out.append((v @ place[:3] + place[3], f[:, ::-1] if np.linalg.det(place[:3]) < 0 else f))
            for c in obj.iter("component"):
                if c.get("objectid") not in helpers:
                    m = _matrix(c)
                    collect(c.get("path", name), c.get("objectid"), np.vstack([m[:3] @ place[:3], m[3] @ place[:3] + place[3]]), out, depth + 1)

        root, found = model(MAIN), []
        for item in root.iter("item"):
            parts: list = []
            if item.get("printable") != "0":
                collect(item.get("path", MAIN), item.get("objectid"), _matrix(item), parts)
            if parts:
                shift = np.cumsum([0] + [len(v) for v, _ in parts])
                found.append((np.vstack([v for v, _ in parts]) * UNIT_MM.get(root.get("unit", "millimeter"), 1.0),
                              np.vstack([f + s for (_, f), s in zip(parts, shift)])))
    if not found:
        raise ValueError(f"{path} holds no closed model.")
    return max(found, key=lambda m: np.ptp(m[0], axis=0).prod())


def read_mesh(path: str) -> tuple[np.ndarray, np.ndarray]:
    with open(path, "rb") as f:
        head = f.read(4)
    if head[:2] == b"PK" or path.lower().endswith(".3mf"):
        try:
            return read_3mf(path)
        except (zipfile.BadZipFile, zlib.error, ElementTree.ParseError, KeyError, StopIteration, TypeError):
            raise ValueError(f"{path} is damaged or isn't a 3MF file.") from None
        except ValueError as e:                          # a number that isn't one
            raise e if str(e).startswith(path) else ValueError(f"{path} is damaged or isn't a 3MF file.") from None
    try:
        return read_obj(path) if path.lower().endswith(".obj") else read_stl(path)
    except (ValueError, IndexError) as e:
        raise e if str(e).startswith(path) else ValueError(f"{path} is damaged: some of its numbers can't be read.") from None
