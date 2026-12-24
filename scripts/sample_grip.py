"""Write web/sample-grip.stl, a contoured tool grip to try the web app and the command line on."""
from pathlib import Path

import numpy as np
from skimage.measure import marching_cubes

LENGTH, STEP = 104.0, 1.2


def radius(x):
    """Grip radius in mm at x: finger grooves in the middle, closed round ends."""
    body = 13.5 + 1.6 * np.cos(2 * np.pi * x / 23) + 1.5 * (x / (LENGTH / 2)) ** 2
    end = np.clip(1 - (np.abs(x) - (LENGTH / 2 - 10)) / 10, 0, 1)
    return body * np.sqrt(1 - (1 - end) ** 2)


def main():
    x = np.arange(-LENGTH / 2 - 2, LENGTH / 2 + 2 + STEP, STEP)
    y = z = np.arange(-20, 20 + STEP, STEP)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    inside = radius(X) - np.hypot(Y / 1.15, Z)
    inside = np.minimum(inside, LENGTH / 2 - np.abs(X))
    verts, faces, _, _ = marching_cubes(inside, 0.0, spacing=(STEP,) * 3, gradient_direction="ascent")
    verts += [x[0], y[0], z[0]]
    verts[:, 2] -= verts[:, 2].min()
    tri = verts[faces].astype("<f4")
    volume = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6
    if volume < 0:
        tri = tri[:, ::-1]
    record = np.zeros(len(tri), dtype=[("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    record["v"] = tri
    out = Path(__file__).parents[1] / "web" / "sample-grip.stl"
    out.write_bytes(b"SHORE sample grip".ljust(80, b" ") + np.uint32(len(tri)).tobytes() + record.tobytes())
    print(out, len(tri), "triangles", (verts.max(0) - verts.min(0)).round(1), "mm", round(abs(volume) / 1000, 1), "cm3")


if __name__ == "__main__":
    main()
