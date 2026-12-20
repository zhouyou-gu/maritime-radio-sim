"""Sea scenes for Sionna RT: mesh files plus scene XML with explicit radio materials."""

from pathlib import Path

import numpy as np


def write_ply(path, vertices, faces):
    """Write a binary little-endian PLY mesh (float32 vertices, int32 triangles)."""
    vertices = np.asarray(vertices, dtype="<f4")
    faces = np.asarray(faces, dtype="<i4")
    # Each face is a uchar count (3) followed by three int32 indices.
    records = np.empty(len(faces), dtype=[("count", "u1"), ("index", "<i4", (3,))])
    records["count"] = 3
    records["index"] = faces
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\n"
        f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n"
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(vertices.tobytes())
        f.write(records.tobytes())


def flat_sea_mesh(x_min, x_max, y_min, y_max):
    """Two triangles covering the rectangle at z = 0, normals pointing up (+z)."""
    vertices = [[x_min, y_min, 0.0], [x_max, y_min, 0.0], [x_max, y_max, 0.0], [x_min, y_max, 0.0]]
    faces = [[0, 1, 2], [0, 2, 3]]
    return vertices, faces


def swell_corners(x_min, x_max, dx):
    """x of the facet corners of a swell mesh: evenly spaced, at most dx apart."""
    return np.linspace(x_min, x_max, int(np.ceil((x_max - x_min) / dx)) + 1)


def swell_mesh(x_min, x_max, half_width, elevation, dx):
    """Sea surface z = elevation(x), uniform along y, with facet corners from swell_corners.
    Each x-segment is one flat facet (two triangles) spanning the full width;
    normals point up."""
    x = swell_corners(x_min, x_max, dx)
    z = elevation(x)
    vertices = np.stack([np.repeat(x, 2), np.tile([-half_width, half_width], len(x)), np.repeat(z, 2)], axis=-1)
    i = np.arange(len(x) - 1)
    a, b, c, d = 2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3      # (i,-y) (i,+y) (i+1,-y) (i+1,+y)
    faces = np.concatenate([np.stack([a, c, d], -1), np.stack([a, d, b], -1)])
    return vertices, faces


def cylinder_mesh(base, axis, radius, z_bottom, z_top, sides=24):
    """Closed cylinder around the line base + s * axis for s in [z_bottom, z_top]; normals outward."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    u = np.cross(axis, [0.0, 1.0, 0.0])
    u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-9 else np.array([1.0, 0.0, 0.0])
    v = np.cross(axis, u)
    angles = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * v
    base = np.asarray(base, float)
    bottom = base + z_bottom * axis + radius * ring
    top = base + z_top * axis + radius * ring
    vertices = np.concatenate([bottom, top, [base + z_bottom * axis], [base + z_top * axis]])
    cb, ct = 2 * sides, 2 * sides + 1
    faces = []
    for k in range(sides):
        k2 = (k + 1) % sides
        faces += [[k, k2, sides + k2], [k, sides + k2, sides + k],     # side
                  [cb, k2, k], [ct, sides + k, sides + k2]]            # bottom, top caps
    return vertices, np.array(faces)


def box_mesh(center, size):
    """Closed axis-aligned box; normals outward."""
    c = np.asarray(center, float)
    h = np.asarray(size, float) / 2
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h + c
    faces = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5],    # -x, +x
             [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],    # -y, +y
             [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]    # -z, +z
    return corners, np.array(faces)


def knife_mesh(top_z, interior_angle_deg, half_width, bottom_z):
    """Solid knife along y: two faces meeting at a sharp top edge (x = 0, z = top_z)
    at the given interior angle, closed at bottom_z. The top edge borders two
    faces, so Sionna treats it as a wedge rather than a free edge."""
    spread = np.tan(np.radians(interior_angle_deg) / 2) * (top_z - bottom_z)
    profile = [(-spread, bottom_z), (0.0, top_z), (spread, bottom_z)]
    vertices = []
    for x, z in profile:
        vertices.append([x, -half_width, z])
        vertices.append([x, half_width, z])
    faces = [[0, 2, 3], [0, 3, 1],      # left face
             [2, 4, 5], [2, 5, 3],      # right face
             [4, 0, 1], [4, 1, 5]]      # bottom
    return vertices, faces


def ridge_mesh(radius, num_facets, half_width, bottom_z):
    """Ridge along y whose cross-section is a semicircle of the given radius,
    top at z = 0, split into num_facets flat facets, on vertical walls down to
    bottom_z. Adjacent facets share vertices so Sionna sees their common edges
    as wedges. Normals point outward.
    """
    angles = np.linspace(np.pi, 0.0, num_facets + 1)          # left to right over the top
    profile = [(-radius, bottom_z)]
    profile += [(radius * np.cos(a), -radius + radius * np.sin(a)) for a in angles]
    profile += [(radius, bottom_z)]
    vertices = []
    for x, z in profile:
        vertices.append([x, -half_width, z])
        vertices.append([x, half_width, z])
    faces = []
    for i in range(len(profile) - 1):
        a, b, c, d = 2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3    # (i,-y) (i,+y) (i+1,-y) (i+1,+y)
        faces.append([a, c, d])
        faces.append([a, d, b])
    return vertices, faces


def scene_xml(meshes):
    """Scene XML for meshes given as [(name, ply_path, material)].

    material is a dict with relative_permittivity, conductivity, thickness.
    Every material is a plain `radio-material` with explicit values.
    """
    parts = ['<scene version="2.1.0">']
    for name, ply_path, material in meshes:
        parts.append(
            f'  <bsdf type="radio-material" id="{name}-material">\n'
            f'    <float name="relative_permittivity" value="{material["relative_permittivity"]!r}"/>\n'
            f'    <float name="conductivity" value="{material["conductivity"]!r}"/>\n'
            f'    <float name="thickness" value="{material["thickness"]!r}"/>\n'
            f'  </bsdf>\n'
            f'  <shape type="ply" id="mesh-{name}">\n'
            f'    <string name="filename" value="{Path(ply_path).resolve()}"/>\n'
            f'    <boolean name="face_normals" value="true"/>\n'
            f'    <ref id="{name}-material" name="bsdf"/>\n'
            f'  </shape>'
        )
    parts.append("</scene>")
    return "\n".join(parts)
