"""Multi-transmitter Sionna scenes. Public result axes are [cell, UE, path]."""
from dataclasses import dataclass
from pathlib import Path

import drjit as dr
import mitsuba as mi
import numpy as np
import sionna.rt as rt

from maritime import scene as meshes, water
from maritime.waves import grid_mesh, moving_pose

METAL = {"relative_permittivity": 1., "conductivity": 1e7, "thickness": .01}
LAND = {"relative_permittivity": 4., "conductivity": .005, "thickness": 10.}
SOLVER = dict(max_depth=3, los=True, specular_reflection=True, diffuse_reflection=False,
              refraction=False, diffraction=True, edge_diffraction=True)


def default_nodes():
    nodes = [dict(id="shore", role="cell", kind="shore", position_m=[-100., 0., 35.],
                  travel_velocity_m_s=[0., 0., 0.], mast_m=30., power_dbm=43.)]
    for i, (x, y) in enumerate([(1000., -450.), (2500., 0.), (4000., 450.)]):
        nodes.append(dict(id=f"cell_ship_{i}", role="cell", kind="ship", position_m=[x, y, 0.],
                          travel_velocity_m_s=[5., 0., 0.], mast_m=15., power_dbm=30.))
    for i, (x, y) in enumerate((x, y) for x in [750., 2250., 3750.] for y in [-300., 300.]):
        nodes.append(dict(id=f"buoy_{i}", role="ue", kind="buoy", position_m=[x, y, 0.],
                          travel_velocity_m_s=[0., 0., 0.], mast_m=2.))
    for i, (x, y) in enumerate([(1500., 600.), (4500., -600.)]):
        nodes.append(dict(id=f"ue_ship_{i}", role="ue", kind="ship", position_m=[x, y, 0.],
                          travel_velocity_m_s=[3., 0., 0.], mast_m=15.))
    return nodes


@dataclass
class NetworkPaths:
    cell_ids: list
    ue_ids: list
    h: np.ndarray
    a: np.ndarray
    tau: np.ndarray
    valid: np.ndarray
    vertices: np.ndarray
    interactions: np.ndarray
    doppler_hz: np.ndarray
    frequency_hz: float

    def viewer_paths(self):
        coefficient = self.a * np.exp(-2j*np.pi*self.frequency_hz*self.tau)
        out = []
        for c in range(len(self.cell_ids)):
            row = []
            for u in range(len(self.ue_ids)):
                paths = []
                for p in np.flatnonzero(self.valid[c, u]):
                    active = self.interactions[c, u, p] != rt.InteractionType.NONE
                    paths.append({"a_real": float(self.a[c, u, p].real),
                                  "a_imag": float(self.a[c, u, p].imag),
                                  "coefficient_real": float(coefficient[c, u, p].real),
                                  "coefficient_imag": float(coefficient[c, u, p].imag),
                                  "delay_s": float(self.tau[c, u, p]),
                                  "vertices": self.vertices[c, u, p, active].tolist(),
                                  "antenna_motion_doppler_hz": float(self.doppler_hz[c, u, p])})
                row.append(paths)
            out.append(row)
        return out


class NetworkSolver:
    def __init__(self, scene, cell_ids, ue_ids):
        self.scene, self.cell_ids, self.ue_ids = scene, list(cell_ids), list(ue_ids)
        self.path_solver = rt.PathSolver()

    @classmethod
    def from_meshes(cls, mesh_list, cells, ues, frequency_hz, polarization):
        scene = rt.load_scene_from_string(meshes.scene_xml(mesh_list), merge_shapes=False)
        scene.frequency = frequency_hz
        scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization=polarization)
        scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization=polarization)
        for name, position in cells:
            scene.add(rt.Transmitter(name, position=list(map(float, position))))
        for name, position in ues:
            scene.add(rt.Receiver(name, position=list(map(float, position))))
        return cls(scene, [n for n, _ in cells], [n for n, _ in ues])

    def solve(self, **flags):
        paths = self.path_solver(self.scene, **flags)
        nr, nt = len(self.ue_ids), len(self.cell_ids)
        def ct(a):
            return np.asarray(a).reshape(nr, nt, -1).transpose(1, 0, 2)
        re, im = paths.a
        a = ct(re) + 1j * ct(im)
        tau, valid = ct(paths.tau), ct(paths.valid)
        interactions = np.asarray(paths.interactions)
        depth = interactions.shape[0]
        interactions = interactions.reshape(depth, nr, nt, -1).transpose(2, 1, 3, 0)
        vertices = np.asarray(paths.vertices).reshape(depth, nr, nt, -1, 3).transpose(2, 1, 3, 0, 4)
        frequency = float(np.asarray(self.scene.frequency).item())
        h = np.sum(np.where(valid, a * np.exp(-2j*np.pi*frequency*tau), 0.), axis=-1)
        return NetworkPaths(self.cell_ids, self.ue_ids, h, a, tau, valid, vertices,
                            interactions, ct(paths.doppler), frequency)

    def replace_vertices(self, name, vertices):
        params = mi.traverse(self.scene.mi_scene)
        shape = self.scene.objects[name].mi_mesh
        params[shape.id() + ".vertex_positions"] = mi.Float(np.asarray(vertices, np.float32).ravel())
        params.update()
        self.scene.scene_geometry_updated()


class CoastalNetwork:
    def __init__(self, folder, sea, frequency_hz=450e6, polarization="V", spacing=4.,
                 sea_kind="waves", bounds=(0., 5400., -1000., 1000.)):
        frequency_hz = float(frequency_hz)
        self.folder = Path(folder); self.folder.mkdir(parents=True, exist_ok=True)
        self.sea, self.sea_kind, self.nodes = sea, sea_kind, default_nodes()
        self.x, self.y, self.vertices, self.faces = grid_mesh(*bounds, spacing)
        if sea_kind == "flat":
            self.x, self.y, self.vertices, self.faces = grid_mesh(*bounds, max(bounds[1]-bounds[0], bounds[3]-bounds[2]))
        sea.prepare_grid(self.x, self.y)
        mat, _ = water.sea_material(frequency_hz, 20., 35., 10.)
        sea_ply = self.folder / "sea.ply"
        meshes.write_ply(sea_ply, self.vertices, self.faces)
        land_ply = self.folder / "land.ply"
        land_v, land_f = meshes.box_mesh([-250, 0, -2.5], [500, 2000, 15])
        meshes.write_ply(land_ply, land_v, land_f)
        items = [("sea", sea_ply, mat), ("land", land_ply, LAND)]
        self.body_meshes = {"land": (np.asarray(land_v), np.asarray(land_f))}
        self.local_bodies = {}
        for node in self.nodes:
            if node["kind"] == "shore": continue
            if node["kind"] == "ship":
                v, f = meshes.box_mesh([0, 0, 1], [40, 10, 8])
            else:
                v, f = meshes.cylinder_mesh([0, 0, 0], [0, 0, 1], 1., -1., .5)
            self.local_bodies[node["id"]] = (np.asarray(v), np.asarray(f))
            path = self.folder / (node["id"] + ".ply")
            meshes.write_ply(path, np.asarray(v)+node["position_m"], f)
            items.append((node["id"]+"_body", path, METAL))
        cells = [(n["id"], np.array(n["position_m"])+([0, 0, n["mast_m"]] if n["kind"] != "shore" else 0)) for n in self.nodes if n["role"] == "cell"]
        ues = [(n["id"], np.array(n["position_m"])+[0, 0, n["mast_m"]]) for n in self.nodes if n["role"] == "ue"]
        self.solver = NetworkSolver.from_meshes(items, cells, ues, frequency_hz, polarization)
        self.set_frequency(frequency_hz)

    def set_frequency(self, frequency_hz):
        scene = self.solver.scene
        scene.frequency = frequency_hz
        eps, conductivity = water.sionna_values(frequency_hz, 20., 35.)
        material = scene.objects["sea"].radio_material
        material.relative_permittivity = eps
        material.conductivity = conductivity

    def snapshot(self, time_s, travel=True, motion=True):
        if self.sea_kind == "waves":
            self.vertices[:, 2] = self.sea.grid_height(time_s).ravel()
            self.solver.replace_vertices("sea", self.vertices)
        poses = []
        scene = self.solver.scene
        params = mi.traverse(scene.mi_scene)
        for node in self.nodes:
            if node["kind"] == "shore":
                p = dict(base=np.array([-100., 0., 5.]), antenna=np.array(node["position_m"]),
                         orientation=np.zeros(3), rotation=np.eye(3), velocity=np.zeros(3), body_velocity=np.zeros(3))
            else:
                p = moving_pose(self.sea, node, time_s, travel, motion)
                local, faces = self.local_bodies[node["id"]]
                v = local @ p["rotation"].T + p["base"]
                shape = scene.objects[node["id"]+"_body"].mi_mesh
                params[shape.id()+".vertex_positions"] = mi.Float(v.astype(np.float32).ravel())
                self.body_meshes[node["id"]] = (v, faces)
                # Deforming/rotating scatterer Doppler is deliberately not modelled.
            device = scene.transmitters[node["id"]] if node["role"] == "cell" else scene.receivers[node["id"]]
            device.position = p["antenna"].tolist()
            device.orientation = p["orientation"].tolist()
            device.velocity = p["velocity"].tolist()
            poses.append({"id": node["id"], "role": node["role"], "kind": node["kind"],
                          **{key: np.asarray(val).tolist() for key, val in p.items()}})
        params.update()
        scene.scene_geometry_updated()
        return poses

    def radio_map(self, height, cell_size=100., samples=1000000, seed=42):
        rm = rt.RadioMapSolver()(self.solver.scene, center=[2500., 0., height], orientation=[0., 0., 0.],
                                 size=[5000., 1800.], cell_size=[cell_size, cell_size],
                                 samples_per_tx=samples, seed=seed, **SOLVER)
        return np.asarray(rm.path_gain)
