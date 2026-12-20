"""Bounded GPU checks before the coastal experiments. Failures are retained."""
import gc
import json
import resource
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import sionna.rt as rt
from maritime import link, scene, water, diffraction
from maritime.common import C,path_gain_db,free_space_path_gain_db
from maritime.network import NetworkSolver,CoastalNetwork,SOLVER
from maritime.waves import DirectionalSea,WaveParameters,grid_mesh
from maritime.artifacts import write_json


def main():
    link.require_cuda();out=ROOT/"results/network_probe";out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter();record={"checks":{},"wave_checks":[],"parameters":{"frequency_hz":450e6,"polarization":"V"}}
    material,eta=water.sea_material(450e6,20,35,10)
    path=out/"sea.ply";scene.write_ply(path,*scene.flat_sea_mesh(-500,1000,-500,500))
    cells=[("c0",[0.,0.,2.]),("c1",[100.,50.,15.])]
    ues=[("u0",[200.,0.,15.]),("u1",[500.,0.,2.])]
    solver=NetworkSolver.from_meshes([("sea",path,material)],cells,ues,450e6,"V")
    multi=solver.solve(**link.SINGLE_BOUNCE)
    difference=[]
    for c,(_,position) in enumerate(cells):
        single=link.channel([("sea",path,material)],position,np.array([p for _,p in ues]),450e6,"V",**link.SINGLE_BOUNCE)
        difference.append(float(np.max(np.abs(path_gain_db(multi.h[c])-path_gain_db(single.h)))))
    record["checks"]["multi_cell_vs_single_cell"]={"largest_difference_db":max(difference),"passed":max(difference)<.01}
    knife=out/"knife.ply";scene.write_ply(knife,*scene.knife_mesh(0.,5.,5000.,-5000.))
    tx=np.array([-500.,0.,3.]);edge=np.zeros(3)
    # Omit the known exact shadow-boundary degeneracy at receiver height -3 m.
    heights=np.array([h for h in np.linspace(45,-60,106) if abs(h+3)>.001])
    receivers=np.column_stack((np.full_like(heights,500.),np.zeros_like(heights),heights))
    diffraction_checks=[]
    for frequency in [160e6,450e6,900e6]:
        wavelength=C/frequency
        nu=diffraction.knife_edge_nu(-(3+heights)/2,np.linalg.norm(tx-edge),np.linalg.norm(receivers-edge,axis=-1),wavelength)
        reference=free_space_path_gain_db(np.linalg.norm(receivers-tx,axis=-1),wavelength)-diffraction.knife_edge_loss_db(nu)
        for polarization in ["V","H"]:
            result=link.channel([("knife",knife,{"relative_permittivity":1.,"conductivity":1e7,"thickness":.01})],
                tx,receivers,frequency,polarization,max_depth=1,los=True,specular_reflection=False,
                diffuse_reflection=False,refraction=False,diffraction=True,edge_diffraction=False)
            error=path_gain_db(result.h)-reference
            good=bool(np.all(np.isfinite(error)) and np.max(abs(error))<=1.)
            diffraction_checks.append({"frequency_hz":frequency,"polarization":polarization,
                "largest_error_db":float(np.max(abs(error))) if np.all(np.isfinite(error)) else None,"passed":good})
    record["checks"]["knife_edge_frequencies"]={"cases":diffraction_checks,"passed":all(r["passed"] for r in diffraction_checks)}
    # Map measures total polarization power. This coplanar flat test has no cross-polarization.
    map_solver=NetworkSolver.from_meshes([("sea",path,material)],[cells[0]],ues,450e6,"V")
    map_checks=[]
    for cellsize in [10.,20.]:
        values=[]
        for samples in [1000000,4000000]:
            rm=rt.RadioMapSolver()(map_solver.scene,center=[300.,0.,15.],size=[200.,cellsize],
                orientation=[0.,0.,0.],cell_size=[cellsize,cellsize],samples_per_tx=samples,
                **link.SINGLE_BOUNCE)
            values.append(np.asarray(rm.path_gain)[0,0])
        # Dense midpoint samples in each map cell; add V/H receiver path powers.
        positions=[]
        for x in np.arange(200+cellsize/2,400,cellsize):
            for dx in (np.arange(5)+.5)/5*cellsize-cellsize/2:
                for dy in (np.arange(5)+.5)/5*cellsize-cellsize/2:positions.append([x+dx,dy,15.])
        reference=link.channel([("sea",path,material)],cells[0][1],np.array(positions),450e6,"V",**link.SINGLE_BOUNCE)
        expected=np.sum(np.where(reference.valid,abs(reference.a)**2,0),axis=-1).reshape(-1,25).mean(axis=1)
        with np.errstate(divide="ignore"):
            delta=10*np.log10(values[-1]/expected)
            convergence=10*np.log10(values[-1]/values[0])
        finite=np.isfinite(delta)&np.isfinite(convergence)
        passed=bool(np.all(finite) and np.max(abs(delta))<=1 and np.max(abs(convergence))<=1)
        map_checks.append({"cell_size_m":cellsize,"largest_error_db":float(np.max(abs(delta))) if np.all(finite) else None,
                           "sampling_change_db":float(np.max(abs(convergence))) if np.all(finite) else None,"passed":passed})
    record["checks"]["power_sum_map"]={"cases":map_checks,"passed":all(x["passed"] for x in map_checks)}
    # Same components and positions at each spatial resolution.
    wave=DirectionalSea(); reference=None
    gains={}
    for height in [0.,.001,.5,1.,2.]:
        wave=DirectionalSea(WaveParameters(significant_height_m=height))
        for spacing in [4.,2.,1.]:
            x,y,v,f=grid_mesh(-50,550,-100,100,spacing);wave.prepare_grid(x,y)
            v[:,2]=wave.grid_height(0).ravel();scene.write_ply(path,v,f)
            for samples,seed in [(100000,42),(1000000,42),(1000000,43)]:
                r=link.channel([("sea",path,material)],[0,0,2],np.array([[100,0,15],[300,0,15],[500,0,15]]),450e6,"V",
                     **{**SOLVER,"diffraction":False,"edge_diffraction":False},samples_per_src=samples,max_num_paths_per_src=samples,seed=seed)
                gain=path_gain_db(r.h)
                key=(height,spacing,samples,seed);gains[key]=gain
                record["wave_checks"].append(dict(height_m=height,spacing_m=spacing,samples=samples,seed=seed,
                    path_gain_db=gain.tolist(),paths_found=r.valid.sum(axis=-1).tolist()))
        print(f"Wave probe Hs={height:g} m finished",flush=True)
        write_json(out/"record.json",record)
    zero=gains[(0.,1.,1000000,42)]
    vanish=max(float(np.max(abs(gains[(.001,s,1000000,42)]-zero))) for s in [4.,2.,1.])
    mesh=max(float(np.max(abs(gains[(h,2.,1000000,42)]-gains[(h,1.,1000000,42)]))) for h in [.5,1.,2.])
    ray=max(float(np.max(abs(gains[(h,s,1000000,42)]-gains[(h,s,100000,42)]))) for h in [.5,1.,2.] for s in [4.,2.,1.])
    repeat=max(float(np.max(abs(gains[(h,s,1000000,42)]-gains[(h,s,1000000,43)]))) for h in [.5,1.,2.] for s in [4.,2.,1.])
    for name,value in [("vanishing_wave",vanish),("mesh_resolution",mesh),("ray_count",ray),("solver_repeatability",repeat)]:
        record["checks"][name]={"largest_difference_db":value,"passed":value<=1.}
    identical=[]
    for _ in range(2):
        repeated=link.channel([("sea",path,material)],[0,0,2],np.array([[100,0,15],[300,0,15],[500,0,15]]),450e6,"V",
            **{**SOLVER,"diffraction":False,"edge_diffraction":False},samples_per_src=1000000,max_num_paths_per_src=1000000,seed=42)
        identical.append(path_gain_db(repeated.h))
    identical_error=float(np.max(abs(identical[1]-identical[0])))
    record["checks"]["identical_run_repeatability"]={"largest_difference_db":identical_error,"passed":identical_error<=1.}
    # Full extent small number of snapshots, sequential scene reuse; measure actual cost.
    n=CoastalNetwork(out/"coast",DirectionalSea(),spacing=4.)
    elapsed=[]
    for t in [0.,.1,.2]:
        tick=time.perf_counter();n.snapshot(t)
        r=n.solver.solve(**SOLVER,samples_per_src=100000,max_num_paths_per_src=100000)
        elapsed.append(time.perf_counter()-tick)
    record["coastal_probe"]={"seconds_per_snapshot":elapsed,"vertices":len(n.vertices),"faces":len(n.faces),
                             "peak_host_memory_gb":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
                             "all_links_shape":list(r.h.shape),"samples_per_src":100000}
    record["elapsed_s"]=time.perf_counter()-start
    record["passed"]=all(x["passed"] for x in record["checks"].values())
    record["physical_wave_results_validated"]=all(record["checks"][name]["passed"] for name in
        ["vanishing_wave","mesh_resolution","ray_count","solver_repeatability","identical_run_repeatability"])
    write_json(out/"record.json",record)
    print(json.dumps({k:v for k,v in record.items() if k!="wave_checks"},indent=2),flush=True)


if __name__=="__main__":main()
