import * as THREE from './vendor/three.module.min.js';
import {OrbitControls} from './vendor/OrbitControls.js';
import {makeOcean,heightSlopes} from './ocean.js';

const $=id=>document.getElementById(id), colors=[0xffc875,0x55d5cf,0x9cafff,0xf396cb];
const cssColors=colors.map(c=>'#'+c.toString(16).padStart(6,'0'));
let manifest,folder,frame,hopping,mapData,index=0,playing=false,clockStart=0,timeStart=0,loading=false;
let generation=0,geometry,seaMesh,frameCache=new Map(),heightCache=new Map(),queuedFrame=null,following=false;
let nextFrame=null,dynamicObjects=[],followPosition=null;const seaBlend={value:0};
let previousFrameTime=null;const frameIntervals=[];
const scene=new THREE.Scene();scene.background=new THREE.Color('#101a24');
const camera=new THREE.PerspectiveCamera(45,1,.1,40000);camera.up.set(0,0,1);
const renderer=new THREE.WebGLRenderer({antialias:true});renderer.setPixelRatio(Math.min(devicePixelRatio,1.5));
$('scene').append(renderer.domElement);const controls=new OrbitControls(camera,renderer.domElement);
const ocean=makeOcean(seaBlend);scene.add(ocean.horizon);
const slopeCache=new Map();
const world=new THREE.Group(),objects=new THREE.Group(),rays=new THREE.Group();scene.add(world);world.add(objects,rays);rays.visible=$('showPaths').checked;
scene.add(new THREE.AmbientLight(0xffffff,1.6));const sun=new THREE.DirectionalLight(0xffffff,2);sun.position.set(-1000,-1000,5000);scene.add(sun);
const observer=new ResizeObserver(()=>{const r=$('scene').getBoundingClientRect();renderer.setSize(r.width,r.height,false);camera.aspect=r.width/r.height;camera.updateProjectionMatrix();drawCharts();});observer.observe($('scene'));

async function json(url){const r=await fetch(url,{cache:'no-store'});if(!r.ok)throw Error(`${r.status}: ${url}`);return r.json();}
function clear(group){for(const child of [...group.children]){group.remove(child);child.geometry?.dispose();child.material?.dispose();child.dispose?.();}}
function fail(error){$('error').textContent=error.message||String(error);playing=false;$('play').textContent='Play';}
function whole(){following=false;followPosition=null;const vfov=THREE.MathUtils.degToRad(camera.fov),hfov=2*Math.atan(Math.tan(vfov/2)*camera.aspect),distance=Math.max(2900/Math.tan(hfov/2),800/Math.tan(vfov/2))+1200;controls.target.set(2450,0,80);camera.position.set(2450,-distance*.8,80+distance*.6);controls.update();}
function nodeName(id){
  if(id==='shore')return 'Shore cell';
  if(id.startsWith('buoy_'))return `Buoy UE ${Number(id.split('_').at(-1))+1}`;
  if(id.startsWith('ue_ship_'))return `Ship UE ${Number(id.split('_').at(-1))+1}`;
  if(id.startsWith('cell_ship_'))return `Ship cell ${Number(id.split('_').at(-1))+1}`;
  return id;
}
function antennaPoint(id,alpha){
  const p=frame.poses.find(p=>p.id===id),q=nextFrame?.poses.find(candidate=>candidate.id===id);
  const point=new THREE.Vector3(...p.antenna);
  if(q&&alpha){const qa=rotation(p),qb=rotation(q);point.sub(new THREE.Vector3(...p.base)).applyQuaternion(qa.clone().invert()).applyQuaternion(qa.slerp(qb,alpha)).add(new THREE.Vector3(...p.base).lerp(new THREE.Vector3(...q.base),alpha));}
  point.z*=world.scale.z;return point;
}
function close(){
  if(!frame)return;following=true;$('height').value='1';world.scale.z=1;$('heightValue').textContent='1×';
  const id=$('cameraNode').value,p=antennaPoint(id,seaBlend.value),buoy=id.startsWith('buoy_');
  followPosition=p.clone();controls.target.copy(p);camera.position.copy(p).add(buoy?new THREE.Vector3(15,-20,12):new THREE.Vector3(80,-100,55));controls.update();
}
function selectCamera(id){$('cameraNode').value=id;$('oceanCameraNode').value=id;close();}

function makeGrid(grid){
  if(seaMesh){world.remove(seaMesh);geometry.dispose();}
  const nx=grid.x.length,ny=grid.y.length,vertices=new Float32Array(nx*ny*3),faces=new Uint32Array((nx-1)*(ny-1)*6);
  for(let y=0;y<ny;y++)for(let x=0;x<nx;x++){const a=y*nx+x;vertices[3*a]=grid.x[x];vertices[3*a+1]=grid.y[y];}
  let i=0;for(let y=0;y<ny-1;y++)for(let x=0;x<nx-1;x++){const a=y*nx+x;faces.set([a,a+1,a+nx+1],i);i+=3;}
  for(let y=0;y<ny-1;y++)for(let x=0;x<nx-1;x++){const a=y*nx+x;faces.set([a,a+nx+1,a+nx],i);i+=3;}
  geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.BufferAttribute(vertices,3));geometry.setIndex(new THREE.BufferAttribute(faces,1));geometry.setAttribute('nextHeight',new THREE.BufferAttribute(new Float32Array(nx*ny),1));geometry.computeBoundingSphere();geometry.boundingSphere.radius+=50;
  geometry.setAttribute('surfaceSlope',new THREE.BufferAttribute(new Float32Array(nx*ny*2),2));
  geometry.setAttribute('nextSlope',new THREE.BufferAttribute(new Float32Array(nx*ny*2),2));
  seaMesh=new THREE.Mesh(geometry,ocean.material);world.add(seaMesh);
}
async function heights(path){if(heightCache.has(path))return heightCache.get(path);const r=await fetch(path);if(!r.ok)throw Error(`Missing traced geometry: ${path}`);const stream=r.body.pipeThrough(new DecompressionStream('gzip'));const data=new Float32Array(await new Response(stream).arrayBuffer());heightCache.set(path,data);if(heightCache.size>3)heightCache.delete(heightCache.keys().next().value);return data;}
function validateFrame(f){
  if(!Array.isArray(f.poses)||f.paths?.length!==3||f.path_gain?.length!==3||!Array.isArray(f.bodies))throw Error('Invalid network frame');
  for(let k=0;k<3;k++)if(f.paths[k].length!==manifest.cell_ids.length||f.paths[k].some(row=>row.length!==manifest.ue_ids.length))throw Error('Invalid cell/UE path axes');
}

async function frameData(n,root,token){
  if(frameCache.has(n))return frameCache.get(n);
  const f=await json(root+manifest.frames[n].file);if(token!==generation)return null;validateFrame(f);
  frameCache.set(n,f);if(frameCache.size>12)frameCache.delete(frameCache.keys().next().value);return f;
}
function rotation(p){const r=p.rotation;return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().set(r[0][0],r[0][1],r[0][2],0,r[1][0],r[1][1],r[1][2],0,r[2][0],r[2][1],r[2][2],0,0,0,0,1));}
function registerObject(object,id){const p=frame.poses.find(p=>p.id===id),q=nextFrame?.poses.find(p=>p.id===id);if(!p||!q||p.kind==='shore')return;object.updateMatrix();object.matrixAutoUpdate=false;const a=new THREE.Vector3(...p.base),b=new THREE.Vector3(...q.base),qa=rotation(p),qb=rotation(q),unit=new THREE.Vector3(1,1,1);dynamicObjects.push({object,a,b,qa,qb,initial:object.matrix.clone(),inverse:new THREE.Matrix4().compose(a,qa,unit).invert()});}
function interpolateGeometry(alpha){
  if(!frame)return;alpha=$('exact').checked?0:Math.max(0,Math.min(1,alpha));seaBlend.value=alpha;
  const unit=new THREE.Vector3(1,1,1);
  for(const d of dynamicObjects){if(alpha===0)d.object.matrix.copy(d.initial);else{const transform=new THREE.Matrix4().compose(d.a.clone().lerp(d.b,alpha),d.qa.clone().slerp(d.qb,alpha),unit);d.object.matrix.copy(transform.multiply(d.inverse).multiply(d.initial));}d.object.matrixWorldNeedsUpdate=true;}
  if(following){const point=antennaPoint($('cameraNode').value,alpha);if(followPosition){const delta=point.clone().sub(followPosition);camera.position.add(delta);controls.target.add(delta);}followPosition=point;}

  const t=frame.time_s+alpha*((nextFrame?.time_s??frame.time_s)-frame.time_s);
  $('clock').textContent=`${t.toFixed(2)} s · radio ${frame.time_s.toFixed(1)} s · ${index+1}/${manifest.frames.length}`;
  ocean.uniforms.oceanTime.value=t;
  $('oceanClock').textContent=`${t.toFixed(1)} s · ${$('waterStyle').selectedOptions[0].textContent}`;
  $('scene').dataset.playbackTime=String(t);$('scene').dataset.interpolation=String(alpha);
  const p=frame.poses.find(p=>p.id===$('ue').value),q=nextFrame?.poses.find(candidate=>candidate.id===p.id);$('scene').dataset.selectedBase=JSON.stringify(p.base.map((v,i)=>v+alpha*((q?.base[i]??v)-v)));
}

async function showFrame(next){
  if(!manifest||!manifest.frames.length)return;if(loading){queuedFrame=next;return;}loading=true;const token=generation;const frameFolder=folder;
  try{
    next=Math.min(manifest.frames.length-1,Math.max(0,next));const entry=manifest.frames[next];
    const f=await frameData(next,frameFolder,token);if(token!==generation)return;
    const future=next+1<manifest.frames.length?await frameData(next+1,frameFolder,token):f;if(token!==generation)return;const [z,zNext]=await Promise.all([heights(frameFolder+f.height_file),heights(frameFolder+future.height_file)]);if(token!==generation)return;nextFrame=future;
    if(z.length!==geometry.attributes.position.count)throw Error('Sea geometry dimensions do not match traced grid');
    frameCache.set(next,f);if(frameCache.size>12)frameCache.delete(frameCache.keys().next().value);
    frame=f;index=next;$('time').value=next;
    const v=geometry.attributes.position.array;for(let i=0;i<z.length;i++)v[3*i+2]=z[i];geometry.attributes.position.needsUpdate=true;geometry.attributes.nextHeight.array.set(zNext);geometry.attributes.nextHeight.needsUpdate=true;seaBlend.value=0;
    for(const [name,path,data] of [['surfaceSlope',f.height_file,z],['nextSlope',future.height_file,zNext]]){
      if(!slopeCache.has(path))slopeCache.set(path,heightSlopes(data,manifest.grid.x,manifest.grid.y));
      geometry.attributes[name].array.set(slopeCache.get(path));geometry.attributes[name].needsUpdate=true;
    }
    while(slopeCache.size>3)slopeCache.delete(slopeCache.keys().next().value);
    $('scene').dataset.vertexCount=String(z.length);$('scene').dataset.heightSamples=JSON.stringify([0,100,10000,300000,676850].filter(i=>i<z.length).map(i=>[i,v[3*i+2]]));
    clear(objects);dynamicObjects=[];
    for(const body of frame.bodies){const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(body.vertices.flat(),3));g.setIndex(body.faces.flat());g.computeVertexNormals();const ci=manifest.cell_ids.indexOf(body.id);const material=new THREE.MeshStandardMaterial({color:body.id==='land'?0x897b62:ci>=0?colors[ci]:0xb5c9d2,roughness:.8,flatShading:true});const mesh=new THREE.Mesh(g,material);objects.add(mesh);registerObject(mesh,body.id);}
    for(const p of frame.poses){const ci=manifest.cell_ids.indexOf(p.id);const color=ci>=0?colors[ci]:0xd8edf4;const line=new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(...p.base),new THREE.Vector3(...p.antenna)]),new THREE.LineBasicMaterial({color}));objects.add(line);registerObject(line,p.id);const dot=new THREE.Mesh(new THREE.SphereGeometry(p.kind==='buoy'?.5:1,8,6),new THREE.MeshBasicMaterial({color}));dot.position.set(...p.antenna);objects.add(dot);registerObject(dot,p.id);}
    $('clock').textContent=`${frame.time_s.toFixed(1)} s · ${index+1}/${manifest.frames.length}`;
    interpolateGeometry(0);drawPaths();drawCharts();$('error').textContent='';
  }catch(e){if(token===generation)fail(e);}finally{if(token===generation){loading=false;const pending=queuedFrame;queuedFrame=null;if(pending!==null&&pending!==index)showFrame(pending);}}
}
function drawPaths(){
  if(!frame)return;
  clear(rays);
  const u=manifest.ue_ids.indexOf($('ue').value),all=$('pathScope').value==='all';
  const receivers=all?manifest.ue_ids.map((_,i)=>i):[u],algorithm=hopping?.algorithms[$('algorithm').value];
  const serving=hopping?.serving_cell_index[u],channels=algorithm?.channels[index];
  let count=0,drawn=0,maxError=0;const cellCounts=[],linkCounts=[];
  $('oceanReceiver').textContent=all?`Radio paths · all ${manifest.ue_ids.length} UEs`:'Radio paths to '+nodeName($('ue').value);
  const options=[new Option(all?'All paths across all UEs':'All returned paths','all')];
  if(!all)for(let c=0;c<manifest.cell_ids.length;c++)frame.paths[channels?channels[c]:1][c][u].forEach((p,j)=>options.push(new Option(`${manifest.cell_ids[c]} · ${j+1} · ${p.vertices.length?`${p.vertices.length} interactions`:'direct'}`,`${c}:${j}`)));
  const selected=$('path').value;$('path').replaceChildren(...options);$('path').value=options.some(o=>o.value===selected)?selected:'all';$('path').disabled=all;
  for(let c=0;c<manifest.cell_ids.length;c++){
    const channel=channels?channels[c]:1,tx=frame.poses.find(p=>p.id===manifest.cell_ids[c]).antenna;
    const segments=[],markers=[];let cellCount=0;
    for(const receiver of receivers){
      const paths=frame.paths[channel][c][receiver],rx=frame.poses.find(p=>p.id===manifest.ue_ids[receiver]).antenna;
      let re=0,im=0,amplitude=0;
      linkCounts.push({cell:manifest.cell_ids[c],ue:manifest.ue_ids[receiver],count:paths.length});
      for(const [j,p] of paths.entries()){
        count++;cellCount++;re+=p.coefficient_real;im+=p.coefficient_imag;amplitude+=Math.hypot(p.coefficient_real,p.coefficient_imag);
        if($('path').value!=='all'&&$('path').value!==`${c}:${j}`)continue;
        drawn++;
        const points=[tx,...p.vertices,rx].map(p=>new THREE.Vector3(...p));for(let j=1;j<points.length;j++)segments.push(points[j-1],points[j]);markers.push(...p.vertices);
      }
      const error=Math.abs(re*re+im*im-frame.path_gain[channel][c][receiver]);if(amplitude)maxError=Math.max(maxError,error/(amplitude*amplitude));
    }
    cellCounts.push(cellCount);
    if(segments.length)rays.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(segments),new THREE.LineBasicMaterial({color:colors[c],transparent:true,opacity:all?.65:c===serving?1:.45})));
    if(markers.length){const dots=new THREE.InstancedMesh(new THREE.SphereGeometry(.4,6,4),new THREE.MeshBasicMaterial({color:colors[c]}),markers.length);markers.forEach((v,j)=>dots.setMatrixAt(j,new THREE.Matrix4().makeTranslation(...v)));dots.instanceMatrix.needsUpdate=true;rays.add(dots);}
  }
  $('scene').dataset.pathScope=all?'all':'selected';$('scene').dataset.drawnPathCount=String(drawn);$('scene').dataset.linkCounts=JSON.stringify(linkCounts);
  const value=algorithm?.sinr_db[index]?.[u];$('readout').innerHTML='';
  const missing=linkCounts.filter(link=>link.count===0);
  const metrics=[[`SINR · ${nodeName($('ue').value)}`,hopping?(value===null?'No signal':`${value.toFixed(2)} dB`):'Pending evaluation'],['Serving cell',serving===undefined?'Pending':serving<0?'Unserved':manifest.cell_ids[serving]],['Sionna paths · '+(all?'all UEs':'selected UE'),count?String(count):'No path'],['Links with paths',`${linkCounts.length-missing.length}/${linkCounts.length}`],['Export check',maxError<1e-5?'Pass':`Mismatch ${maxError}`]];
  for(const [label,text] of metrics){const div=document.createElement('div');const small=document.createElement('small');small.textContent=label;const v=document.createElement('div');v.className='value';v.textContent=text;div.append(small,v);$('readout').append(div);}
  $('legend').innerHTML='';manifest.cell_ids.forEach((name,c)=>{const e=document.createElement('span');e.style.color=cssColors[c];const n=cellCounts[c];e.textContent=`● ${name} · channel ${channels?channels[c]+1:'2 (preview)'} · ${n?n+' paths':'no path'}`;$('legend').append(e);});
  if(missing.length){const e=document.createElement('span');e.textContent='No path: '+missing.map(link=>`${nodeName(link.cell)} → ${nodeName(link.ue)}`).join('; ');$('legend').append(e);}
}

function canvas(id){const c=$(id),r=c.getBoundingClientRect(),d=devicePixelRatio;c.width=Math.round(r.width*d);c.height=Math.round(r.height*d);const ctx=c.getContext('2d');ctx.setTransform(d,0,0,d,0,0);return{ctx,w:r.width,h:r.height};}
function drawCharts(){
  const {ctx,w,h}=canvas('sinr');ctx.fillStyle='#a6bac8';ctx.font='12px system-ui';
  if(!hopping||!manifest){ctx.fillText('SINR comparison appears after channel computation.',20,30);return;}
  const u=manifest.ue_ids.indexOf($('ue').value),names=['shared_fixed','optimized_fixed','adaptive','adaptive_delayed'];const palette=['#ffc875','#9cafff','#55d5cf','#f396cb'];
  const values=names.flatMap(n=>hopping.algorithms[n].sinr_db.map(row=>row[u])).filter(v=>v!==null&&Number.isFinite(v));
  const lo=Math.floor(Math.min(-5,...values)/10)*10,hi=Math.ceil(Math.max(5,...values)/10)*10;
  for(let v=lo;v<=hi;v+=10){const y=h-35-(v-lo)/(hi-lo)*(h-65);ctx.strokeStyle='#30495d';ctx.beginPath();ctx.moveTo(40,y);ctx.lineTo(w-10,y);ctx.stroke();ctx.fillText(`${v}`,4,y+4);}
  names.forEach((name,j)=>{ctx.strokeStyle=palette[j];ctx.beginPath();let open=false;const rows=hopping.algorithms[name].sinr_db;rows.forEach((row,i)=>{const v=row[u];if(v===null){open=false;return;}const x=40+i/Math.max(1,rows.length-1)*(w-50),y=h-35-(v-lo)/(hi-lo)*(h-65);open?ctx.lineTo(x,y):ctx.moveTo(x,y);open=true;});ctx.stroke();ctx.fillStyle=palette[j];ctx.fillText(['Shared','Fixed','Hopping','Delayed'][j],40+j*(w-50)/4,15);});
  ctx.fillStyle='#a6bac8';ctx.fillText('0 s',40,h-10);ctx.fillText(`${manifest.parameters.duration_s} s`,w-45,h-10);
  ctx.strokeStyle='#ffffff';const x=40+index/Math.max(1,manifest.frames.length-1)*(w-50);ctx.beginPath();ctx.moveTo(x,25);ctx.lineTo(x,h-35);ctx.stroke();drawMap();
}
function drawMap(){const {ctx,w,h}=canvas('coverage');if(!mapData){ctx.fillStyle='#a6bac8';ctx.fillText('Coverage maps appear after channel computation.',20,30);return;}
  const cell=Math.max(0,hopping?.serving_cell_index[manifest.ue_ids.indexOf($('ue').value)]??0);const grid=mapData.gain[cell],ny=grid.length,nx=grid[0].length;
  for(let y=0;y<ny;y++)for(let x=0;x<nx;x++){const value=grid[y][x],db=value>0?10*Math.log10(value):null;ctx.fillStyle=db===null?'#091016':`hsl(${230-190*Math.max(0,Math.min(1,(db+150)/90))} 65% 48%)`;ctx.fillRect(35+x*(w-45)/nx,10+(ny-1-y)*(h-40)/ny,(w-45)/nx+1,(h-40)/ny+1);}
  ctx.fillStyle='#e7f0f5';ctx.fillText('0',35,h-8);ctx.fillText('5 km',w-40,h-8);$('mapCaption').textContent=`${manifest.cell_ids[cell]} · height ${mapData.height_m} m · time ${mapData.time_s.toFixed(1)} s · blue −150 to red −60 dB. Black: zero sampled power. These maps do not include path-phase cancellation.`;
}
async function loadMap(){if(!manifest.maps.length)return;mapData=await json(folder+manifest.maps[+$('map').value].file);drawMap();}
function updateWaterCaption(){
  const style=$('waterStyle').value;
  const surface=manifest?.parameters.sea_kind==='waves'?'Directional wave mesh':'Flat reflecting surface';
  const cinematic=style==='daylight'||style==='sunset';
  $('oceanNote').textContent=cinematic?`${surface} · added display effects`:surface;
  $('waterCaption').textContent=cinematic
    ?`${surface} used by Sionna. Ripple lighting, foam colour and distant ocean are display effects.`
    :`${surface} used by Sionna.${style==='mesh'?' Traced triangle layout.':''}`;
}
async function loadRun(name){
  const token=++generation;loading=false;queuedFrame=null;following=false;followPosition=null;nextFrame=null;playing=false;$('play').textContent='Play';hopping=null;mapData=null;frame=null;frameCache.clear();heightCache.clear();slopeCache.clear();index=0;
  folder=`../results/network/${encodeURIComponent(name)}/`;const loaded=await json(folder+'viz.json');if(token!==generation)return;manifest=loaded;
  if(manifest.schema!=='maritime-network-v1')throw Error('Unsupported network data schema');
  makeGrid(manifest.grid);ocean.uniforms.seaBounds.value.set(manifest.grid.x[0],manifest.grid.x.at(-1),manifest.grid.y[0],manifest.grid.y.at(-1));$('ue').replaceChildren(...manifest.ue_ids.map(id=>new Option(nodeName(id),id)));$('ue').value=manifest.ue_ids.find(id=>id.startsWith('ue_ship_'))||manifest.ue_ids[0];
  const cameraIds=[...manifest.ue_ids,...manifest.cell_ids];for(const select of [$('cameraNode'),$('oceanCameraNode')]){select.replaceChildren(...cameraIds.map(id=>new Option(nodeName(id),id)));select.value=$('ue').value;}
  const {sea_kind,wave_motion}=manifest.parameters;
  const waveCheck=manifest.physical_wave_results_validated===true
    ?'':' Wave-surface reflection accuracy remains unresolved.';
  $('warning').textContent=sea_kind==='waves'
    ?`Directional wave run with wave-driven vessel motion.${waveCheck}`
    :wave_motion?'Control with wave-driven vessel motion and a flat reflecting surface.'
    :'Flat reflecting surface. See the run settings for vessel motion.';
  $('warning').classList.remove('ok');
  updateWaterCaption();
  $('limitations').replaceChildren(...manifest.limitations.map(text=>{const li=document.createElement('li');li.textContent=text;return li;}));
  $('parameters').textContent=JSON.stringify(manifest.parameters,null,2);updateManifestUI();whole();await showFrame(0);if(token!==generation)return;if($('pathScope').value==='all')whole();else close();await refreshResults();if(token!==generation)return;
  if(new URLSearchParams(location.search).get('paused')!=='1'){playing=true;clockStart=performance.now();timeStart=0;$('play').textContent='Pause';}
  history.replaceState(null,'','?run='+encodeURIComponent(name));
}
function updateManifestUI(){$('time').max=Math.max(0,manifest.frames.length-1);$('status').textContent=`${manifest.name} · ${manifest.status} · ${manifest.frames.length} computed snapshots · ${manifest.parameters.frequency_hz[1]/1e6} MHz`;$('map').replaceChildren(...manifest.maps.map((m,i)=>new Option(`${m.height_m} m · ${m.time_s.toFixed(1)} s`,i)));}
async function refreshResults(){if(manifest.hopping&&!hopping){hopping=await json(folder+manifest.hopping);drawPaths();drawCharts();}if(manifest.maps.length&&!mapData)await loadMap();}
$('run').onchange=()=>loadRun($('run').value).catch(fail);$('ue').onchange=()=>{drawPaths();drawCharts();};$('pathScope').onchange=()=>{$('path').value='all';drawPaths();};$('cameraNode').onchange=()=>selectCamera($('cameraNode').value);$('oceanCameraNode').onchange=()=>selectCamera($('oceanCameraNode').value);$('algorithm').onchange=drawPaths;$('path').onchange=drawPaths;$('path').onfocus=()=>{playing=false;$('play').textContent='Play';};
$('height').oninput=()=>{world.scale.z=+$('height').value;$('heightValue').textContent=$('height').value+'×';};world.scale.z=8;
$('waterStyle').onchange=()=>{const style=$('waterStyle').value;ocean.setStyle(style);$('scene').dataset.waterStyle=style;$('oceanClock').textContent=`${ocean.uniforms.oceanTime.value.toFixed(1)} s · ${$('waterStyle').selectedOptions[0].textContent}`;updateWaterCaption();};
$('waterStyle').onchange();
$('renderQuality').onchange=()=>{renderer.setPixelRatio(Math.min(devicePixelRatio,+$('renderQuality').value));};
$('oceanPlay').onclick=()=>$('play').click();
$('oceanView').onclick=()=>document.body.classList.add('immersive');
$('exitOcean').onclick=()=>document.body.classList.remove('immersive');
document.addEventListener('keydown',e=>{if(e.key==='Escape')document.body.classList.remove('immersive');});
$('showPaths').onchange=()=>{rays.visible=$('showPaths').checked;$('oceanPaths').textContent=rays.visible?'Hide radio paths':'Show radio paths';$('oceanPaths').setAttribute('aria-pressed',String(rays.visible));};
$('oceanPaths').onclick=()=>{$('showPaths').checked=!$('showPaths').checked;$('showPaths').onchange();};
$('showPaths').onchange();
$('whole').onclick=whole;$('close').onclick=close;$('map').onchange=()=>loadMap().catch(fail);
$('time').oninput=()=>{playing=false;$('play').textContent='Play';showFrame(+$('time').value);};
$('exact').onchange=()=>interpolateGeometry(0);
$('play').onclick=()=>{playing=!playing;clockStart=performance.now();timeStart=frame?.time_s||0;$('play').textContent=playing?'Pause':'Play';};
function animate(now){requestAnimationFrame(animate);if($('oceanPlay').textContent!==$('play').textContent)$('oceanPlay').textContent=$('play').textContent;if(previousFrameTime!==null){frameIntervals.push(now-previousFrameTime);if(frameIntervals.length>300)frameIntervals.shift();}previousFrameTime=now;if(frameIntervals.length===300)$('scene').dataset.medianFrameMs=String([...frameIntervals].sort((a,b)=>a-b)[150]);if(playing&&manifest?.frames.length){const last=manifest.frames.at(-1).time_s+.1;const t=(timeStart+(now-clockStart)/1000*+$('speed').value)%last;const next=Math.min(manifest.frames.length-1,Math.floor(t/.1));if(next!==index&&!loading)showFrame(next);interpolateGeometry((t-(frame?.time_s||0))/.1);}controls.update();$('scene').dataset.cameraNode=$('cameraNode').value;$('scene').dataset.cameraTarget=JSON.stringify(controls.target.toArray());if(frame)$('scene').dataset.cameraNodePosition=JSON.stringify(antennaPoint($('cameraNode').value,seaBlend.value).toArray());$('scene').dataset.following=String(following);ocean.uniforms.heightScale.value=world.scale.z;ocean.reflect(renderer,scene,camera,seaMesh,rays);renderer.render(scene,camera);}requestAnimationFrame(animate);
async function poll(){try{if(manifest?.status==='running'){manifest=await json(folder+'viz.json');updateManifestUI();await refreshResults();}}catch(e){fail(e);}finally{setTimeout(poll,2000);}}
try{const catalog=await json('../results/network/catalog.json');$('run').replaceChildren(...catalog.runs.map(name=>new Option(name,name)));const requested=new URLSearchParams(location.search).get('run');const name=requested||catalog.default||catalog.runs[0];if(!catalog.runs.includes(name))throw Error('Requested run is not in the experiment catalog');$('run').value=name;await loadRun(name);poll();}catch(e){fail(e);}
