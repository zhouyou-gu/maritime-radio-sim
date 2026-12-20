import * as THREE from './vendor/three.module.min.js';

// Game-style optical detail is deliberately separate from the recorded radio mesh.
// References: Three.js Water and GPU Gems chapter 1.
const lightingGLSL = `
uniform float sunset;
uniform float visualDetail;
uniform float oceanTime;
uniform vec3 sunDirection;
float hash21(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}
float noise2(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.0-2.0*f);
  return mix(mix(hash21(i),hash21(i+vec2(1,0)),f.x),mix(hash21(i+vec2(0,1)),hash21(i+vec2(1,1)),f.x),f.y);}
vec3 environmentColour(vec3 direction) {
  float up=pow(clamp(direction.z,0.0,1.0),0.55);
  vec3 horizon=mix(vec3(0.49,0.67,0.78),vec3(0.85,0.37,0.17),sunset);
  vec3 zenith=mix(vec3(0.025,0.14,0.34),vec3(0.045,0.065,0.17),sunset);
  vec3 colour=mix(horizon,zenith,up);
  float alignment=max(dot(direction,sunDirection),0.0);
  colour+=mix(vec3(1.0,0.83,0.57),vec3(1.0,0.35,0.08),sunset)*pow(alignment,24.0)*0.35;
  return colour;
}`;

export function makeOcean(blend) {
  const reflectionTarget=new THREE.WebGLRenderTarget(1024,512,{depthBuffer:true});
  const reflectionCamera=new THREE.PerspectiveCamera();
  const reflectionMatrix=new THREE.Matrix4();
  const clearColour=new THREE.Color();
  const uniforms = {
    reflectionMap:{value:reflectionTarget.texture},reflectionMatrix:{value:reflectionMatrix},
    seaBlend: blend, sunset: {value: 0}, heightScale: {value: 1},
    colourMode: {value: 0}, visualDetail:{value:1}, oceanTime:{value:0},
    seaBounds:{value:new THREE.Vector4(0,5400,-1000,1000)}, backdrop:{value:0}, sunDirection: {value: new THREE.Vector3(-.48,.66,.48).normalize()}
  };
  const material = new THREE.ShaderMaterial({
    name: 'Recorded sea with optical lighting', uniforms, side: THREE.DoubleSide,
    vertexShader: `
      attribute float nextHeight;
      attribute vec2 surfaceSlope;
      attribute vec2 nextSlope;
      uniform float seaBlend;
      uniform float heightScale;
      varying vec3 surfacePosition;
      varying vec3 surfaceNormal;
      varying float seaHeight;
      uniform mat4 reflectionMatrix;
      varying vec4 reflectionPoint;
      void main() {
        vec3 p = position;
        p.z = mix(position.z,nextHeight,seaBlend);
        vec2 slope = mix(surfaceSlope,nextSlope,seaBlend);
        surfaceNormal = normalize(vec3(-slope*heightScale,1.0));
        seaHeight = p.z;
        surfacePosition = (modelMatrix*vec4(p,1.0)).xyz;
        reflectionPoint=reflectionMatrix*vec4(surfacePosition,1.0);
        gl_Position = projectionMatrix*viewMatrix*vec4(surfacePosition,1.0);
      }`,
    fragmentShader: `
      uniform float colourMode;
      uniform float backdrop;
      uniform sampler2D reflectionMap;
      varying vec4 reflectionPoint;
      uniform vec4 seaBounds;
      varying vec3 surfacePosition;
      varying vec3 surfaceNormal;
      varying float seaHeight;
      ${lightingGLSL}
      vec2 rippleSlope(vec2 p,float distanceToEye) {
        vec2 slope=vec2(0.0);float wavelength=18.0,amplitude=0.085;
        for(int i=0;i<8;i++) {
          float angle=0.75+sin(float(i)*2.39)*1.25;
          vec2 d=vec2(cos(angle),sin(angle));
          float k=6.2831853/wavelength;
          float phase=dot(d,p)*k-oceanTime*sqrt(9.81*k)+float(i)*1.7;
          phase+=5.0*noise2(p*k*0.22+vec2(float(i)*7.31,oceanTime*0.035));
          float fade=1.0-smoothstep(wavelength*35.0,wavelength*100.0,distanceToEye);
          slope+=d*cos(phase)*amplitude*fade;
          wavelength*=0.57;amplitude*=0.87;
        }
        return slope;
      }
      void main() {
        if(backdrop>0.5 && (surfacePosition.x<seaBounds.x ||
          (surfacePosition.x<=seaBounds.y && surfacePosition.y>=seaBounds.z && surfacePosition.y<=seaBounds.w)))discard;
        float distanceToEye=length(cameraPosition-surfacePosition);
        vec3 n = normalize(surfaceNormal);
        if(visualDetail>0.5 && colourMode<0.5){
          vec2 slope=-n.xy/max(n.z,0.01)+rippleSlope(surfacePosition.xy,distanceToEye);
          n=normalize(vec3(-slope,1.0));
        }
        vec3 view = normalize(cameraPosition-surfacePosition);
        float facing = max(dot(n,view),0.0);
        vec3 reflected = reflect(-view,n);
        float fresnel = 0.02+0.98*pow(1.0-facing,5.0);
        float sunlight = max(dot(n,sunDirection),0.0);
        vec3 deep = mix(vec3(0.003,0.034,0.055),vec3(0.006,0.018,0.035),sunset);
        vec3 water = deep*(0.7+0.7*sunlight)+vec3(0.004,0.012,0.010)*clamp(seaHeight+0.5,0.0,1.0);
        vec3 environment=environmentColour(reflected);
        if(visualDetail>0.5){
          vec2 uv=reflectionPoint.xy/reflectionPoint.w+n.xy*0.012;
          if(reflectionPoint.w>0.0 && all(greaterThan(uv,vec2(0.0))) && all(lessThan(uv,vec2(1.0)))){
            vec4 objectReflection=texture2D(reflectionMap,uv);
            environment=mix(environment,objectReflection.rgb,objectReflection.a);
          }
        }
        vec3 colour = mix(water,environment,fresnel);
        float alignment=max(dot(reflected,sunDirection),0.0);
        float shine=pow(alignment,900.0)*14.0+pow(alignment,65.0)*0.2;
        colour+=mix(vec3(1.0,0.92,0.76),vec3(1.0,0.48,0.19),sunset)*shine*fresnel;
        if(visualDetail>0.5 && colourMode<0.5){
          // Artistic crest light and sparse foam colour, not a breaking-wave model.
          float crest=smoothstep(0.12,0.65,seaHeight);
          colour+=vec3(0.005,0.11,0.085)*crest*pow(1.0-facing,2.0)*(1.0-sunset*0.7);
          float foam=crest*smoothstep(0.66,0.82,noise2(surfacePosition.xy*0.9+oceanTime*0.12));
          colour=mix(colour,vec3(0.65,0.77,0.77),foam*0.28);
          float haze=1.0-exp(-distanceToEye*0.00016);
          colour=mix(colour,environmentColour(normalize(vec3(-view.xy,0.035))),haze);
        }
        if(colourMode>0.5) {
          float h = clamp(0.5+0.6*seaHeight,0.0,1.0);
          colour = mix(vec3(0.025,0.15,0.20),vec3(0.15,0.48,0.57),h)*(0.65+0.35*sunlight);
        }
        gl_FragColor = vec4(colour,1.0);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`
  });
  // Scenery outside the finite study patch. Never part of the Sionna world.
  const backdropUniforms={...uniforms,backdrop:{value:1}};
  const backdropMaterial=new THREE.ShaderMaterial({uniforms:backdropUniforms,vertexShader:material.vertexShader,fragmentShader:material.fragmentShader,side:THREE.DoubleSide});
  const g=new THREE.PlaneGeometry(50000,50000);
  const count=g.attributes.position.count;
  g.setAttribute('nextHeight',new THREE.BufferAttribute(new Float32Array(count),1));
  g.setAttribute('surfaceSlope',new THREE.BufferAttribute(new Float32Array(count*2),2));
  g.setAttribute('nextSlope',new THREE.BufferAttribute(new Float32Array(count*2),2));
  const horizon=new THREE.Mesh(g,backdropMaterial);horizon.position.set(2500,0,0);
  return {material,horizon,uniforms,reflect(renderer,scene,camera,seaMesh,rays){
    if(uniforms.visualDetail.value<0.5 || !seaMesh || camera.position.z<=0)return;
    camera.updateMatrixWorld();
    reflectionCamera.position.copy(camera.position);reflectionCamera.position.z*=-1;
    const direction=camera.getWorldDirection(new THREE.Vector3());direction.z*=-1;
    reflectionCamera.up.copy(camera.up);reflectionCamera.up.z*=-1;
    reflectionCamera.lookAt(reflectionCamera.position.clone().add(direction));
    reflectionCamera.projectionMatrix.copy(camera.projectionMatrix);reflectionCamera.updateMatrixWorld();
    reflectionMatrix.set(.5,0,0,.5,0,.5,0,.5,0,0,.5,.5,0,0,0,1)
      .multiply(reflectionCamera.projectionMatrix).multiply(reflectionCamera.matrixWorldInverse);
    const hidden=[seaMesh,horizon,rays],visibility=hidden.map(o=>o.visible);
    const background=scene.background,target=renderer.getRenderTarget(),clip=renderer.clippingPlanes;
    const alpha=renderer.getClearAlpha();renderer.getClearColor(clearColour);
    hidden.forEach(o=>o.visible=false);scene.background=null;
    renderer.clippingPlanes=[new THREE.Plane(new THREE.Vector3(0,0,1),0)];
    renderer.setClearColor(0,0);renderer.setRenderTarget(reflectionTarget);renderer.clear();
    renderer.render(scene,reflectionCamera);
    renderer.setRenderTarget(target);renderer.setClearColor(clearColour,alpha);renderer.clippingPlanes=clip;
    scene.background=background;hidden.forEach((o,i)=>o.visible=visibility[i]);
  },setStyle(style){
    uniforms.sunset.value=style==='sunset'?1:0;
    uniforms.colourMode.value=['height','mesh'].includes(style)?1:0;
    material.wireframe=style==='mesh';
    uniforms.visualDetail.value=['daylight','sunset'].includes(style)?1:0;
    horizon.visible=uniforms.visualDetail.value===1;
    uniforms.sunDirection.value.set(-.48,.66,style==='sunset'?.24:.48).normalize();
  }};
}

export function heightSlopes(z,x,y) {
  const nx=x.length,ny=y.length,slope=new Float32Array(z.length*2);
  for(let row=0;row<ny;row++)for(let col=0;col<nx;col++){
    const left=Math.max(0,col-1),right=Math.min(nx-1,col+1);
    const down=Math.max(0,row-1),up=Math.min(ny-1,row+1),i=row*nx+col;
    slope[2*i]=(z[row*nx+right]-z[row*nx+left])/(x[right]-x[left]);
    slope[2*i+1]=(z[up*nx+col]-z[down*nx+col])/(y[up]-y[down]);
  }
  return slope;
}
