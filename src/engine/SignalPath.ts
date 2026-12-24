import * as THREE from 'three';
import type { Operation } from '../data/journey';
import { DFLASH_TARGET_LAYER_IDS } from '../data/architecture';

type Point = [number,number,number];
const at = (x:number,y=0,z=0):Point => [x,y,z];
export const layerX = (i:number) => (Math.floor(i/4)-6)*1.09 + (i%4-1.5)*.22;
const rust='#b3401c', blue='#205d79', green='#216a52', plum='#85344e';
const channels = [1.65,.48,-.22,-1.52];
interface Route { points:Point[]; color:string; start:number; end:number; }
function paths(op:Operation): Route[] {
  const run = (points:Point[],color=rust,start=0,end=1) => ({points,color,start,end});
  const first = layerX(0), last = layerX(51);
  const a=at(-7.8), b=at(-2.35,.12), c=at(0), d=at(5.7), out=at(7.85);
  switch(op) {
    case 'embed': return [run([at(-11.4),at(-9.1)],blue,0,.4),
      ...[-1,0,1].map(i=>run([at(-9.1),at(-8.25,i*.68),at(first,i*.72)],blue,.4))];
    case 'local': return [run([at(-7.6,1),at(2,1)],blue),
      ...[0,1,2].flatMap(i=>Array.from({length:4},(_,j)=>{
        const x=i*4-6;
        return run([at(4.5+j,-3.15),at(4+j,-2.35),at(x+.45*j,-1.65),at(x,1)],blue,i/3,(i+1)/3);
      }))];
    case 'global': return [run([at(2,1),at(6,1)]),
      ...Array.from({length:16},(_,i)=>run([at(i-7.5,-3.15),at(i-7.3,-2.65),at(4+i*.16,-1.5),at(6,1)]))];
    case 'stack': return [run([at(layerX(3)),at(last)]),
      ...Array.from({length:12},(_,i)=>run([at(layerX(i*4+3),2.13),at(layerX(i*4+3)+.55,2.75),at(layerX(i*4+7),2.13)],rust,i/12,(i+1)/12))];
    case 'scores': return [-1.6,-.8,0,.8,1.6].map(y=>run([at(last),at(8.15,y*.57),at(9.2,y)]));
    case 'readout': return [0,-1.65,-.8,.8,1.65].map(y=>run([at(9.2,y),at(10.3,y*.62),at(11.4)]));
    case 'norm': return [run([at(-9),a],blue)];
    case 'qkv': return channels.map((y,i)=>run([a,at(-6.6,y*.5),at(-5,y)],i===3?plum:blue));
    case 'mix': return channels.map((y,i)=>run([at(-5,y),at(-3.7,y*.71),b],i===3?plum:blue));
    case 'add': return [run([b,c]),run([a,at(-6.6,2.9),at(-1.3,2.9),c],blue)];
    case 'expand': return [1.2,-1.2].map(y=>run([c,at(1.5,y*.7),at(2.95,y)],plum));
    case 'contract': return [1.2,-1.2].map(y=>run([at(2.95,y),at(4.5,y*.7),d],plum));
    case 'residual': return [run([d,out],green,.55),run([c,at(1.5,-2.9),at(4.5,-2.9),d],blue,0,.55)];
    case 'patch': return [0,-.8,.8].map(y=>run([at(-13.4,4.55+y),at(-11.8,4.25+y*.8)],green));
    case 'encode': return [run([at(-11.8,4.25),at(-9.85,2.85)],green)];
    case 'merge': return [-1,1].flatMap(y=>[-1,1].map(z=>run([at(-9.85,2.85+y*.58,z*.53),at(-9.45,2.25)],green)));
    case 'project': return [run([at(-9.45,2.25),at(-9.15,1.55),at(-9.1),at(first)],green)];
    case 'tap': return DFLASH_TARGET_LAYER_IDS.map((idx,i)=>run([at(layerX(idx),-1.9),at(layerX(idx)-.4,-3.15-i*.12),at(-4.9,-5.25)],plum));
    case 'diffuse': return [0,-1,-.5,.5,1].map(y=>run([at(-4.9,-5.25),at(-2.3,-5.25+y),at(2.9,-5.25+y)],plum));
    case 'select': return [0,-.8,.8].map(y=>run([at(2.9,-5.25+y),at(4.9,-5.25+y),at(7.75,-5.25+y)],plum));
    case 'verify': return [run([at(first),at(last),at(9.2),at(11.4)],green,.25),run([at(7.75,-5.25),at(9.3,-4.75),at(9.2,-1.85)],plum,0,.25)];
  }
}

// Each printed stroke follows a 3D curve. Its moving point and the filled portion
// of the stroke share the same normalized time, including on branches.
export class SignalPath extends THREE.Group {
  private routes: {curve:THREE.CatmullRomCurve3; trail:THREE.Mesh; bead:THREE.Mesh; route:Route}[]=[];
  readonly cursor = new THREE.Vector3();
  private sphere = new THREE.SphereGeometry(.094,16,12);
  private paper = new THREE.MeshBasicMaterial({color:'#fffaf0',transparent:true,depthTest:false,depthWrite:false,opacity:.9});
  private inks = new Map<string,THREE.MeshBasicMaterial>();
  private ink(color:string) {
    if(!this.inks.has(color)) this.inks.set(color,new THREE.MeshBasicMaterial({color,transparent:true,depthTest:false,depthWrite:false}));
    return this.inks.get(color)!;
  }

  draw(op?:Operation) {
    for (const child of this.children) {
      if(child instanceof THREE.Mesh && child.geometry!==this.sphere) child.geometry.dispose();
    }
    this.clear();
    this.routes=[];
    if(!op) return;
    for(const [index,route] of paths(op).entries()) {
      const thin = index>0 && (op==='local'||op==='global');
      const curve=new THREE.CatmullRomCurve3(route.points.map(p=>new THREE.Vector3(...p)));
      const base=new THREE.Mesh(new THREE.TubeGeometry(curve,64,thin?.019:.041,6,false),this.paper);
      const ink=this.ink(route.color);
      const trail=new THREE.Mesh(new THREE.TubeGeometry(curve,64,thin?.011:.024,6,false),ink);
      const bead=new THREE.Mesh(this.sphere,ink);
      if(thin) bead.scale.setScalar(.54);
      base.renderOrder=10;
      trail.renderOrder=11;
      bead.renderOrder=12;
      this.add(base,trail,bead);
      this.routes.push({curve,trail,bead,route});
    }
  }

  update(t:number) {
    let found=false;
    for(const {curve,trail,bead,route} of this.routes) {
      const u=THREE.MathUtils.clamp((t-route.start)/(route.end-route.start),0,1);
      trail.geometry.setDrawRange(0,Math.floor(64*u)*36);
      bead.visible=t>=route.start && t<=route.end;
      curve.getPointAt(u,bead.position);
      if(!found && bead.visible) {
        this.cursor.copy(bead.position);
        found=true;
      }
    }
  }
  dispose(){
    this.draw();
    this.sphere.dispose();
    this.paper.dispose();
    this.inks.forEach(material=>material.dispose());
  }
}
