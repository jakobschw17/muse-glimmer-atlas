import { SignalPath, layerX } from './SignalPath';
import type { Operation } from '../data/journey';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { DFLASH_TARGET_LAYER_IDS, LLM_LAYERS } from '../data/architecture';
import { DFlashCycle, VisionPreset } from '../data/scenarios';
import {
  createCellularSheetMaterial,
  createFiberMaterial,
  createVisionMosaicTexture,
} from './shaders';

export type ViewMode = 'model' | 'layer' | 'dflash' | 'vision' | 'parameters';
export type CameraPreset = 'overview' | 'spine' | 'dflash' | 'vision' | 'top';
export type DFlashPhase = 'auto' | 'tap' | 'diffuse' | 'select' | 'verify';

export interface ScreenLabel {
  id: string;
  text: string;
  badge?: string;
  color: string;
  x: number;
  y: number;
  visible: boolean;
  clickable?: boolean;
  action?:
    | { type: 'layer'; index: number }
    | { type: 'view'; view: ViewMode }
    | { type: 'tensor'; tensorId: string };
}

export interface HoverInfo {
  title: string;
  subtitle: string;
  badge?: string;
  color: string;
  x: number;
  y: number;
}

export interface SceneCallbacks {
  onSelectStage: (stage:number)=>void;
  onSelectLayer: (index: number) => void;
  onSelectView: (view: ViewMode) => void;
  onSelectTensor: (tensorId: string) => void;
  onHoverChange: (info: HoverInfo | null) => void;
  onLabelsUpdate: (labels: ScreenLabel[]) => void;
}

interface InteractiveRecord {
  stage?:number;
  mesh: THREE.Object3D;
  title: string;
  subtitle: string;
  badge?: string;
  color: string;
  action: ScreenLabel['action'];
  material?: THREE.ShaderMaterial;
  layerIndex?: number;
}

interface LabelAnchor {
  id: string;
  text: string;
  badge?: string;
  color: string;
  worldPos: THREE.Vector3;
  views: ViewMode[];
  action?: ScreenLabel['action'];
}

const INK = {
  charcoal: '#28251f',
  terracotta: '#ae4323',
  terracottaDeep: '#863318',
  cobalt: '#315f75',
  cobaltLight: '#7191a0',
  sage: '#306a55',
  sageLight: '#72947a',
  mulberry: '#873e57',
  mulberryLight: '#b87984',
  ochre: '#b57b28',
  plum: '#675182',
  plumLight: '#675182',
  paper: '#faf6ed',
};

export class GlimmerSceneEngine {
  private container: HTMLElement;
  private callbacks: SceneCallbacks;
  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls;

  // Root groups
  private macroGroup = new THREE.Group();
  private spineGroup = new THREE.Group();
  private visionGroup = new THREE.Group();
  private dflashGroup = new THREE.Group();
  private layerAnatomyGroup = new THREE.Group();

  // Tracked shader materials
  private layerMaterials: THREE.ShaderMaterial[] = [];
  private embedMat!: THREE.ShaderMaterial;
  private lmMat!: THREE.ShaderMaterial;
  private visionMaterials: THREE.ShaderMaterial[] = [];
  private dflashMaterials: THREE.ShaderMaterial[] = [];
  private fiberMaterials: {
    mat: THREE.ShaderMaterial;
    domain: 'spine' | 'vision' | 'dflash_tap' | 'dflash_return' | 'global_arc' | 'anatomy';
  }[] = [];
  private anatomyMaterials: THREE.ShaderMaterial[] = [];

  // Dynamic elements
  private visionPlateMat!: THREE.MeshBasicMaterial;
  private visionScanBar!: THREE.Mesh;
  private inputNode!: THREE.Group;
  private outputNode!: THREE.Group;
  private burstWaveGroup = new THREE.Group();
  private burstParticles: THREE.Mesh[] = [];
  private dflashLaneBars: THREE.Mesh[] = [];
  private latticeNodes: THREE.Mesh[] = [];
  private ropeRingGroup = new THREE.Group();
  private nopeHaloGroup = new THREE.Group();
  private anatomyTapOffshoot = new THREE.Group();
  private anatomyContextLeft = new THREE.Group();
  private anatomyContextRight = new THREE.Group();

  // Picking & labels
  private interactives: InteractiveRecord[] = [];
  private anatomyInteractives: InteractiveRecord[] = [];
  private labelAnchors: LabelAnchor[] = [];
  private anatomyAnchors: LabelAnchor[] = [];
  private raycaster = new THREE.Raycaster();
  private pointerNdc = new THREE.Vector2(-99, -99);
  private pointerScreen = { x: 0, y: 0 };
  private hoveredRecord: InteractiveRecord | null = null;
  private pointerDownPos = { x: 0, y: 0 };

  // State
  private viewMode: ViewMode = 'model';
  private activeLayerIndex = 3;
  private playing = true;
  private speed = 1.0;
  private onlyThisLayer = false;
  private quartet = new THREE.Group();
  private quartetLabels: LabelAnchor[] = [];
  private quartetHits: InteractiveRecord[] = [];
  private historyBlocks: THREE.Mesh<THREE.BoxGeometry,THREE.MeshBasicMaterial>[]=[];
  private get closeUp(){
    return this.viewMode==='model' && (this.operation==='local'||this.operation==='global');
  }

  private buildQuartet(){
    this.scene.add(this.quartet);
    this.quartet.visible=false;
    for(let i=0;i<4;i++){
      const x=-6+4*i;
      const color=i===3?INK.terracotta:INK.cobalt;
      const mat=createCellularSheetMaterial({color,cols:18,rows:24,seed:i+1,opacity:.94,bodyFill:.68,isGlobal:i===3});
      const edge=new THREE.MeshBasicMaterial({color,transparent:true,opacity:.49});
      const geo=new THREE.BoxGeometry(.14,3.55,3.35);
      const sheet=new THREE.Mesh(geo,[mat,mat,edge,edge,edge,edge]);
      sheet.position.set(x,1,0);
      sheet.add(new THREE.LineSegments(new THREE.EdgesGeometry(geo),new THREE.LineBasicMaterial({color})));
      this.quartet.add(sheet);
      const action={type:'layer' as const,index:i};
      const title=i===3?'Global':'Local';
      this.quartetLabels.push({id:'close_'+i,text:'L0'+(i+1),badge:title,color,worldPos:new THREE.Vector3(x,3.58,0),views:['model'],action});
      this.quartetHits.push({mesh:sheet,action,title:title+' attention',subtitle:'Open layer '+(i+1)+' to see its seven operations.',color,layerIndex:i,material:mat});
    }
    const strands:THREE.Vector3[]=[];
    for(let j=0;j<24;j++){
      const y=1+1.25*Math.sin(j*2.7), z=1.28*Math.cos(j*1.73);
      for(let i=0;i<3;i++){
        const x=-6+4*i;
        const line=new THREE.CubicBezierCurve3(new THREE.Vector3(x,y,z),new THREE.Vector3(x+1.8,y,z),
          new THREE.Vector3(x+2.2,2-y,-z),new THREE.Vector3(x+4,2-y,-z));
        const points=line.getPoints(24);
        for(let n=0;n<24;n++) strands.push(points[n],points[n+1]);
      }
    }
    this.quartet.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(strands),
      new THREE.LineBasicMaterial({color:INK.cobalt,transparent:true,opacity:.19})));
    for(let i=0;i<16;i++){
      const geo=new THREE.BoxGeometry(.86,.43,1.43);
      const block=new THREE.Mesh(geo,new THREE.MeshBasicMaterial({transparent:true,opacity:.76}));
      block.position.set(i-7.5,-3.4,0);
      block.add(new THREE.LineSegments(new THREE.EdgesGeometry(geo),new THREE.LineBasicMaterial({color:'#695f50',transparent:true,opacity:.46})));
      this.historyBlocks.push(block);
      this.quartet.add(block);
    }
    this.quartetLabels.push(
      {id:'older',text:'Earlier 6,144',color:INK.charcoal,worldPos:new THREE.Vector3(-3,-4.24,0),views:['model']},
      {id:'recent',text:'Latest 2,048',color:INK.cobalt,worldPos:new THREE.Vector3(5.8,-4.24,0),views:['model']});
  }

  private syncQuartet(){
    this.quartet.visible=this.closeUp;
    this.macroGroup.visible=this.viewMode!=='layer'&&!this.closeUp;
    if(!this.closeUp) return;
    const full=this.operation==='global';
    this.historyBlocks.forEach((block,i)=>block.material.color.set(full?'#da8760':i>=12?'#54859e':'#e5e0d4'));
    for (const label of this.quartetLabels.slice(-2))
      label.color=full?INK.terracotta:label.id==='older'?'#ada496':INK.cobalt;
  }

  private signal = new SignalPath();
  private operation?: Operation;
  private progress = 0;
  private marker?: HTMLElement;
  private projectedPoint = new THREE.Vector3();

  public setOperation(op?:Operation, marker?:HTMLElement) {
    const wasClose=this.closeUp;
    this.operation=op;
    this.labelSignature='invalidate';
    if(this.hoveredRecord?.material) this.hoveredRecord.material.uniforms.uHover.value=0;
    this.hoveredRecord=null;
    this.callbacks.onHoverChange(null);
    this.syncQuartet();
    if(wasClose!==this.closeUp) this.resetView();
    this.marker=marker;
    this.signal.draw(op);
  }
  public seek(progress:number) {
    this.progress=progress;
  }

  private focused = false;
  private emphasis = '';
  public emphasize(letter: string) {
    this.emphasis = letter;
  }
  private preset: CameraPreset = 'overview';
  private inspectorRightInset = window.innerWidth < 1000 ? 0 : 360;
  private showVisionFlow = true;
  private dflashPhase: DFlashPhase = 'auto';
  private reduceMotion = false;
  private activeTokenText = 'def';
  private nextTokenText = 'scale_kv';
  private currentCycle: DFlashCycle | null = null;
  private liveBurstFlash = 0;

  // Camera transitions
  private targetCamPos = new THREE.Vector3(-7.0, 4.9, 34.0);
  private targetLookAt = new THREE.Vector3(-1.3, 0.2, 0);
  private isTransitioning = false;
  private semanticZoomCooldown = 0;

  // Loop
  private rafId = 0;
  private clock = new THREE.Clock();
  private elapsed = 0;
  private labelSignature = "";
  private labelFrameCounter = 0;
  private disposed = false;

  constructor(container: HTMLElement, callbacks: SceneCallbacks) {
    this.container = container;
    this.callbacks = callbacks;

    const width = Math.max(container.clientWidth, 320);
    const height = Math.max(container.clientHeight, 320);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setSize(width, height);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setClearColor(0x000000, 0);
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();

    this.camera = new THREE.PerspectiveCamera(38, width / height, 0.1, 240);
    this.applySafeViewportOffset();

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.maxDistance = 240;
    this.controls.minDistance = 5.0;

    this.controls.addEventListener('start', () => {
      this.isTransitioning = false;
    });

    this.scene.add(this.signal);
    this.scene.add(this.macroGroup);
    this.macroGroup.add(this.spineGroup);
    this.macroGroup.add(this.visionGroup);
    this.macroGroup.add(this.dflashGroup);
    this.scene.add(this.layerAnatomyGroup);

    this.buildMainSpine();
    this.buildQuartet();
    this.buildPlateShadows();
    this.buildVisionWing();
    this.buildDFlashAccelerator();
    this.buildLayerAnatomy();
    this.layerAnatomyGroup.visible = false;

    const { pos, look } = this.computePresetPose('overview');
    this.targetCamPos.copy(pos);
    this.targetLookAt.copy(look);
    this.camera.position.copy(pos);
    this.controls.target.copy(look);
    this.controls.update();

    this.bindEvents();
    this.animate();
  }

  private applySafeViewportOffset() {
    const w = Math.max(320, this.container.clientWidth);
    const h = Math.max(320, this.container.clientHeight);
    const landscapeGuide = !this.focused && h < 550 && w > h && w < 1000;
    const offsetX = landscapeGuide ? w * .15 : this.inspectorRightInset * 0.5;
    const offsetY = this.focused ? 0 : h < 550 ? 34 : h < 800 && w > 850 ? 18 : 6;
    this.camera.setViewOffset(w, h, offsetX, offsetY, w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  public setInspectorInset(px: number, focused: boolean) {
    if (px === this.inspectorRightInset && focused === this.focused) return;
    this.focused = focused;
    this.inspectorRightInset = px;
    this.applySafeViewportOffset();
    const pose = this.computeViewPose(this.viewMode);
    this.targetCamPos.copy(pose.pos);
    this.targetLookAt.copy(pose.look);
    this.isTransitioning = true;
  }

  private computePresetPose(preset: CameraPreset): { pos: THREE.Vector3; look: THREE.Vector3 } {
    const w = this.container.clientWidth - this.inspectorRightInset;
    const h = this.container.clientHeight;
    const fitScale = this.focused
      ? Math.max(.76, h / w * 1.32)
      : Math.max(.85, h / w * 1.26, .64*h / Math.max(200,h - (h<550?190:325)));
    if (preset === 'overview') {
      if (this.container.clientWidth < 700 && h > w) {
        const look = new THREE.Vector3(-2,0,0);
        const scale = Math.max(0.84*h/w,h/Math.max(240,h-(this.focused?0:360)));
        return {pos:new THREE.Vector3(-22,19,16).multiplyScalar(scale).add(look), look};
      }
      const look = new THREE.Vector3(fitScale < .95 ? -3.95 : -3.35,-.3,0);
      return {
        pos: new THREE.Vector3(-12.2, 9.8, 26.8).multiplyScalar(fitScale).add(look),
        look,
      };
    }
    if (preset === 'spine') {
      return {
        pos: new THREE.Vector3(-11, 5, 18).multiplyScalar(fitScale),
        look: new THREE.Vector3(0.0, 0.15, 0),
      };
    }
    if (preset === 'dflash') {
      return {
        pos: new THREE.Vector3(-8, 1, 23).multiplyScalar(Math.max(fitScale*1.06,h/w*1.51)).add(new THREE.Vector3(-.85,-2.62,0)),
        look: new THREE.Vector3(-.85, -2.62, 0),
      };
    }
    if (preset === 'vision') {
      return {
        pos: new THREE.Vector3(-10.6, 3.85, 16.4 * Math.max(1, h/w * .83)),
        look: new THREE.Vector3(w<700 ? -11.3 : -12.15, 2.65, 0),
      };
    }
    return {
      pos: new THREE.Vector3(-1.0, 27.0 * fitScale, 12.8 * fitScale),
      look: new THREE.Vector3(-1.0, -0.4, 0),
    };
  }

  private computeViewPose(mode: ViewMode): { pos: THREE.Vector3; look: THREE.Vector3 } {
    const effAspect = (this.container.clientWidth - this.inspectorRightInset) / this.container.clientHeight;
    const fitScale = Math.max(1.0, 1.48 / effAspect);
    if(this.closeUp) {
      const h=this.container.clientHeight;
      const scale=Math.max(.94,1.31/effAspect, .64*h/Math.max(180,h-320));
      const look=new THREE.Vector3(-.8,-.25,0);
      return {pos:new THREE.Vector3(-10,6.7,21.5).multiplyScalar(scale).add(look), look};
    }
    if (mode === 'layer') {
      // Tighter architectural 3/4 framing so the 7 extruded monoliths fill the plate commandingly!
      return {
        pos: new THREE.Vector3(-10 * fitScale, 5 * fitScale, 20 * fitScale),
        look: new THREE.Vector3(-0.15, 0.0, 0),
      };
    }
    return this.computePresetPose(this.preset);
  }

  // Concentric architectural datum node (replaces flat raw Visio circles!)
  private createDatumNode(color: string, radius = 0.24): THREE.Group {
    const g = new THREE.Group();
    // Crisp dark center pin
    g.add(
      new THREE.Mesh(
        new THREE.SphereGeometry(radius * 0.42, 20, 20),
        new THREE.MeshBasicMaterial({ color: INK.charcoal })
      )
    );
    const innerRing = new THREE.Mesh(
      new THREE.RingGeometry(radius * 0.56, radius * 0.85, 40),
      new THREE.MeshBasicMaterial({ color: INK.paper, side: THREE.DoubleSide })
    );
    innerRing.rotation.y = Math.PI * 0.14;
    g.add(innerRing);
    // Mineral-pigment outer compass ring
    const outerRing = new THREE.Mesh(
      new THREE.RingGeometry(radius * 0.85, radius * 1.12, 48),
      new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide })
    );
    outerRing.rotation.y = Math.PI * 0.14;
    g.add(outerRing);

    // 4 precision hairline compass ticks
    const tickPts: THREE.Vector3[] = [];
    for (let i = 0; i < 4; i++) {
      const a = (i * Math.PI) / 2;
      const r0 = radius * 1.18;
      const r1 = radius * 1.58;
      tickPts.push(
        new THREE.Vector3(0, Math.sin(a) * r0, Math.cos(a) * r0),
        new THREE.Vector3(0, Math.sin(a) * r1, Math.cos(a) * r1)
      );
    }
    g.add(
      new THREE.LineSegments(
        new THREE.BufferGeometry().setFromPoints(tickPts),
        new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.75 })
      )
    );
    return g;
  }

  private addFiberBundle(
    parent: THREE.Group,
    curves: THREE.CubicBezierCurve3[],
    options: {
      color: string;
      pulseColor?: string;
      opacity?: number;
      speed?: number;
      pulseDensity?: number;
      domain: 'spine' | 'vision' | 'dflash_tap' | 'dflash_return' | 'global_arc' | 'anatomy';
      segments?: number;
    }
  ) {
    const segs = options.segments ?? 34;
    const positions: number[] = [];
    const progress: number[] = [];
    const offsets: number[] = [];

    curves.forEach((curve, cIdx) => {
      const pts = curve.getPoints(segs);
      const offset = (cIdx * 0.371) % 1.0;
      for (let i = 0; i < segs; i++) {
        const p0 = pts[i];
        const p1 = pts[i + 1];
        positions.push(p0.x, p0.y, p0.z, p1.x, p1.y, p1.z);
        progress.push(i / segs, (i + 1) / segs);
        offsets.push(offset, offset);
      }
    });

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.setAttribute('aProgress', new THREE.Float32BufferAttribute(progress, 1));
    geo.setAttribute('aOffset', new THREE.Float32BufferAttribute(offsets, 1));

    const mat = createFiberMaterial({
      color: options.color,
      pulseColor: options.pulseColor,
      opacity: options.opacity,
      speed: options.speed,
      pulseDensity: options.pulseDensity,
    });
    this.fiberMaterials.push({ mat, domain: options.domain });
    const lines = new THREE.LineSegments(geo, mat);
    parent.add(lines);
    return lines;
  }

  // Diffuse contact shadows anchor the exploded components to the page.
  private buildPlateShadows() {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 128;
    const ctx = canvas.getContext('2d')!;
    const fade = ctx.createRadialGradient(64,64,0,64,64,64);
    fade.addColorStop(0,'rgba(79,58,32,.23)');
    fade.addColorStop(.52,'rgba(94,71,41,.09)');
    fade.addColorStop(1,'rgba(94,71,41,0)');
    ctx.fillStyle=fade;
    ctx.fillRect(0,0,128,128);
    const map=new THREE.CanvasTexture(canvas);
    const shadow=(group:THREE.Group,x:number,y:number,width:number,depth:number)=>{
      const mesh=new THREE.Mesh(new THREE.PlaneGeometry(width,depth),
        new THREE.MeshBasicMaterial({map,transparent:true,depthWrite:false,side:THREE.DoubleSide}));
      mesh.position.set(x,y,0);
      mesh.rotation.x=-Math.PI/2;
      mesh.renderOrder=-2;
      group.add(mesh);
    };
    shadow(this.spineGroup,0,-2.36,21,6);
    shadow(this.dflashGroup,0,-6.9,17,5);
    shadow(this.layerAnatomyGroup,0,-3.1,21,6);
  }

  private buildMainSpine() {
    // 1. Input Token Architectural Datum Node (delicate precision scale)
    this.inputNode = this.createDatumNode(INK.cobalt, 0.175);
    this.inputNode.position.set(-11.4, 0, 0);
    this.spineGroup.add(this.inputNode);

    this.embedMat = createCellularSheetMaterial({
      color: INK.cobalt,
      secondaryColor: INK.sage,
      cols: 14,
      rows: 22,
      seed: 0.4,
      opacity: 0.9,
      bodyFill: 0.52,
    });
    const embedGeo = new THREE.PlaneGeometry(2.5, 3.85);
    const embedMesh = new THREE.Mesh(embedGeo, this.embedMat);
    embedMesh.position.set(-9.1, 0, 0);
    embedMesh.rotation.y = Math.PI / 2;
    this.spineGroup.add(embedMesh);

    const embEdge = new THREE.LineSegments(
      new THREE.EdgesGeometry(embedGeo),
      new THREE.LineBasicMaterial({ color: INK.cobalt, transparent: true, opacity: 0.85 })
    );
    embEdge.position.copy(embedMesh.position);
    embEdge.rotation.copy(embedMesh.rotation);
    this.spineGroup.add(embEdge);

    this.interactives.push({
      mesh: embedMesh,
      title: 'Token Embedding Matrix',
      subtitle: 'Untied [202,048 × 6,656] · 1.345B params',
      badge: '200K BPE + 2K Special',
      color: INK.cobalt,
      action: { type: 'tensor', tensorId: 'embed_tokens' },
      material: this.embedMat,
    });

    const inCurves: THREE.CubicBezierCurve3[] = [];
    for (let i = 0; i < 24; i++) {
      const ry = (Math.random() - 0.5) * 3.4;
      const rz = (Math.random() - 0.5) * 2.1;
      inCurves.push(
        new THREE.CubicBezierCurve3(
          new THREE.Vector3(-11.4, 0, 0),
          new THREE.Vector3(-10.5, ry * 0.2, rz * 0.2),
          new THREE.Vector3(-9.7, ry * 0.85, rz * 0.85),
          new THREE.Vector3(-9.1, ry, rz)
        )
      );
    }
    this.addFiberBundle(this.spineGroup, inCurves, {
      color: INK.cobalt,
      pulseColor: INK.charcoal,
      opacity: 0.42,
      speed: 0.55,
      pulseDensity: 1.6,
      domain: 'spine',
    });

    const firstX = layerX(0);
    const embToL0: THREE.CubicBezierCurve3[] = [];
    for (let i = 0; i < 26; i++) {
      const y0 = (Math.random() - 0.5) * 3.3;
      const z0 = (Math.random() - 0.5) * 2.0;
      const y1 = y0 * 0.88 + (Math.random() - 0.5) * 0.7;
      const z1 = z0 * 0.88 + (Math.random() - 0.5) * 0.55;
      embToL0.push(
        new THREE.CubicBezierCurve3(
          new THREE.Vector3(-9.1, y0, z0),
          new THREE.Vector3(-8.4, y0, z0),
          new THREE.Vector3(firstX - 0.7, y1, z1),
          new THREE.Vector3(firstX, y1, z1)
        )
      );
    }
    this.addFiberBundle(this.spineGroup, embToL0, {
      color: INK.cobalt,
      pulseColor: INK.charcoal,
      opacity: 0.34,
      speed: 0.48,
      pulseDensity: 1.7,
      domain: 'spine',
    });

    const localGeo = new THREE.PlaneGeometry(2.4, 3.7);
    const globalGeo = new THREE.PlaneGeometry(2.7, 4.25);
    const globalEdgesGeo = new THREE.EdgesGeometry(globalGeo);
    const hitLocalGeo = new THREE.BoxGeometry(0.24, 3.8, 2.5);
    const hitGlobalGeo = new THREE.BoxGeometry(0.28, 4.35, 2.8);
    const hitMat = new THREE.MeshBasicMaterial({ visible: false });

    LLM_LAYERS.forEach((layer) => {
      const isGlobal = layer.attentionType === 'full_attention';
      const x = layerX(layer.index);
      const mat = createCellularSheetMaterial({
        color: isGlobal ? INK.terracotta : INK.cobalt,
        secondaryColor: isGlobal ? INK.ochre : INK.cobaltLight,
        cols: isGlobal ? 14 : 12,
        rows: isGlobal ? 22 : 18,
        seed: layer.index * 0.73 + 1.1,
        opacity: isGlobal ? .94 : .8,
        bodyFill: isGlobal ? 0.54 : 0.26,
        isGlobal,
        isTap: layer.isDFlashTap,
      });

      const mesh = new THREE.Mesh(isGlobal ? globalGeo : localGeo, mat);
      mesh.position.set(x, 0, 0);
      mesh.rotation.y = Math.PI / 2;
      this.spineGroup.add(mesh);
      this.layerMaterials.push(mat);

      // Crisp architectural ink border on every Global NoPE plate so the 13 quartets read unmistakably!
      if (isGlobal) {
        const gEdge = new THREE.LineSegments(
          globalEdgesGeo,
          new THREE.LineBasicMaterial({ color: INK.terracottaDeep, transparent: true, opacity: 0.78 })
        );
        gEdge.position.set(x, 0, 0);
        gEdge.rotation.y = Math.PI / 2;
        this.spineGroup.add(gEdge);
      }

      const hitMesh = new THREE.Mesh(isGlobal ? hitGlobalGeo : hitLocalGeo, hitMat);
      hitMesh.position.set(x, 0, 0);
      this.spineGroup.add(hitMesh);

      if (layer.isDFlashTap) {
        const w = isGlobal ? 2.86 : 2.56;
        const h = isGlobal ? 4.4 : 3.88;
        const framePts = [
          new THREE.Vector3(0, -h / 2, -w / 2),
          new THREE.Vector3(0, h / 2, -w / 2),
          new THREE.Vector3(0, h / 2, w / 2),
          new THREE.Vector3(0, -h / 2, w / 2),
          new THREE.Vector3(0, -h / 2, -w / 2),
        ];
        const frame = new THREE.Line(
          new THREE.BufferGeometry().setFromPoints(framePts),
          new THREE.LineBasicMaterial({ color: INK.mulberry, transparent: true, opacity: 0.95 })
        );
        frame.position.set(x, 0, 0);
        this.spineGroup.add(frame);
      }

      this.interactives.push({
        mesh: hitMesh,
        title: `${layer.label} · ${isGlobal ? 'Global Full-Attention (NoPE)' : 'Local SWA-2048 (RoPE)'}`,
        subtitle: `${isGlobal ? 'rope_theta = 0 · 1M Context' : 'rope_theta = 500k · W = 2048'} · Gated GQA 32Q/2KV · SwiGLU 19,968`,
        badge: layer.isDFlashTap
          ? `DFlash-2 Tap #${(layer.dflashTapSlot ?? 0) + 1} (idx ${layer.index})`
          : `Quartet ${layer.quartetIndex + 1}/13`,
        color: layer.isDFlashTap ? INK.mulberry : isGlobal ? INK.terracotta : INK.cobalt,
        action: { type: 'layer', index: layer.index },
        material: mat,
        layerIndex: layer.index,
      });
    });

    const spineCurves: THREE.CubicBezierCurve3[] = [];
    const lastX = layerX(51);
    for (let i = 0; i < 24; i++) {
      const yA = (Math.random() - 0.5) * 3.3;
      const zA = (Math.random() - 0.5) * 2.0;
      const yB = yA + (Math.random() - 0.5) * 0.65;
      const zB = zA + (Math.random() - 0.5) * 0.55;
      spineCurves.push(
        new THREE.CubicBezierCurve3(
          new THREE.Vector3(firstX, yA, zA),
          new THREE.Vector3(-2.3, (yA + yB) * 0.52, zA * 0.92),
          new THREE.Vector3(2.3, (yA + yB) * 0.48, zB * 0.92),
          new THREE.Vector3(lastX, yB, zB)
        )
      );
    }
    this.addFiberBundle(this.spineGroup, spineCurves, {
      color: INK.cobalt,
      pulseColor: INK.terracotta,
      opacity: 0.25,
      speed: 0.36,
      pulseDensity: 2.3,
      domain: 'spine',
      segments: 46,
    });

    const globalArcs: THREE.CubicBezierCurve3[] = [];
    const globalIndices = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51];
    for (let g = 0; g < globalIndices.length - 1; g++) {
      const x0 = layerX(globalIndices[g]);
      const x1 = layerX(globalIndices[g + 1]);
      const archH = 2.75 + (g % 3) * 0.3;
      const zOff = (g % 2 === 0 ? 1 : -1) * 0.55;
      globalArcs.push(
        new THREE.CubicBezierCurve3(
          new THREE.Vector3(x0, 2.12, zOff * 0.5),
          new THREE.Vector3((x0 + x1) * 0.5, archH, zOff),
          new THREE.Vector3((x0 + x1) * 0.5, archH, zOff),
          new THREE.Vector3(x1, 2.12, zOff * 0.5)
        )
      );
    }
    globalArcs.push(
      new THREE.CubicBezierCurve3(
        new THREE.Vector3(layerX(3), 2.15, 0),
        new THREE.Vector3(layerX(15), 3.9, 0.75),
        new THREE.Vector3(layerX(27), 3.9, -0.75),
        new THREE.Vector3(layerX(51), 2.15, 0)
      )
    );
    this.addFiberBundle(this.spineGroup, globalArcs, {
      color: INK.terracotta,
      pulseColor: INK.charcoal,
      opacity: 0.54,
      speed: 0.42,
      pulseDensity: 1.6,
      domain: 'global_arc',
    });

    // 4. LM Head + Softcap (20 tanh) Plate
    this.lmMat = createCellularSheetMaterial({
      color: INK.terracotta,
      secondaryColor: INK.ochre,
      cols: 14,
      rows: 22,
      seed: 9.7,
      opacity: 0.92,
      bodyFill: 0.58,
      isGlobal: true,
    });
    const lmMesh = new THREE.Mesh(embedGeo, this.lmMat);
    lmMesh.position.set(9.2, 0, 0);
    lmMesh.rotation.y = Math.PI / 2;
    this.spineGroup.add(lmMesh);

    const lmEdge = new THREE.LineSegments(
      new THREE.EdgesGeometry(embedGeo),
      new THREE.LineBasicMaterial({ color: INK.terracottaDeep, transparent: true, opacity: 0.88 })
    );
    lmEdge.position.copy(lmMesh.position);
    lmEdge.rotation.copy(lmMesh.rotation);
    this.spineGroup.add(lmEdge);

    this.interactives.push({
      mesh: lmMesh,
      title: 'Untied LM Head + Logit Softcap',
      subtitle: '[6,656 → 202,048] · scale 0.1961 · 20·tanh(z/20)',
      badge: '1.345B Params',
      color: INK.terracotta,
      action: { type: 'tensor', tensorId: 'lm_head' },
      material: this.lmMat,
    });

    const l51ToLm: THREE.CubicBezierCurve3[] = [];
    for (let i = 0; i < 24; i++) {
      const y0 = (Math.random() - 0.5) * 3.7;
      const z0 = (Math.random() - 0.5) * 2.0;
      const y1 = y0 * 0.85 + (Math.random() - 0.5) * 0.5;
      const z1 = z0 * 0.85 + (Math.random() - 0.5) * 0.5;
      l51ToLm.push(
        new THREE.CubicBezierCurve3(
          new THREE.Vector3(lastX, y0, z0),
          new THREE.Vector3(lastX + 0.75, y0, z0),
          new THREE.Vector3(8.5, y1, z1),
          new THREE.Vector3(9.2, y1, z1)
        )
      );
    }
    this.addFiberBundle(this.spineGroup, l51ToLm, {
      color: INK.ochre,
      pulseColor: INK.terracotta,
      opacity: 0.4,
      speed: 0.52,
      pulseDensity: 1.7,
      domain: 'spine',
    });

    const outCurves: THREE.CubicBezierCurve3[] = [];
    for (let i = 0; i < 24; i++) {
      const y0 = (Math.random() - 0.5) * 3.4;
      const z0 = (Math.random() - 0.5) * 2.0;
      outCurves.push(
        new THREE.CubicBezierCurve3(
          new THREE.Vector3(9.2, y0, z0),
          new THREE.Vector3(10.0, y0 * 0.72, z0 * 0.72),
          new THREE.Vector3(10.7, y0 * 0.16, z0 * 0.16),
          new THREE.Vector3(11.4, 0, 0)
        )
      );
    }
    this.addFiberBundle(this.spineGroup, outCurves, {
      color: INK.terracotta,
      pulseColor: INK.charcoal,
      opacity: 0.5,
      speed: 0.62,
      pulseDensity: 1.6,
      domain: 'spine',
    });

    this.outputNode = this.createDatumNode(INK.terracotta, 0.175);
    this.outputNode.position.set(11.4, 0, 0);
    this.spineGroup.add(this.outputNode);

    const pGeo = new THREE.SphereGeometry(0.085, 12, 12);
    for (let lane = 0; lane < 16; lane++) {
      const pMat = new THREE.MeshBasicMaterial({
        color: lane < 9 ? INK.sage : lane === 9 ? INK.terracotta : INK.mulberry,
        transparent: true,
        opacity: 0.92,
      });
      const m = new THREE.Mesh(pGeo, pMat);
      this.burstParticles.push(m);
      this.burstWaveGroup.add(m);
    }
    this.spineGroup.add(this.burstWaveGroup);

    this.labelAnchors.push(
      {
        id: 'input_token',
        text: this.activeTokenText,
        badge: 'Input',
        color: INK.cobalt,
        worldPos: new THREE.Vector3(-11.4, -1.1, 0),
        views: ['model'],
      },
      {
        id: 'embed_sheet',
        text: 'Embedding',
        badge: '202K',
        color: INK.cobalt,
        worldPos: new THREE.Vector3(-9.1, -2.97, 0),
        views: ['model'],
        action: { type: 'tensor', tensorId: 'embed_tokens' },
      },
      {
        id: 'decoder_spine',
        text: 'Decoder',
        badge: '52 layers',
        color: INK.cobalt,
        worldPos: new THREE.Vector3(0.4, 4.1, 0),
        views: ['model'],
        action: { type: 'layer', index: 3 },
      },
      {
        id: 'local_legend',
        text: 'Local attention',
        badge: '× 39',
        color: INK.cobalt,
        worldPos: new THREE.Vector3(-3.6, -2.46, 1.1),
        views: ['model'],
        action: { type: 'layer', index: 0 },
      },
      {
        id: 'global_legend',
        text: 'Global attention',
        badge: '× 13',
        color: INK.terracotta,
        worldPos: new THREE.Vector3(3.6, -2.46, 1.1),
        views: ['model'],
        action: { type: 'layer', index: 3 },
      },
      {
        id: 'lm_head',
        text: 'Output head',
        badge: 'Untied',
        color: INK.terracotta,
        worldPos: new THREE.Vector3(9.2, 3.35, 0),
        views: ['model'],
        action: { type: 'tensor', tensorId: 'lm_head' },
      },
      {
        id: 'output_token',
        text: this.nextTokenText,
        badge: 'Next',
        color: INK.terracotta,
        worldPos: new THREE.Vector3(11.4, -1.1, 0),
        views: ['model'],
      }
    );
  }

  private buildVisionWing() {
    const tex = createVisionMosaicTexture('code_ui');
    this.visionPlateMat = new THREE.MeshBasicMaterial({
      map: tex,
      transparent: true,
      opacity: 0.98,
      side: THREE.DoubleSide,
    });
    const plateGeo = new THREE.PlaneGeometry(2.35, 2.35);
    const plateMesh = new THREE.Mesh(plateGeo, this.visionPlateMat);
    plateMesh.position.set(-13.4, 4.55, 0);
    plateMesh.rotation.y = Math.PI * 0.045;
    this.visionGroup.add(plateMesh);

    const pFrame = new THREE.LineSegments(
      new THREE.EdgesGeometry(plateGeo),
      new THREE.LineBasicMaterial({ color: INK.charcoal, transparent: true, opacity: 0.85 })
    );
    pFrame.position.copy(plateMesh.position);
    pFrame.rotation.copy(plateMesh.rotation);
    this.visionGroup.add(pFrame);

    this.visionScanBar = new THREE.Mesh(
      new THREE.PlaneGeometry(2.36, 0.045),
      new THREE.MeshBasicMaterial({
        color: INK.sage,
        transparent: true,
        opacity: 0.45,
        side: THREE.DoubleSide,
      })
    );
    this.visionScanBar.position.copy(plateMesh.position);
    this.visionScanBar.rotation.copy(plateMesh.rotation);
    this.visionGroup.add(this.visionScanBar);

    this.interactives.push({
      stage: 0, mesh: plateMesh,
      title: 'Perception Input Mosaic (14×14×2)',
      subtitle: 'Tubelet patch_embedding [1,536 × 1,176] · IJ Pos + 2D RoPE',
      badge: 'ViT-G/14 Input',
      color: INK.sage,
      action: { type: 'view', view: 'vision' },
    });

    // Sculptural folded architectural paper-fan / frosted louver sheets (ZERO confetti static!)
    const vitGeo = new THREE.PlaneGeometry(1.48, 2.02);
    const vitEdgeGeo = new THREE.EdgesGeometry(vitGeo);
    const vitCount = 20;
    for (let i = 0; i < vitCount; i++) {
      const t = i / (vitCount - 1);
      const isFull = i % 4 === 3;
      const x = THREE.MathUtils.lerp(-11.8, -9.85, t);
      const y = THREE.MathUtils.lerp(4.25, 2.85, t);
      const mat = createCellularSheetMaterial({
        color: isFull ? INK.terracotta : INK.sage,
        secondaryColor: isFull ? INK.ochre : INK.sageLight,
        seed: 20 + i * 0.51,
        opacity: isFull ? 0.9 : 0.72,
        bodyFill: isFull ? 0.56 : 0.44,
        isGlobal: isFull,
        isRuledLouver: true,
      });
      const m = new THREE.Mesh(vitGeo, mat);
      m.position.set(x, y, 0);
      m.rotation.y = Math.PI * 0.55;
      m.rotation.z = -0.34;
      this.visionGroup.add(m);
      this.visionMaterials.push(mat);

      // Crisp folded-page outer edge hairline
      const eLine = new THREE.LineSegments(
        vitEdgeGeo,
        new THREE.LineBasicMaterial({
          color: isFull ? INK.terracottaDeep : INK.sage,
          transparent: true,
          opacity: isFull ? 0.85 : 0.5,
        })
      );
      eLine.position.copy(m.position);
      eLine.rotation.copy(m.rotation);
      this.visionGroup.add(eLine);

      this.interactives.push({
          stage: 1, mesh: m,
          title: 'ViT-G/14 Perception Tower',
          subtitle: '50 layers (37 Window + 13 Full) · H=1,536 · 16 heads · 1.85B',
          badge: '50 ViT Layers',
          color: INK.sage,
          action: { type: 'view', view: 'vision' },
          material: mat,
        });
    }

    const adapterStages: {
      pos: [number, number, number];
      w: number;
      h: number;
      title: string;
      sub: string;
      col: string;
    }[] = [
      {
        pos: [-9.45, 2.25, 0],
        w: 1.28,
        h: 1.68,
        title: '2×2 Pixel-Shuffle Merge',
        sub: 'merge_size=2 · 4×1,536 → 6,144 dims (4× spatial compression)',
        col: INK.sage,
      },
      {
        pos: [-9.15, 1.55, 0],
        w: 1.48,
        h: 1.88,
        title: 'Vision Adapter + Projection',
        sub: 'fc1 [6144→4096] GELU → fc2 [4096→4096] → vision_projection [4096→6656]',
        col: INK.cobalt,
      },
    ];
    adapterStages.forEach((st, idx) => {
      const geo = new THREE.PlaneGeometry(st.w, st.h);
      const mat = createCellularSheetMaterial({
        color: st.col,
        secondaryColor: INK.sageLight,
        seed: 70 + idx * 3.1,
        opacity: 0.9,
        bodyFill: 0.55,
        isRuledLouver: true,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(...st.pos);
      mesh.rotation.y = Math.PI * 0.44;
      mesh.rotation.z = -0.45;
      this.visionGroup.add(mesh);
      this.visionMaterials.push(mat);

      const eLine = new THREE.LineSegments(
        new THREE.EdgesGeometry(geo),
        new THREE.LineBasicMaterial({ color: st.col, transparent: true, opacity: 0.85 })
      );
      eLine.position.copy(mesh.position);
      eLine.rotation.copy(mesh.rotation);
      this.visionGroup.add(eLine);

      this.interactives.push({
        stage: idx+2, mesh,
        title: st.title,
        subtitle: st.sub,
        badge: '69.2M Params',
        color: st.col,
        action: { type: 'view', view: 'vision' },
        material: mat,
      });
    });

    const vCurves: THREE.CubicBezierCurve3[] = [];
    for (let i = 0; i < 16; i++) {
      const oy = (Math.random() - 0.5) * 1.55;
      const oz = (Math.random() - 0.5) * 1.15;
      vCurves.push(
        new THREE.CubicBezierCurve3(
          new THREE.Vector3(-12.8, 4.45 + oy * 0.65, oz * 0.65),
          new THREE.Vector3(-10.9, 3.6 + oy * 0.45, oz * 0.55),
          new THREE.Vector3(-9.35, 2.0 + oy * 0.3, oz * 0.4),
          new THREE.Vector3(-9.1, oy * 0.75, oz * 0.45)
        )
      );
    }
    this.addFiberBundle(this.visionGroup, vCurves, {
      color: INK.sage,
      pulseColor: INK.charcoal,
      opacity: 0.48,
      speed: 0.56,
      pulseDensity: 1.8,
      domain: 'vision',
    });

    this.labelAnchors.push(
      {
        id: 'vision_wing',
        text: 'Vision encoder',
        badge: 'ViT-G/14',
        color: INK.sage,
        worldPos: new THREE.Vector3(-10.8, 6.1, 0),
        views: ['model', 'vision'],
        action: { type: 'view', view: 'vision' },
      },
      {
        id: 'vision_input_lbl',
        text: '14×14×2 Tubelets',
        badge: 'IJ + RoPE2D',
        color: INK.sage,
        worldPos: new THREE.Vector3(-13.4, 3.05, 0),
        views: ['vision'],
      },
      {
        id: 'vision_merge_lbl',
        text: '2×2 merge → adapter',
        badge: '6,656',
        color: INK.cobalt,
        worldPos: new THREE.Vector3(-9.15, 1.1, 0.4),
        views: ['vision'],
      }
    );
  }

  private buildDFlashAccelerator() {
    const yBase = -5.25;

    const fcGeo = new THREE.PlaneGeometry(2.0, 2.5);
    const fcMat = createCellularSheetMaterial({
      color: INK.mulberry,
      secondaryColor: INK.terracotta,
      cols: 12,
      rows: 18,
      seed: 41.2,
      opacity: 0.9,
      bodyFill: 0.52,
      isTap: true,
    });
    const fcMesh = new THREE.Mesh(fcGeo, fcMat);
    fcMesh.position.set(-4.9, yBase, 0);
    fcMesh.rotation.y = Math.PI / 2;
    this.dflashGroup.add(fcMesh);
    this.dflashMaterials.push(fcMat);

    const fcEdge = new THREE.LineSegments(
      new THREE.EdgesGeometry(fcGeo),
      new THREE.LineBasicMaterial({ color: INK.mulberry, transparent: true, opacity: 0.9 })
    );
    fcEdge.position.copy(fcMesh.position);
    fcEdge.rotation.copy(fcMesh.rotation);
    this.dflashGroup.add(fcEdge);

    this.interactives.push({
      stage: 0, mesh: fcMesh,
      title: 'DFlash-2 Feature Tap Fusion (fc)',
      subtitle: 'Concat 5 target layers [1,13,25,37,49] → [33,280 → 6,656] + RMSNorm',
      badge: '221.5M Params',
      color: INK.mulberry,
      action: { type: 'view', view: 'dflash' },
      material: fcMat,
    });

    const tapCurves: THREE.CubicBezierCurve3[] = [];
    DFLASH_TARGET_LAYER_IDS.forEach((layerId, slot) => {
      const lx = layerX(layerId);
      const zSpread = (slot - 2) * 0.36;
      for (let strand = -1; strand <= 1; strand++) {
        const zs = zSpread + strand * 0.12;
        tapCurves.push(
          new THREE.CubicBezierCurve3(
            new THREE.Vector3(lx, -1.95, zs),
            new THREE.Vector3(lx, -3.55 - slot * 0.1, zs * 1.1),
            new THREE.Vector3(-5.5 - slot * 0.2, yBase + 1.35, zs * 0.85),
            new THREE.Vector3(-4.9, yBase + (slot - 2) * 0.4, zs * 0.55)
          )
        );
      }
    });
    this.addFiberBundle(this.dflashGroup, tapCurves, {
      color: INK.mulberry,
      pulseColor: INK.charcoal,
      opacity: 0.54,
      speed: 0.58,
      pulseDensity: 1.7,
      domain: 'dflash_tap',
      segments: 38,
    });

    const draftSlabGeo = new THREE.PlaneGeometry(2.25, 2.35);
    const draftEdgeGeo = new THREE.EdgesGeometry(draftSlabGeo);
    for (let i = 0; i < 5; i++) {
      const x = -2.3 + i * 1.3;
      const mat = createCellularSheetMaterial({
        color: INK.mulberry,
        secondaryColor: INK.plum,
        cols: 12,
        rows: 16,
        seed: 91 + i * 1.9,
        opacity: 0.86,
        bodyFill: 0.42,
        isTap: true,
      });
      const mesh = new THREE.Mesh(draftSlabGeo, mat);
      mesh.position.set(x, yBase, 0);
      mesh.rotation.y = Math.PI / 2;
      this.dflashGroup.add(mesh);
      this.dflashMaterials.push(mat);

      const dEdge = new THREE.LineSegments(
        draftEdgeGeo,
        new THREE.LineBasicMaterial({ color: INK.mulberry, transparent: true, opacity: 0.82 })
      );
      dEdge.position.copy(mesh.position);
      dEdge.rotation.copy(mesh.rotation);
      this.dflashGroup.add(dEdge);

      const convRingPts = [
        new THREE.Vector3(x - 0.1, yBase - 1.24, -1.18),
        new THREE.Vector3(x + 0.1, yBase - 1.24, 1.18),
        new THREE.Vector3(x + 0.1, yBase + 1.24, 1.18),
        new THREE.Vector3(x - 0.1, yBase + 1.24, -1.18),
        new THREE.Vector3(x - 0.1, yBase - 1.24, -1.18),
      ];
      this.dflashGroup.add(
        new THREE.Line(
          new THREE.BufferGeometry().setFromPoints(convRingPts),
          new THREE.LineBasicMaterial({ color: INK.mulberry, transparent: true, opacity: 0.45 })
        )
      );

      this.interactives.push({
        stage: 1, mesh,
        title: `DFlash-2 Drafter Layer ${i + 1} / 5`,
        subtitle: 'Bidirectional GQA (32Q/8KV, QK-Norm) + 2-tap Dynamic Conv (g=16) + SwiGLU',
        badge: 'Block-16 Parallel',
        color: INK.mulberry,
        action: { type: 'view', view: 'dflash' },
        material: mat,
      });
    }

    const laneGeo = new THREE.BoxGeometry(6.3, 0.026, 0.026);
    for (let lane = 0; lane < 16; lane++) {
      const ly = yBase + ((lane - 7.5) / 15) * 1.95;
      const lz = Math.sin(lane * 0.55) * 0.58;
      const lMat = new THREE.MeshBasicMaterial({
        color: lane === 0 ? INK.cobalt : lane <= 8 ? INK.mulberry : INK.plum,
        transparent: true,
        opacity: 0.38,
      });
      const bar = new THREE.Mesh(laneGeo, lMat);
      bar.position.set(0.3, ly, lz);
      this.dflashGroup.add(bar);
      this.dflashLaneBars.push(bar);
    }

    const dfInternal: THREE.CubicBezierCurve3[] = [];
    for (let i = 0; i < 14; i++) {
      const ly = yBase + (Math.random() - 0.5) * 2.0;
      const lz = (Math.random() - 0.5) * 1.7;
      dfInternal.push(
        new THREE.CubicBezierCurve3(
          new THREE.Vector3(-4.9, ly, lz),
          new THREE.Vector3(-1.7, ly, lz * 0.9),
          new THREE.Vector3(2.2, ly, lz * 0.9),
          new THREE.Vector3(5.0, ly, lz * 0.8)
        )
      );
    }
    this.addFiberBundle(this.dflashGroup, dfInternal, {
      color: INK.mulberry,
      pulseColor: INK.charcoal,
      opacity: 0.36,
      speed: 0.76,
      pulseDensity: 2.0,
      domain: 'dflash_tap',
    });

    const nodeGeo = new THREE.SphereGeometry(0.064, 10, 10);
    const chosenPts: THREE.Vector3[] = [];
    for (let slot = 0; slot < 16; slot++) {
      const sx = 4.9 + slot * 0.19;
      const chosenK = (slot * 2 + 1) % 5;
      for (let k = 0; k < 5; k++) {
        const sy = yBase + (k - 2) * 0.4;
        const sz = (k - 2) * 0.22;
        const isChosen = k === chosenK;
        const nMat = new THREE.MeshBasicMaterial({
          color: isChosen ? INK.terracotta : INK.mulberry,
          transparent: true,
          opacity: isChosen ? 0.96 : 0.32,
        });
        const node = new THREE.Mesh(nodeGeo, nMat);
        node.position.set(sx, sy, sz);
        this.dflashGroup.add(node);
        this.latticeNodes.push(node);
        if (isChosen) chosenPts.push(node.position.clone());
      }
    }
    this.dflashGroup.add(
      new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(chosenPts),
        new THREE.LineBasicMaterial({ color: INK.terracotta, transparent: true, opacity: 0.95 })
      )
    );

    const selHit = new THREE.Mesh(
      new THREE.BoxGeometry(3.2, 2.2, 1.5),
      new THREE.MeshBasicMaterial({ visible: false })
    );
    selHit.position.set(6.35, yBase, 0);
    this.dflashGroup.add(selHit);
    this.interactives.push({
      stage: 2, mesh: selHit,
      title: 'Low-Rank Candidate Selector (r=256)',
      subtitle: 'predecessor_codebook × successor_codebook [202K×256] · Top-16 lattice path',
      badge: '105.2M Params',
      color: INK.terracotta,
      action: { type: 'view', view: 'dflash' },
    });

    const returnCurves: THREE.CubicBezierCurve3[] = [];
    for (let i = 0; i < 12; i++) {
      const zOff = ((i - 5.5) / 11) * 1.3;
      const yOff = ((i - 5.5) / 11) * 1.0;
      returnCurves.push(
        new THREE.CubicBezierCurve3(
          new THREE.Vector3(7.9, yBase + yOff * 0.4, zOff * 0.5),
          new THREE.Vector3(10.5, yBase + 0.5, zOff * 1.0),
          new THREE.Vector3(10.4, -1.5 + yOff * 0.4, zOff * 0.85),
          new THREE.Vector3(9.2, yOff, zOff * 0.65)
        )
      );
    }
    this.addFiberBundle(this.dflashGroup, returnCurves, {
      color: INK.sage,
      pulseColor: INK.charcoal,
      opacity: 0.48,
      speed: 0.72,
      pulseDensity: 1.7,
      domain: 'dflash_return',
      segments: 34,
    });

    this.labelAnchors.push(
      {
        id: 'dflash_chamber',
        text: 'DFlash-2 drafter',
        badge: '5 layers',
        color: INK.mulberry,
        worldPos: new THREE.Vector3(-0.2, yBase - 2.45, 0),
        views: ['model', 'dflash'],
        action: { type: 'view', view: 'dflash' },
      },
      {
        id: 'dflash_fc_lbl',
        text: 'Tap fusion',
        badge: '5 layers',
        color: INK.mulberry,
        worldPos: new THREE.Vector3(-4.9, yBase - 1.85, 0),
        views: ['dflash'],
      },
      {
        id: 'dflash_conv_lbl',
        text: 'GQA + convolution',
        badge: '2 taps',
        color: INK.mulberry,
        worldPos: new THREE.Vector3(0.3, yBase + 1.75, 0),
        views: ['dflash'],
      },
      {
        id: 'dflash_sel_lbl',
        text: 'Candidates',
        badge: 'Top 16',
        color: INK.terracotta,
        worldPos: new THREE.Vector3(6.35, yBase + 1.75, 0),
        views: ['dflash'],
      }
    );
  }

  private buildLayerAnatomy() {
    // Extruded 3D frosted-acrylic architectural monoliths (genuine thickness, tinted sides,
    // crisp dark ink edges, and rich daylight physicality!)
    const addAnatomyMonolith = (opts: {
      pos: [number, number, number];
      w: number;
      h: number;
      thickness?: number;
      color: string;
      colorB: string;
      seed: number;
      title: string;
      subtitle: string;
      badge: string;
      tensorId: string;
    }) => {
      const thick = opts.thickness ?? 0.2;
      const mat = createCellularSheetMaterial({
        color: opts.color,
        secondaryColor: opts.colorB,
        cols: Math.max(8, Math.round(opts.w * 5.5)),
        rows: Math.max(8, Math.round(opts.h * 6.5)),
        seed: opts.seed,
        opacity: 0.94,
        bodyFill: 0.56,
      });

      const sideMat = new THREE.MeshBasicMaterial({
        color: new THREE.Color(opts.color).lerp(new THREE.Color('#fffdf6'), 0.52),
        transparent: true,
        opacity: 0.78,
      });

      // BoxGeometry faces: [+X (front), -X (back), +Y, -Y, +Z, -Z]
      const boxGeo = new THREE.BoxGeometry(thick, opts.h, opts.w);
      const mesh = new THREE.Mesh(boxGeo, [mat, mat, sideMat, sideMat, sideMat, sideMat]);
      mesh.position.set(...opts.pos);
      this.layerAnatomyGroup.add(mesh);
      this.anatomyMaterials.push(mat);

      // Crisp 1px architectural drafting frame around the extruded acrylic slab
      const edgeLine = new THREE.LineSegments(
        new THREE.EdgesGeometry(boxGeo),
        new THREE.LineBasicMaterial({
          color: new THREE.Color(opts.color).lerp(new THREE.Color(INK.charcoal), 0.35),
          transparent: true,
          opacity: 0.88,
        })
      );
      edgeLine.position.copy(mesh.position);
      this.layerAnatomyGroup.add(edgeLine);

      this.anatomyInteractives.push({
        mesh,
        title: opts.title,
        subtitle: opts.subtitle,
        badge: opts.badge,
        color: opts.color,
        action: { type: 'tensor', tensorId: opts.tensorId },
        material: mat,
      });
      return mesh;
    };

    addAnatomyMonolith({
      pos: [-7.8, 0, 0],
      w: 2.35,
      h: 3.75,
      thickness: 0.2,
      color: INK.cobalt,
      colorB: INK.cobaltLight,
      seed: 1.1,
      title: 'Residual Input + input_layernorm',
      subtitle: 'RMSNorm (ε = 1e-5) on 6,656-dim residual stream',
      badge: '6,656 dims',
      tensorId: 'input_layernorm',
    });

    addAnatomyMonolith({
      pos: [-5.0, 1.65, 0],
      w: 2.05,
      h: 1.42,
      thickness: 0.22,
      color: INK.cobalt,
      colorB: INK.cobaltLight,
      seed: 2.2,
      title: 'self_attn.q_proj (32 Query Heads)',
      subtitle: '[4,096 × 6,656] · 32 heads × 128 head_dim',
      badge: '4,096 dims',
      tensorId: 'q_proj',
    });
    addAnatomyMonolith({
      pos: [-5.0, 0.48, 0],
      w: 1.9,
      h: 0.52,
      thickness: 0.16,
      color: INK.sage,
      colorB: INK.sageLight,
      seed: 2.5,
      title: 'self_attn.k_proj (2 KV Heads · 16:1 GQA)',
      subtitle: '[256 × 6,656] · 16× KV compression for 1M context',
      badge: '256 dims',
      tensorId: 'k_proj',
    });
    addAnatomyMonolith({
      pos: [-5.0, -0.22, 0],
      w: 1.9,
      h: 0.52,
      thickness: 0.16,
      color: INK.sage,
      colorB: INK.sageLight,
      seed: 2.8,
      title: 'self_attn.v_proj (2 KV Heads · 16:1 GQA)',
      subtitle: '[256 × 6,656] · Shared across 16 query heads per KV head',
      badge: '256 dims',
      tensorId: 'v_proj',
    });
    addAnatomyMonolith({
      pos: [-5.0, -1.52, 0],
      w: 2.05,
      h: 1.42,
      thickness: 0.22,
      color: INK.mulberry,
      colorB: INK.mulberryLight,
      seed: 3.1,
      title: 'self_attn.gate_proj (Gated Attention!)',
      subtitle: '[4,096 × 6,656] · Multiplicative sigmoid gate σ(G) ⊙ Attn',
      badge: 'Gated Attn',
      tensorId: 'attn_gate_proj',
    });

    addAnatomyMonolith({
      pos: [-2.35, 0.12, 0],
      w: 2.5,
      h: 3.3,
      thickness: 0.24,
      color: INK.cobalt,
      colorB: INK.terracotta,
      seed: 4.4,
      title: 'Gated GQA Attention Core',
      subtitle: '32Q / 2KV · qk_scale = 3.87 · SWA-2048 (Local) or Full 1M (Global)',
      badge: '32 Heads',
      tensorId: 'q_proj',
    });

    // Precision Drafted Instrument Dial for RoPE (inner/outer cobalt rings + 24 degree ticks)
    const buildPrecisionDial = (
      parent: THREE.Group,
      color: string,
      rInner: number,
      rOuter: number,
      tickCount: number
    ) => {
      [rInner, rOuter].forEach((r, idx) => {
        const pts: THREE.Vector3[] = [];
        for (let i = 0; i <= 96; i++) {
          const a = (i / 96) * Math.PI * 2;
          pts.push(new THREE.Vector3(0, Math.sin(a) * r, Math.cos(a) * r));
        }
        parent.add(
          new THREE.Line(
            new THREE.BufferGeometry().setFromPoints(pts),
            new THREE.LineBasicMaterial({
              color: idx === 0 ? color : INK.charcoal,
              transparent: true,
              opacity: idx === 0 ? 0.88 : 0.45,
            })
          )
        );
      });
      const tickPts: THREE.Vector3[] = [];
      for (let i = 0; i < tickCount; i++) {
        const a = (i / tickCount) * Math.PI * 2;
        const major = i % (tickCount / 4) === 0;
        const t0 = major ? rInner - 0.1 : rInner;
        const t1 = major ? rOuter + 0.12 : rOuter;
        tickPts.push(
          new THREE.Vector3(0, Math.sin(a) * t0, Math.cos(a) * t0),
          new THREE.Vector3(0, Math.sin(a) * t1, Math.cos(a) * t1)
        );
      }
      parent.add(
        new THREE.LineSegments(
          new THREE.BufferGeometry().setFromPoints(tickPts),
          new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.72 })
        )
      );
    };

    buildPrecisionDial(this.ropeRingGroup, INK.cobalt, 2.02, 2.24, 24);
    this.ropeRingGroup.position.set(-2.35, 0.12, 0);
    this.layerAnatomyGroup.add(this.ropeRingGroup);

    buildPrecisionDial(this.nopeHaloGroup, INK.terracotta, 2.05, 2.34, 8);
    this.nopeHaloGroup.position.set(-2.35, 0.12, 0);
    this.layerAnatomyGroup.add(this.nopeHaloGroup);

    addAnatomyMonolith({
      pos: [0.0, 0, 0],
      w: 2.35,
      h: 3.65,
      thickness: 0.2,
      color: INK.plum,
      colorB: INK.cobalt,
      seed: 5.5,
      title: 'o_proj + post_attention_layernorm',
      subtitle: '[6,656 × 4,096] → RMSNorm (ε = 1e-8) → Residual Add',
      badge: 'Sandwich Norm',
      tensorId: 'o_proj',
    });

    addAnatomyMonolith({
      pos: [2.95, 1.2, 0],
      w: 2.4,
      h: 2.12,
      thickness: 0.24,
      color: INK.plum,
      colorB: INK.plumLight,
      seed: 6.2,
      title: 'mlp.gate_proj (SwiGLU 3×)',
      subtitle: '[19,968 × 6,656] · SiLU activation · NVFP4 on Blackwell',
      badge: '19,968 dims',
      tensorId: 'mlp_gate_proj',
    });
    addAnatomyMonolith({
      pos: [2.95, -1.2, 0],
      w: 2.4,
      h: 2.12,
      thickness: 0.24,
      color: INK.plum,
      colorB: INK.mulberry,
      seed: 6.8,
      title: 'mlp.up_proj (SwiGLU 3×)',
      subtitle: '[19,968 × 6,656] · Elementwise multiply SiLU(gate) ⊙ up',
      badge: '19,968 dims',
      tensorId: 'mlp_up_proj',
    });

    addAnatomyMonolith({
      pos: [5.7, 0, 0],
      w: 2.4,
      h: 3.75,
      thickness: 0.24,
      color: INK.terracotta,
      colorB: INK.ochre,
      seed: 7.4,
      title: 'mlp.down_proj + post_feedforward_layernorm',
      subtitle: '[6,656 × 19,968] → RMSNorm (ε = 1e-8) → Residual Out',
      badge: '398.7M MLP',
      tensorId: 'mlp_down_proj',
    });

    addAnatomyMonolith({
      pos: [7.85, 0, 0],
      w: 2.25,
      h: 3.7,
      thickness: 0.2,
      color: INK.sage,
      colorB: INK.sageLight,
      seed: 8.1,
      title: 'Layer Residual Output',
      subtitle: '6,656-dim hidden state handed to next layer (or DFlash-2 Tap)',
      badge: 'Residual Out',
      tensorId: 'post_attention_layernorm',
    });

    // Crisp pen-weight technical ink streamlines between monoliths
    const internalCurves: THREE.CubicBezierCurve3[] = [];
    const stages = [-7.8, -5.0, -2.35, 0.0, 2.95, 5.7, 7.85];
    for (let s = 0; s < stages.length - 1; s++) {
      for (let i = 0; i < 12; i++) {
        const y0 = (Math.random() - 0.5) * 3.1;
        const z0 = (Math.random() - 0.5) * 1.7;
        const y1 = y0 * 0.72 + (Math.random() - 0.5) * 0.95;
        const z1 = z0 * 0.8 + (Math.random() - 0.5) * 0.5;
        const xm = (stages[s] + stages[s + 1]) * 0.5;
        internalCurves.push(
          new THREE.CubicBezierCurve3(
            new THREE.Vector3(stages[s], y0, z0),
            new THREE.Vector3(xm, y0 * 0.9, z0),
            new THREE.Vector3(xm, y1 * 0.9, z1),
            new THREE.Vector3(stages[s + 1], y1, z1)
          )
        );
      }
    }
    this.addFiberBundle(this.layerAnatomyGroup, internalCurves, {
      color: INK.cobalt,
      pulseColor: INK.charcoal,
      opacity: 0.44,
      speed: 0.58,
      pulseDensity: 1.8,
      domain: 'anatomy',
    });

    const bypassCurves: THREE.CubicBezierCurve3[] = [];
    for (let k = -1; k <= 1; k++) {
      const z = k * 0.45;
      bypassCurves.push(
        new THREE.CubicBezierCurve3(
          new THREE.Vector3(-7.8, 1.88, z),
          new THREE.Vector3(-5.6, 3.45, z),
          new THREE.Vector3(-2.1, 3.45, z),
          new THREE.Vector3(0.0, 1.88, z)
        )
      );
      bypassCurves.push(
        new THREE.CubicBezierCurve3(
          new THREE.Vector3(0.0, -1.88, z),
          new THREE.Vector3(2.4, -3.55, z),
          new THREE.Vector3(5.3, -3.55, z),
          new THREE.Vector3(7.85, -1.88, z)
        )
      );
    }
    this.addFiberBundle(this.layerAnatomyGroup, bypassCurves, {
      color: INK.terracotta,
      pulseColor: INK.charcoal,
      opacity: 0.68,
      speed: 0.48,
      pulseDensity: 1.6,
      domain: 'anatomy',
    });

    const offshootCurves: THREE.CubicBezierCurve3[] = [];
    for (let i = -2; i <= 2; i++) {
      offshootCurves.push(
        new THREE.CubicBezierCurve3(
          new THREE.Vector3(7.85, -1.65, i * 0.3),
          new THREE.Vector3(8.3, -2.95, i * 0.4),
          new THREE.Vector3(7.2, -3.95, i * 0.35),
          new THREE.Vector3(5.8, -4.4, i * 0.25)
        )
      );
    }
    this.addFiberBundle(this.anatomyTapOffshoot, offshootCurves, {
      color: INK.mulberry,
      pulseColor: INK.charcoal,
      opacity: 0.72,
      speed: 0.7,
      pulseDensity: 1.7,
      domain: 'anatomy',
    });
    this.layerAnatomyGroup.add(this.anatomyTapOffshoot);

    // Crisp diminishing frosted context wafers (left & right neighbors)
    const miniGeo = new THREE.PlaneGeometry(1.15, 1.85);
    const miniEdge = new THREE.EdgesGeometry(miniGeo);
    for (let i = 0; i < 5; i++) {
      const scale = 1 - i * 0.1;
      const op = 0.45 - i * 0.075;
      const colL = i % 4 === 0 ? INK.terracotta : INK.cobalt;
      const mL = new THREE.Mesh(
        miniGeo,
        createCellularSheetMaterial({ color: colL, cols: 8, rows: 12, seed: 100 + i, opacity: op, bodyFill: 0.35 })
      );
      mL.position.set(-9.4 - i * 0.3, 0, 0);
      mL.scale.setScalar(scale);
      mL.rotation.y = Math.PI / 2;
      this.anatomyContextLeft.add(mL);
      const eL = new THREE.LineSegments(miniEdge, new THREE.LineBasicMaterial({ color: colL, transparent: true, opacity: op }));
      eL.position.copy(mL.position);
      eL.scale.copy(mL.scale);
      eL.rotation.copy(mL.rotation);
      this.anatomyContextLeft.add(eL);

      const colR = i % 4 === 3 ? INK.terracotta : INK.cobalt;
      const mR = new THREE.Mesh(
        miniGeo,
        createCellularSheetMaterial({ color: colR, cols: 8, rows: 12, seed: 140 + i, opacity: op, bodyFill: 0.35 })
      );
      mR.position.set(9.4 + i * 0.3, 0, 0);
      mR.scale.setScalar(scale);
      mR.rotation.y = Math.PI / 2;
      this.anatomyContextRight.add(mR);
      const eR = new THREE.LineSegments(miniEdge, new THREE.LineBasicMaterial({ color: colR, transparent: true, opacity: op }));
      eR.position.copy(mR.position);
      eR.scale.copy(mR.scale);
      eR.rotation.copy(mR.rotation);
      this.anatomyContextRight.add(eR);
    }
    this.layerAnatomyGroup.add(this.anatomyContextLeft);
    this.layerAnatomyGroup.add(this.anatomyContextRight);

    this.anatomyAnchors = [
      {
        id: 'anat_in',
        text: 'Residual + Pre-Norm',
        badge: '6,656',
        color: INK.cobalt,
        worldPos: new THREE.Vector3(-7.8, -2.55, 0),
        views: ['layer'],
        action: { type: 'tensor', tensorId: 'input_layernorm' },
      },
      {
        id: 'anat_qkvg',
        text: 'Q · K · V + Gate',
        badge: '32Q / 2KV',
        color: INK.mulberry,
        worldPos: new THREE.Vector3(-5.0, 3.68, 0),
        views: ['layer'],
        action: { type: 'tensor', tensorId: 'attn_gate_proj' },
      },
      {
        id: 'anat_attn',
        text: 'Gated GQA Core',
        badge: 'qk=3.87',
        color: INK.cobalt,
        worldPos: new THREE.Vector3(-2.35, -2.65, 0),
        views: ['layer'],
        action: { type: 'tensor', tensorId: 'q_proj' },
      },
      {
        id: 'anat_oproj',
        text: 'o_proj + Post-Norm',
        badge: 'ε=1e-8',
        color: INK.plum,
        worldPos: new THREE.Vector3(0.0, 2.55, 0),
        views: ['layer'],
        action: { type: 'tensor', tensorId: 'o_proj' },
      },
      {
        id: 'anat_swiglu',
        text: 'SwiGLU Gate & Up',
        badge: '19,968 (3×)',
        color: INK.plum,
        worldPos: new THREE.Vector3(2.95, -3.78, 0),
        views: ['layer'],
        action: { type: 'tensor', tensorId: 'mlp_gate_proj' },
      },
      {
        id: 'anat_down',
        text: 'Down + Post-FFN',
        badge: '398.7M',
        color: INK.terracotta,
        worldPos: new THREE.Vector3(5.7, 2.65, 0),
        views: ['layer'],
        action: { type: 'tensor', tensorId: 'mlp_down_proj' },
      },
      {
        id: 'anat_out',
        text: 'Residual Out',
        badge: 'Next',
        color: INK.sage,
        worldPos: new THREE.Vector3(7.85, -2.55, 0),
        views: ['layer'],
      },
    ];
  }

  public setViewMode(mode: ViewMode) {
    this.viewMode = mode;
    this.preset = mode === 'vision' || mode === 'dflash' ? mode : 'overview';
    if (this.hoveredRecord?.material) {
      this.hoveredRecord.material.uniforms.uHover.value = 0.0;
    }
    this.hoveredRecord = null;
    this.callbacks.onHoverChange(null);

    const isLayer = mode === 'layer';
    this.syncQuartet();
    this.visionGroup.visible = mode !== 'dflash';
    this.layerAnatomyGroup.visible = isLayer;

    const pose = this.computeViewPose(mode);
    this.targetCamPos.copy(pose.pos);
    this.targetLookAt.copy(pose.look);
    this.isTransitioning = true;

    if (isLayer) {
      this.updateAnatomyForLayer();
    }
  }

  public flyToPreset(preset: CameraPreset) {
    this.preset = preset;
    const pose = this.computePresetPose(preset);
    this.targetCamPos.copy(pose.pos);
    this.targetLookAt.copy(pose.look);
    this.isTransitioning = true;
  }

  public setActiveLayer(index: number) {
    this.activeLayerIndex = Math.max(0, Math.min(51, index));
    if (this.viewMode === 'layer') {
      this.updateAnatomyForLayer();
    }
  }

  private updateAnatomyForLayer() {
    const spec = LLM_LAYERS[this.activeLayerIndex];
    const isGlobal = spec.attentionType === 'full_attention';
    this.ropeRingGroup.visible = !isGlobal;
    this.nopeHaloGroup.visible = isGlobal;
    this.anatomyTapOffshoot.visible = spec.isDFlashTap;
    this.anatomyContextLeft.visible = !this.onlyThisLayer && this.activeLayerIndex > 0;
    this.anatomyContextRight.visible = !this.onlyThisLayer && this.activeLayerIndex < 51;
  }

  public setOnlyThisLayer(only: boolean) {
    this.onlyThisLayer = only;
    if (this.viewMode === 'layer') this.updateAnatomyForLayer();
  }

  public setPlaying(playing: boolean) {
    this.playing = playing;
  }

  public setSpeed(speed: number) {
    this.speed = speed;
  }

  public setReduceMotion(reduce: boolean) {
    this.reduceMotion = reduce;
  }

  public setShowVisionFlow(show: boolean) {
    this.showVisionFlow = show;
  }

  public setVisionPreset(preset: VisionPreset['id']) {
    const tex = createVisionMosaicTexture(preset);
    if (this.visionPlateMat.map) this.visionPlateMat.map.dispose();
    this.visionPlateMat.map = tex;
    this.visionPlateMat.needsUpdate = true;
  }

  public setDFlashPhase(phase: DFlashPhase) {
    this.dflashPhase = phase;
  }

  public setTokenLabels(activeText: string, nextText: string, cycle: DFlashCycle | null) {
    this.activeTokenText = activeText.trim() || activeText;
    this.nextTokenText = nextText.trim() || nextText;
    this.currentCycle = cycle;
    const inLbl = this.labelAnchors.find((l) => l.id === 'input_token');
    if (inLbl) inLbl.text = this.activeTokenText;
    const outLbl = this.labelAnchors.find((l) => l.id === 'output_token');
    if (outLbl) outLbl.text = this.nextTokenText;
  }

  public triggerLiveBurst() {
    this.liveBurstFlash = 1.0;
  }

  public zoomBy(factor: number) {
    this.isTransitioning = false;
    const dir = new THREE.Vector3().subVectors(this.camera.position, this.controls.target);
    const len = THREE.MathUtils.clamp(dir.length() * factor, 5.2, 240);
    dir.setLength(len);
    this.camera.position.copy(this.controls.target).add(dir);
  }

  public resetView() {
    this.preset = this.viewMode === 'vision' || this.viewMode === 'dflash' ? this.viewMode : 'overview';
    const pose = this.computeViewPose(this.viewMode);
    this.targetCamPos.copy(pose.pos);
    this.targetLookAt.copy(pose.look);
    this.isTransitioning = true;
  }

  private bindEvents() {
    const el = this.renderer.domElement;

    const updatePointerFromEvent = (e: MouseEvent | PointerEvent) => {
      const rect = el.getBoundingClientRect();
      this.pointerScreen = { x: e.clientX - rect.left, y: e.clientY - rect.top };
      this.pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      this.pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      this.performHoverRaycast();
    };

    const onPointerMove = (e: PointerEvent) => updatePointerFromEvent(e);
    const onMouseMove = (e: MouseEvent) => updatePointerFromEvent(e);

    const onPointerLeave = () => {
      if (this.hoveredRecord?.material) {
        this.hoveredRecord.material.uniforms.uHover.value = 0.0;
      }
      this.hoveredRecord = null;
      this.callbacks.onHoverChange(null);
    };

    const onPointerDown = (e: PointerEvent) => {
      this.pointerDownPos = { x: e.clientX, y: e.clientY };
      updatePointerFromEvent(e);
    };

    const onPointerUp = (e: PointerEvent) => {
      const dist = Math.hypot(e.clientX - this.pointerDownPos.x, e.clientY - this.pointerDownPos.y);
      if (dist < 6) {
        updatePointerFromEvent(e);
        if (this.hoveredRecord?.action) {
          const act = this.hoveredRecord.action;
          if(this.operation && act.type==='view' && act.view===this.viewMode && this.hoveredRecord.stage!==undefined){
            this.callbacks.onSelectStage(this.hoveredRecord.stage);
            return;
          }
          if (act.type === 'layer') this.callbacks.onSelectLayer(act.index);
          else if (act.type === 'view') this.callbacks.onSelectView(act.view);
          else if (act.type === 'tensor') this.callbacks.onSelectTensor(act.tensorId);
        }
      }
    };

    const onWheel = (e: WheelEvent) => {
      if (this.semanticZoomCooldown > 0) return;
      const dist = this.camera.position.distanceTo(this.controls.target);
      if (this.viewMode === 'model' && e.deltaY < 0 && dist < 9.5) {
        this.semanticZoomCooldown = 0.9;
        const targetIdx = this.hoveredRecord?.layerIndex ?? this.activeLayerIndex;
        this.callbacks.onSelectLayer(targetIdx);
      } else if (this.viewMode === 'layer' && e.deltaY > 0 && dist > Math.max(42, this.targetCamPos.distanceTo(this.targetLookAt)*1.5)) {
        this.semanticZoomCooldown = 0.9;
        this.callbacks.onSelectView('model');
      }
    };

    const onResize = () => {
      if (this.disposed) return;
      const w = Math.max(this.container.clientWidth, 320);
      const h = Math.max(this.container.clientHeight, 320);
      this.applySafeViewportOffset();
      this.renderer.setSize(w, h);
      const pose = this.computeViewPose(this.viewMode);
      this.targetCamPos.copy(pose.pos);
      this.targetLookAt.copy(pose.look);
      this.isTransitioning = true;
    };

    el.addEventListener('pointermove', onPointerMove);
    el.addEventListener('mousemove', onMouseMove);
    el.addEventListener('pointerleave', onPointerLeave);
    el.addEventListener('pointerdown', onPointerDown);
    el.addEventListener('pointerup', onPointerUp);
    el.addEventListener('wheel', onWheel, { passive: true });
    window.addEventListener('resize', onResize);

    (this as unknown as { _cleanup: () => void })._cleanup = () => {
      el.removeEventListener('pointermove', onPointerMove);
      el.removeEventListener('mousemove', onMouseMove);
      el.removeEventListener('pointerleave', onPointerLeave);
      el.removeEventListener('pointerdown', onPointerDown);
      el.removeEventListener('pointerup', onPointerUp);
      el.removeEventListener('wheel', onWheel);
      window.removeEventListener('resize', onResize);
    };
  }

  private performHoverRaycast() {
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    if (
      this.pointerScreen.x > w - this.inspectorRightInset - 12 ||
      this.pointerScreen.y > h - 128 ||
      this.pointerScreen.y < 58
    ) {
      if (this.hoveredRecord?.material) {
        this.hoveredRecord.material.uniforms.uHover.value = 0.0;
      }
      this.hoveredRecord = null;
      this.callbacks.onHoverChange(null);
      return;
    }

    const list = this.closeUp ? this.quartetHits : this.viewMode === 'layer' ? this.anatomyInteractives : this.interactives;
    const meshes = list.map((r) => r.mesh);
    this.raycaster.setFromCamera(this.pointerNdc, this.camera);
    const hits = this.raycaster.intersectObjects(meshes, false);

    if (this.hoveredRecord?.material) {
      this.hoveredRecord.material.uniforms.uHover.value = 0.0;
    }

    if (hits.length > 0) {
      const hitObj = hits[0].object;
      const rec = list.find((r) => r.mesh === hitObj) ?? null;
      this.hoveredRecord = rec;
      if (rec) {
        if (rec.material) rec.material.uniforms.uHover.value = 1.0;
        this.renderer.domElement.style.cursor = 'pointer';
        this.callbacks.onHoverChange({
          title: rec.title,
          subtitle: rec.subtitle,
          badge: rec.badge,
          color: rec.color,
          x: this.pointerScreen.x,
          y: this.pointerScreen.y,
        });
        return;
      }
    }

    this.hoveredRecord = null;
    this.renderer.domElement.style.cursor = 'grab';
    this.callbacks.onHoverChange(null);
  }

  private projectLabels() {
    const anchors = this.closeUp ? this.quartetLabels : this.viewMode === 'layer' ? this.anatomyAnchors : this.labelAnchors;
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    const v = new THREE.Vector3();

    const narrow = w < 700;
    const minX = narrow ? 8 : 54;
    const maxX = w - this.inspectorRightInset - minX;
    const minY = this.focused ? 28 : narrow ? (h < 740 ? 192 : 258) : w<=850 ? 118 : 96;
    const maxY = h - (this.focused ? 28 : narrow ? 210 : 180);

    const projected: ScreenLabel[] = anchors
      .filter((a) => a.views.includes(this.viewMode))
      .map((a) => {
        v.copy(a.worldPos).project(this.camera);
        let sx = (v.x * 0.5 + 0.5) * w;
        let sy = (-v.y * 0.5 + 0.5) * h;
        if (!narrow && a.id === 'vision_wing' && this.viewMode === 'model') {
          sx += 62;
          sy += 24;
          if (!this.focused && sx<460) sy = Math.max(sy, w<=850?220:h<800?181:215);
        }
        if (a.id === 'output_token' && !narrow && sx < maxX) sx = Math.min(maxX, sx + 20);
        if(narrow && this.viewMode==='model'){
          if(a.id==='decoder_spine') sy -= 46;
          if(a.id==='vision_wing') sy -= 25;
          if(a.id==='dflash_chamber') sy += 30;
        }
        const inSafeZone = v.z < 1 && sx >= minX && sx <= maxX && sy >= minY && sy <= maxY;
        return {
          id: a.id,
          text: a.text,
          badge: a.badge,
          color: a.color,
          x: sx,
          y: sy,
          visible: inSafeZone,
          clickable: Boolean(a.action),
          action: a.action,
        };
      });

    if(this.viewMode==='layer' && (this.operation==='qkv'||this.operation==='mix'||this.operation==='expand'||this.operation==='contract')){
      const attention=this.operation==='qkv'||this.operation==='mix';
      const branches=attention?['Query','Key','Value','Gate']:['Gate','Up'];
      for (let i=0;i<branches.length;i++) {
        const part=this.anatomyInteractives[(attention?1:7)+i];
        v.copy(part.mesh.position).project(this.camera);
        const x=(v.x+1)*w/2 + (narrow?-23:-53);
        const y=(1-v.y)*h/2;
        if(x<25 || x>maxX || y<minY || y>maxY || v.z>=1) continue;
        projected.push({id:'branch_'+branches[i],text:narrow?branches[i][0]:branches[i],
          color:part.color,x,y,visible:true,clickable:true,action:part.action});
      }
    }
    const taken: {left:number;right:number;y:number}[] = [];
    const primary = ['decoder_spine','vision_wing','dflash_chamber'];
    for (const label of projected.sort((a,b)=>Number(primary.includes(b.id))-Number(primary.includes(a.id)))) {
      if (!label.visible) continue;
      if(label.id.startsWith('branch_')){
        label.visible=!taken.some(box=>Math.abs(label.y-box.y)<(narrow?13:18) && label.x>box.left-18 && label.x<box.right+18);
        if(label.visible) taken.push({left:label.x-19,right:label.x+19,y:label.y});
        continue;
      }
      if (narrow && !this.closeUp && this.viewMode==='model' && !primary.includes(label.id)) {
        label.visible=false;
        continue;
      }
      const widthFor = (badge?:string) => Math.min(111,
        (primary.includes(label.id) ? 26 : 15) + label.text.length*3.15 +
        (!narrow && badge ? 6+badge.length*3.15 : 0));
      let half = widthFor(label.badge);
      label.x=Math.max(half+10,Math.min(w-this.inspectorRightInset-half-10,label.x));
      const overlaps = () => taken.some(box=>Math.abs(label.y-box.y)<29 && label.x-half < box.right && label.x+half > box.left);
      if (overlaps() && !primary.includes(label.id) && label.badge) {
        label.badge = undefined;
        half = widthFor();
      }
      const left = label.x-half, right=label.x+half;
      if ((!this.focused && h >= 550 && left < 400 && label.y < (w<=850?212:h<800?174:208)) ||
          overlaps()) {
        label.visible=false;
      } else taken.push({left,right,y:label.y});
    }
    const signature = projected.filter(l=>l.visible).map(l=>[l.id,l.text,l.badge,Math.round(l.x),Math.round(l.y)].join(',')).join('|');
    if(signature !== this.labelSignature){
      this.labelSignature = signature;
      this.callbacks.onLabelsUpdate(projected);
    }
  }

  private animate = () => {
    if (this.disposed) return;
    this.rafId = requestAnimationFrame(this.animate);

    const rawDt = Math.min(this.clock.getDelta(), 0.05);
    const dt = this.reduceMotion ? rawDt * 0.15 : rawDt;
    this.elapsed += this.playing ? dt * this.speed : 0;

    if (this.semanticZoomCooldown > 0) this.semanticZoomCooldown -= rawDt;
    if (this.liveBurstFlash > 0) this.liveBurstFlash = Math.max(0, this.liveBurstFlash - rawDt * 1.4);

    if (this.isTransitioning) {
      this.camera.position.lerp(this.targetCamPos, this.reduceMotion ? 1 : 1 - Math.exp(-rawDt * 8));
      this.controls.target.lerp(this.targetLookAt, this.reduceMotion ? 1 : 1 - Math.exp(-rawDt * 8));
      if (
        this.camera.position.distanceTo(this.targetCamPos) < 0.04 &&
        this.controls.target.distanceTo(this.targetLookAt) < 0.04
      ) {
        this.isTransitioning = false;
      }
    }
    this.controls.update();
    if(this.viewMode === 'parameters') return;

    const op = this.operation;
    const t = this.reduceMotion && this.playing ? 1 : THREE.MathUtils.clamp((this.progress-.06)/.82,0,1);
    if(op){
      this.signal.update(t);
      if(this.marker) {
        const point=this.projectedPoint.copy(this.signal.cursor).project(this.camera);
        const w=this.container.clientWidth,h=this.container.clientHeight;
        const x=(point.x+1)*w/2,y=(1-point.y)*h/2;
        if(op==='stack'){
          const tag=this.marker.querySelector('em');
          const index=Math.max(4,Math.round(t*48)+3);
          const title=`L${String(index+1).padStart(2,'0')} · ${index%4===3?'Global':'Local'}`;
          if(tag && tag.textContent!==title) tag.textContent=title;
        }
        this.marker.classList.toggle('align-left',x>w-this.inspectorRightInset-166);
        this.marker.style.visibility=point.z<1 && x>13 && x<w-this.inspectorRightInset-15 && y>65 && y<h-125 ? 'visible':'hidden';
        this.marker.style.transform=`translate3d(${x}px,${y}px,0)`;
      }
    }
    if(this.closeUp){
      const selected=op==='local'?Math.min(2,Math.floor(t*3)):3;
      this.quartetHits.forEach(({material},i)=>{
        if(!material)return;
        material.uniforms.uTime.value=this.elapsed;
        material.uniforms.uDim.value=i===selected?1:.56;
        material.uniforms.uPulse.value=i===selected?.8:0;
        material.uniforms.uActive.value=i===selected?.85:0;
      });
    }
    const cyclePhaseT = (this.elapsed * 0.42) % 4.0;
    const effPhase: Exclude<DFlashPhase, 'auto'> =
      op==='tap'||op==='diffuse'||op==='select'||op==='verify' ? op : this.dflashPhase === 'auto'
        ? cyclePhaseT < 1
          ? 'tap'
          : cyclePhaseT < 2
            ? 'diffuse'
            : cyclePhaseT < 3
              ? 'select'
              : 'verify'
        : this.dflashPhase;

    const section = this.viewMode === 'model' ? this.emphasis : '';
    const spineDim = section && section !== 'b' ? .16 : this.viewMode === 'dflash' ? 0.24 : this.viewMode === 'vision' ? 0.3 : 1.0;
    const visionDim = section && section !== 'a' ? .14 :
      this.viewMode === 'vision'
        ? 1.0
        : this.viewMode === 'dflash'
          ? 0.18
          : this.showVisionFlow
            ? 0.96
            : 0.8;
    const dflashDim = section && section !== 'c' ? .14 : this.viewMode === 'vision' ? 0.2 : 1.0;

    const waveLayer = !op ? (this.elapsed * 11.5) % 58 :
      op==='stack' ? Math.max(4,3 + t*48) : op==='local' ? t*2 : op==='global' ? 3 :
      op==='verify' ? (t-.25)*51/.75 : -10;
    const guideSheet = (mat:THREE.ShaderMaterial, active:boolean, context:number) => {
      if(!op) return;
      mat.uniforms.uDim.value = active ? 1 : context;
      mat.uniforms.uActive.value = active ? 1 : 0;
      mat.uniforms.uPulse.value = active ? .85 : 0;
    };
    this.layerMaterials.forEach((mat, idx) => {
      mat.uniforms.uTime.value = this.elapsed;
      mat.uniforms.uDim.value = spineDim;
      const isSelected = idx === this.activeLayerIndex;
      const waveDist = Math.abs(idx - waveLayer);
      const wavePulse = Math.exp(-waveDist * waveDist * 0.22);
      const isTapActive =
        effPhase === 'tap' &&
        DFLASH_TARGET_LAYER_IDS.includes(idx as (typeof DFLASH_TARGET_LAYER_IDS)[number]);
      mat.uniforms.uActive.value = isSelected ? 1.0 : isTapActive ? 0.72 : 0.0;
      mat.uniforms.uPulse.value = Math.max(wavePulse * 0.8, this.liveBurstFlash * 0.8);
      const target = op==='tap' && DFLASH_TARGET_LAYER_IDS.some(id=>id===idx);
      guideSheet(mat, target || waveDist<=.55, spineDim*(op==='stack' && idx<waveLayer ? .84 : .54));
    });
    this.embedMat.uniforms.uTime.value = this.elapsed;
    this.embedMat.uniforms.uDim.value = spineDim;
    this.lmMat.uniforms.uTime.value = this.elapsed;
    this.lmMat.uniforms.uDim.value = spineDim;

    guideSheet(this.embedMat,op==='embed'||op==='project',spineDim*.55);
    guideSheet(this.lmMat,op==='scores'||op==='readout',spineDim*.55);
    this.visionMaterials.forEach((mat, i) => {
      mat.uniforms.uTime.value = this.elapsed;
      mat.uniforms.uDim.value = visionDim;
      const vp = Math.exp(-Math.pow(((this.elapsed * 7) % 26) - i, 2) * 0.16);
      mat.uniforms.uPulse.value = vp * visionDim;
      mat.uniforms.uActive.value = this.viewMode === 'vision' ? 0.35 : 0.0;
      guideSheet(mat, (op==='patch' && i===0)||(op==='encode' && Math.abs(i-t*19)<1)||(op==='merge' && i===20)||(op==='project' && i===21),visionDim*.52);
    });
    this.visionPlateMat.opacity = visionDim * 0.98;
    this.visionScanBar.position.y = 4.55 + Math.sin(this.elapsed * 1.8) * 1.02;
    this.visionScanBar.visible = op ? op==='patch' : visionDim > 0.45;
    if(op==='patch') this.visionScanBar.position.y=5.68-t*2.26;

    this.dflashMaterials.forEach((mat, i) => {
      mat.uniforms.uTime.value = this.elapsed;
      mat.uniforms.uDim.value = dflashDim;
      const isActive = (effPhase === 'tap' && i === 0) || (effPhase === 'diffuse' && i >= 1);
      mat.uniforms.uActive.value = isActive ? 0.75 : 0.14;
      mat.uniforms.uPulse.value =
        effPhase === 'diffuse'
          ? 0.4 + 0.4 * Math.sin(this.elapsed * 6.5 - i * 0.8)
          : this.liveBurstFlash * 0.7;
    });

    if(op) this.dflashMaterials.forEach((mat,i)=>guideSheet(mat,
      (op==='tap' && i===0)||(op==='diffuse' && i>0 && Math.abs(1+t*4-i)<.7)||(op==='select' && i===5),dflashDim*.52));
    const acceptedN = this.currentCycle?.acceptedCount ?? 8;
    this.dflashLaneBars.forEach((bar, lane) => {
      const mat = bar.material as THREE.MeshBasicMaterial;
      const convRipple = 0.5 + 0.5 * Math.sin(this.elapsed * 7.0 - lane * 0.48);
      mat.opacity = dflashDim * (effPhase === 'diffuse' ? 0.28 + convRipple * 0.44 : 0.18 + convRipple * 0.18);
      bar.scale.x = effPhase === 'diffuse' ? 0.94 + convRipple * 0.08 : 1.0;
    });

    const verifyProg = op ? Math.max(0,(t-.25)/.75) : (this.elapsed * 0.82) % 1.0;
    const showBurst =
      op ? op==='verify' && t>=.25 : (effPhase === 'verify' || this.liveBurstFlash > 0.15) && this.viewMode !== 'vision';
    this.burstWaveGroup.visible = showBurst;
    if (showBurst) {
      this.burstParticles.forEach((p, lane) => {
        const laneProg = Math.min(1, Math.max(0, verifyProg * 1.22 - lane * 0.016));
        const x = THREE.MathUtils.lerp(-9.0, 9.2, laneProg);
        const angle = (lane / 16) * Math.PI * 2 + this.elapsed * 1.3;
        const r = 1.15 + (lane % 3) * 0.22;
        p.position.set(x, Math.sin(angle) * r, Math.cos(angle) * r * 0.7);
        const mat = p.material as THREE.MeshBasicMaterial;
        if (lane < acceptedN) mat.color.set(INK.sage);
        else if (lane === acceptedN) mat.color.set(INK.terracotta);
        else mat.color.set(INK.mulberry);
      });
    }

    this.latticeNodes.forEach((node, idx) => {
      const s = effPhase === 'select' ? 1.12 + 0.24 * Math.sin(this.elapsed * 6.5 + idx * 0.4) : 1.0;
      node.scale.setScalar(s);
    });

    this.fiberMaterials.forEach(({ mat, domain }) => {
      mat.uniforms.uTime.value = this.elapsed;
      const part = domain === 'vision' ? 'a' : domain.startsWith('dflash') ? 'c' : 'b';
      mat.uniforms.uEmphasis.value = !section ? (op ? .64 : 1) : section === part ? 1.65 : .16;
      if (op) mat.uniforms.uActivity.value=0;
      else if (domain === 'vision') mat.uniforms.uActivity.value = visionDim * 1.1;
      else if (domain === 'dflash_tap')
        mat.uniforms.uActivity.value =
          dflashDim * (effPhase === 'tap' || effPhase === 'diffuse' ? 1.35 : 0.72);
      else if (domain === 'dflash_return')
        mat.uniforms.uActivity.value =
          dflashDim * (effPhase === 'verify' || this.liveBurstFlash > 0.2 ? 1.45 : 0.65);
      else if (domain === 'global_arc')
        mat.uniforms.uActivity.value = spineDim * (this.activeLayerIndex % 4 === 3 ? 1.35 : 0.78);
      else mat.uniforms.uActivity.value = spineDim * (0.95 + this.liveBurstFlash * 0.65);
    });

    if (this.viewMode === 'layer') {
      this.anatomyMaterials.forEach((mat, i) => {
        mat.uniforms.uTime.value = this.elapsed;
        const p = Math.exp(-Math.pow(((this.elapsed * 3.2) % 10) - i, 2) * 0.55);
        mat.uniforms.uPulse.value = p * 0.72;
        const part=['norm','qkv','qkv','qkv','qkv','mix','add','expand','expand','contract','residual'][i];
        guideSheet(mat,op===part,.48);
      });
      this.ropeRingGroup.rotation.x = this.elapsed * 0.48;
      this.nopeHaloGroup.rotation.x = -this.elapsed * 0.22;
    }

    const orbPulse = 1 + 0.06 * Math.sin(this.elapsed * 2.6);
    this.inputNode.scale.setScalar(orbPulse);
    this.outputNode.scale.setScalar(orbPulse + this.liveBurstFlash * 0.22);

    this.renderer.render(this.scene, this.camera);

    this.labelFrameCounter++;
    if (this.labelFrameCounter % 2 === 0) {
      this.projectLabels();
    }
  };

  public dispose() {
    this.disposed = true;
    cancelAnimationFrame(this.rafId);
    const cleanup = (this as unknown as { _cleanup?: () => void })._cleanup;
    if (cleanup) cleanup();
    this.controls.dispose();
    this.signal.dispose();
    this.scene.traverse(obj=>{
      if (obj instanceof THREE.Mesh || obj instanceof THREE.Line || obj instanceof THREE.Points || obj instanceof THREE.Sprite) {
        obj.geometry.dispose();
        for(const mat of [obj.material].flat()) {
          mat.map?.dispose();
          mat.dispose();
        }
      }
    });
    this.renderer.dispose();
    if (this.renderer.domElement.parentElement === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}
