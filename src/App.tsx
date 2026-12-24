import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ZoomIn,
  ZoomOut,
  Maximize2,
  RotateCcw,
  Scan, Minimize2,
  MousePointerClick,
  Compass,
} from 'lucide-react';
import { LLM_LAYERS } from './data/architecture';
import { journey } from './data/journey';
import { Walkthrough } from './components/Walkthrough';
import { SCENARIOS, VISION_PRESETS, TraceToken, VisionPreset } from './data/scenarios';
import {
  CameraPreset,
  DFlashPhase,
  GlimmerSceneEngine,
  HoverInfo,
  ScreenLabel,
  ViewMode,
} from './engine/GlimmerScene';
import {
  LiveEndpointConfig,
  LiveProbeResult,
  LiveTelemetry,
  probeLiveEndpoint,
  streamLiveCompletion,
} from './services/liveInference';
import { TopBar } from './components/TopBar';
import { RightInspector } from './components/RightInspector';
import { PlaybackDock, StepGranularity } from './components/PlaybackDock';
import { ParametersView } from './components/ParametersView';
import { DeepInspectorModal, DeepModalTab } from './components/DeepInspectorModal';
import { FieldGuideModal } from './components/FieldGuideModal';
import { LiveConfigModal } from './components/LiveConfigModal';

const letters: Record<string,string> = {vision_wing:'a',decoder_spine:'b',dflash_chamber:'c'};

const cameraOptions: [CameraPreset, string][] = [
  ['overview','Overview'], ['spine','52L Spine'], ['dflash','DFlash-2'], ['vision','Vision'], ['top','Top'],
];

export default function App() {
  const canvasHostRef = useRef<HTMLDivElement>(null);
  const engineRef = useRef<GlimmerSceneEngine | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const [emphasis,setEmphasis] = useState('');
  useEffect(()=>{ engineRef.current?.emphasize(emphasis) },[emphasis]);
  const [viewMode, setViewMode] = useState<ViewMode>('model');
  const pendingPreset = useRef<CameraPreset|null>(null);
  const [focus, setFocus] = useState(false);
  const [cameraPreset, setCameraPreset] = useState<CameraPreset>('overview');
  const [activeLayerIndex, setActiveLayerIndex] = useState(3);
  const [onlyThisLayer, setOnlyThisLayer] = useState(false);
  const [inspectorCollapsed, setInspectorCollapsed] = useState(window.innerWidth < 1000);
  useEffect(()=>{
    const mq=matchMedia('(max-width:999px)');
    const update=()=>setInspectorCollapsed(mq.matches);
    mq.addEventListener('change',update);
    return ()=>mq.removeEventListener('change',update);
  },[]);
  const [showLabels, setShowLabels] = useState(true);
  const [reduceMotion, setReduceMotion] = useState(matchMedia('(prefers-reduced-motion: reduce)').matches);

  const [scenarioIndex, setScenarioIndex] = useState(0);
  const [activeTokenIndex, setActiveTokenIndex] = useState(5);
  const [playing, setPlaying] = useState(!reduceMotion);
  const [speed, setSpeed] = useState(1);
  const [stepMode, setStepMode] = useState<StepGranularity>('stage');
  const [dflashPhase, setDflashPhase] = useState<DFlashPhase>('auto');
  const [visionPreset, setVisionPreset] = useState<VisionPreset['id']>('code_ui');

  const [deepModalTab, setDeepModalTab] = useState<DeepModalTab | null>(null);
  const [deepModalTensorId, setDeepModalTensorId] = useState<string | undefined>(undefined);
  const [fieldGuideOpen, setFieldGuideOpen] = useState(false);
  const [liveConfigOpen, setLiveConfigOpen] = useState(false);
  const [hoverInfo, setHoverInfo] = useState<HoverInfo | null>(null);
  const [labels, setLabels] = useState<ScreenLabel[]>([]);

  const [liveMode, setLiveMode] = useState(false);
  const [liveConfig, setLiveConfig] = useState<LiveEndpointConfig>({
    baseUrl: 'http://127.0.0.1:8000/v1',
    model: 'muse-glimmer-1.5-30b',
    temperature: 0.6,
    maxTokens: 256,
    imageDataUrl: null,
  });
  const [probeResult, setProbeResult] = useState<LiveProbeResult | null>(null);
  const [probing, setProbing] = useState(false);
  const [livePrompt, setLivePrompt] = useState('');
  const [liveTokens, setLiveTokens] = useState<TraceToken[]>([]);
  const [liveTelemetry, setLiveTelemetry] = useState<LiveTelemetry>({
    ttftMs: null,
    tokensPerSec: 0,
    totalGenerated: 0,
    burstEvents: 0,
    lastChunkDeltaMs: null,
    status: 'idle',
  });

  const scenario = SCENARIOS[scenarioIndex];
  const activeTokens = liveMode && liveTokens.length > 0 ? liveTokens : scenario.tokens;
  const safeTokenIndex = Math.min(activeTokenIndex, Math.max(0, activeTokens.length - 1));
  const activeToken = activeTokens[safeTokenIndex] ?? scenario.tokens[0];

  const currentCycle = useMemo(() => {
    const cIdx = activeToken.draftCycle ?? 0;
    return scenario.dflashCycles[cIdx] ?? scenario.dflashCycles[0] ?? null;
  }, [activeToken.draftCycle, scenario]);

  const stages = useMemo(()=>journey(viewMode,activeToken,LLM_LAYERS[activeLayerIndex],
    VISION_PRESETS[visionPreset],currentCycle),[viewMode,activeToken,activeLayerIndex,visionPreset,currentCycle]);
  const [stageIndex,setStageIndex]=useState(0);
  const position=Math.min(stageIndex,stages.length-1);
  const guided = stepMode==='stage' && !liveMode && position>=0;
  const stage = guided ? stages[position] : undefined;
  const closeUp=stage?.op==='local'||stage?.op==='global';
  const marker = useRef<HTMLDivElement>(null);
  const scrubber = useRef<HTMLInputElement>(null);
  const elapsed = useRef(0);
  useEffect(() => { if (!deepModalTab) setDeepModalTensorId(undefined); }, [deepModalTab]);
  const suspended=!!deepModalTab || fieldGuideOpen || liveConfigOpen;
  const [returnLayer,setReturnLayer]=useState<number|null>(null);

  const guidePosition=useRef<number|null>(null);
  guidePosition.current=guided && viewMode==='model' ? position : null;
  const seek = useCallback((fraction:number)=>{
    elapsed.current=fraction;
    engineRef.current?.seek(fraction);
    if(scrubber.current) {
      scrubber.current.value=String(Math.round(fraction*1000));
      scrubber.current.style.setProperty('--played',fraction*100+'%');
    }
  },[]);
  const chooseStage=useCallback((index:number)=>{
    setPlaying(false);
    setStageIndex(index);
    seek(1);
  },[seek]);

  const advance=useCallback((direction:number,automatic=false)=>{
    let next=position+direction;
    if(next<0 || next>=stages.length){
      if(viewMode==='model'){
        const tokenIndex=(safeTokenIndex+direction+activeTokens.length)%activeTokens.length;
        setActiveTokenIndex(tokenIndex);
        next=direction===1 ? 0 : journey('model',activeTokens[tokenIndex],LLM_LAYERS[activeLayerIndex],
          VISION_PRESETS[visionPreset],currentCycle).length-1;
      } else {
        if(automatic){setPlaying(false);return;}
        next=direction===1 ? 0 : stages.length-1;
      }
    }
    setStageIndex(next);
    seek(automatic?0:1);
  },[position,stages.length,viewMode,activeTokens,safeTokenIndex,activeLayerIndex,visionPreset,currentCycle,seek]);

  useEffect(()=>{
    if(!stage || !playing || suspended) return;
    if(elapsed.current>=1) seek(0);
    let last=performance.now(), frame=0;
    const run=(now:number)=>{
      const dt=Math.max(0,Math.min(250,now-last));
      last=now;
      if(!document.hidden) seek(Math.min(1,elapsed.current+dt*speed/(stage.duration*1000)));
      if(elapsed.current>=1) advance(1,true);
      else frame=requestAnimationFrame(run);
    };
    frame=requestAnimationFrame(run);
    return ()=>cancelAnimationFrame(frame);
  },[stage,playing,suspended,advance,seek,speed]);

  const probeNumber = useRef(0);
  const handleProbe = async (url: string) => {
    const number = ++probeNumber.current;
    setProbing(true);
    const result = await probeLiveEndpoint(url);
    if (number !== probeNumber.current) return;
    setProbeResult(result);
    setProbing(false);
  };

  useEffect(() => {
    const host = canvasHostRef.current;
    if (!host) return;
    const engine = new GlimmerSceneEngine(host, {
      onSelectStage: chooseStage,
      onSelectLayer: (idx) => {
        setReturnLayer(guidePosition.current);
        setPlaying(false);
        setHoverInfo(null);
        setActiveLayerIndex(idx);
        setViewMode('layer');
      },
      onSelectView: (v) => {
        setHoverInfo(null);
        setViewMode(v);
      },
      onSelectTensor: (tensorId) => {
        setHoverInfo(null);
        setDeepModalTensorId(tensorId);
        setDeepModalTab('weights');
      },
      onHoverChange: (info) => setHoverInfo(info),
      onLabelsUpdate: (lbls) => setLabels(lbls),
    });
    engineRef.current = engine;
    return () => {
      engine.dispose();
      engineRef.current = null;
    };
  }, []);

  useEffect(()=>{
    const engine=engineRef.current;
    engine?.setOperation(stage?.op,marker.current??undefined);
    seek(elapsed.current);
  },[stage?.op,seek]);

  useEffect(() => {
    setEmphasis('');
    engineRef.current?.setViewMode(viewMode);
    if (viewMode !== 'layer') setReturnLayer(null);
    if(viewMode==='model' && returnLayer!==null){
      setStageIndex(returnLayer);
      seek(1);
      setPlaying(false);
    } else {
      setStageIndex(0);
      seek(playing ? 0 : 1);
    }
    if (viewMode === 'layer' && stepMode!=='stage') setPlaying(false);
    if(window.innerWidth < 1000) setInspectorCollapsed(true);
    if (viewMode === 'model') {
      setCameraPreset(pendingPreset.current ?? 'overview');
      if(pendingPreset.current) engineRef.current?.flyToPreset(pendingPreset.current);
      pendingPreset.current = null;
    }
    else if (viewMode === 'dflash') setCameraPreset('dflash');
    else if (viewMode === 'vision') setCameraPreset('vision');
  }, [viewMode]);

  useEffect(() => {
    engineRef.current?.setInspectorInset(focus || inspectorCollapsed || window.innerWidth < 1000 ? 0 : 360, focus);
  }, [inspectorCollapsed, focus]);

  useEffect(() => {
    engineRef.current?.setActiveLayer(activeLayerIndex);
  }, [activeLayerIndex]);

  useEffect(() => {
    engineRef.current?.setOnlyThisLayer(onlyThisLayer);
  }, [onlyThisLayer]);

  useEffect(() => {
    engineRef.current?.setPlaying(playing && !suspended);
  }, [playing,suspended]);

  useEffect(() => {
    engineRef.current?.setSpeed(speed);
  }, [speed]);

  useEffect(() => {
    engineRef.current?.setReduceMotion(reduceMotion);
  }, [reduceMotion]);

  useEffect(() => {
    engineRef.current?.setDFlashPhase(dflashPhase);
  }, [dflashPhase]);

  useEffect(() => {
    const showV =
      viewMode === 'vision' ||
      (liveMode ? Boolean(liveConfig.imageDataUrl) : scenario.hasVision);
    engineRef.current?.setShowVisionFlow(showV);
  }, [viewMode, liveMode, liveConfig.imageDataUrl, scenario.hasVision]);

  useEffect(() => {
    engineRef.current?.setVisionPreset(visionPreset);
  }, [visionPreset]);

  useEffect(() => {
    const nextTxt = activeToken.topNext[0]?.text ?? '…';
    engineRef.current?.setTokenLabels(activeToken.text, nextTxt, currentCycle);
  }, [activeToken, currentCycle]);

  const handleSelectScenario = (idx: number) => {
    setStageIndex(0);
    seek(playing?0:1);
    setScenarioIndex(idx);
    const sc = SCENARIOS[idx];
    setActiveTokenIndex(sc.hasVision ? 0 : Math.min(5, sc.tokens.length - 1));
    if (sc.visionPreset) {
      setVisionPreset(sc.visionPreset.id);
    }
  };

  useEffect(() => {
    if (stepMode==='stage' || !playing || liveMode || viewMode === 'parameters' || deepModalTab || fieldGuideOpen || liveConfigOpen) return;
    const intervalMs = Math.max(450, Math.round(1850 / speed));
    const id = window.setInterval(() => {
      if (stepMode === 'layer') {
        setActiveLayerIndex((prev) => (prev + 1) % 52);
      } else if (stepMode === 'dflash') {
        setActiveTokenIndex((prev) => (prev + 4) % scenario.tokens.length);
        engineRef.current?.triggerLiveBurst();
      } else {
        setActiveTokenIndex((prev) => {
          const next = (prev + 1) % scenario.tokens.length;
          if (scenario.tokens[next]?.kind === 'draft_accepted') {
            engineRef.current?.triggerLiveBurst();
          }
          return next;
        });
      }
    }, intervalMs);
    return () => window.clearInterval(id);
  }, [playing, liveMode, viewMode, speed, stepMode, scenario.tokens, deepModalTab, fieldGuideOpen, liveConfigOpen]);

  const handleStepNext = useCallback(() => {
    if(guided) return advance(1);
    if (stepMode === 'layer') {
      setActiveLayerIndex((i) => (i + 1) % 52);
    } else if (stepMode === 'dflash') {
      setActiveTokenIndex((i) => (i + 4) % activeTokens.length);
      engineRef.current?.triggerLiveBurst();
    } else {
      setActiveTokenIndex((i) => (i + 1) % activeTokens.length);
    }
  }, [stepMode, viewMode, activeTokens.length, guided, advance]);

  const handleStepPrev = useCallback(() => {
    if(guided) return advance(-1);
    if (stepMode === 'layer') {
      setActiveLayerIndex((i) => (i - 1 + 52) % 52);
    } else if (stepMode === 'dflash') {
      setActiveTokenIndex((i) => (i + activeTokens.length - (4 % activeTokens.length)) % activeTokens.length);
    } else {
      setActiveTokenIndex((i) => (i - 1 + activeTokens.length) % activeTokens.length);
    }
  }, [stepMode, viewMode, activeTokens.length, guided, advance]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.altKey || e.ctrlKey || e.metaKey) return;
      const tag = (e.target as HTMLElement)?.tagName;
      if (e.key !== 'Escape' && (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || deepModalTab || fieldGuideOpen || liveConfigOpen)) return;
      if(tag==='BUTTON' && e.code==='Space' && (e.target as Element).matches(':focus-visible')) return;

      if (e.code === 'Space') {
        e.preventDefault();
        setPlaying((p) => !p);
      } else if (e.key === 'ArrowRight') {
        setPlaying(false);
        handleStepNext();
      } else if (e.key === 'ArrowLeft') {
        setPlaying(false);
        handleStepPrev();
      } else if (e.key.toLowerCase() === 'f' && viewMode !== 'parameters') {
        setFocus(f=>!f);
      } else if (e.key === 'r' || e.key === 'R') {
        resetCamera();
      } else if (e.key === 'l' || e.key === 'L') {
        setShowLabels((s) => !s);
      } else if (e.key === 'i' || e.key === 'I') {
        setInspectorCollapsed((c) => !c);
      } else if (e.key === 'o' || e.key === 'O') {
        setOnlyThisLayer((o) => !o);
      } else if (e.key === '?') {
        setFieldGuideOpen((o) => !o);
      } else if (e.key === 'Escape') {
        if (deepModalTab) setDeepModalTab(null);
        else if (fieldGuideOpen) setFieldGuideOpen(false);
        else if (liveConfigOpen) setLiveConfigOpen(false);
        else if (focus) setFocus(false);
        else if (viewMode !== 'model') setViewMode('model');
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleStepNext, handleStepPrev, deepModalTab, fieldGuideOpen, liveConfigOpen, viewMode, focus]);

  const handleToggleLiveMode = () => {
    if (!liveMode) {
      setLiveMode(true);
      handleProbe(liveConfig.baseUrl);
    } else {
      abortRef.current?.abort();
      setLiveMode(false);
    }
  };

  const handleSendLivePrompt = () => {
    const prompt = livePrompt.trim();
    if (!prompt) return;
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setLiveTokens([]);
    setActiveTokenIndex(0);
    setPlaying(true);

    let tokenCount = 0;
    streamLiveCompletion({
      config: liveConfig,
      prompt,
      signal: ctrl.signal,
      onToken: (tok, tel) => {
        if (ctrl.signal.aborted) return;
        setLiveTokens((prev) => [...prev, tok]);
        setActiveTokenIndex(tokenCount++);
        setLiveTelemetry(tel);
        setActiveLayerIndex((prev) => (prev + 4) % 52);
        engineRef.current?.triggerLiveBurst();
      },
      onStatus: (tel) => {
        if (ctrl === abortRef.current) setLiveTelemetry(tel);
      },
    });
  };

  const handleStopLiveStream = () => {
    abortRef.current?.abort();
    setLiveTelemetry((prev) => ({ ...prev, status: 'idle' }));
  };

  useEffect(()=>{setEmphasis('')},[inspectorCollapsed,focus,showLabels]);
  const showInspector = () => {
    setPlaying(false);
    if(stage?.op==='local') setActiveLayerIndex(0);
    if(stage?.op==='global') setActiveLayerIndex(3);
    if(stage?.op==='stack'||stage?.op==='scores'||stage?.op==='readout') setActiveLayerIndex(51);
    if(viewMode==='dflash' && stage) setDflashPhase(stage.op as DFlashPhase);
    setStepMode(viewMode==='layer'?'layer':'token');
  };
  const showGuide = () => {
    setInspectorCollapsed(window.innerWidth<1000);
    setStepMode('stage');
    seek(playing?0:1);
    resetCamera();
  };

  const resetCamera = () => {
    setCameraPreset(viewMode === 'vision' || viewMode === 'dflash' ? viewMode : 'overview');
    engineRef.current?.resetView();
  };

  const handleCameraPreset = (preset: CameraPreset) => {
    setCameraPreset(preset);
    if(guided && (preset==='vision'||preset==='dflash')){
      setViewMode(preset);
      return;
    }
    if (viewMode !== 'model') {
      setViewMode('model');
      pendingPreset.current = preset;
      return;
    }
    engineRef.current?.flyToPreset(preset);
  };

  const layerSpec = LLM_LAYERS[activeLayerIndex];
  const stageLabel = stage ? `${position+1}/${stages.length} · ${stage.title}` :
    viewMode === 'layer'
      ? `${layerSpec.label} · ${
          layerSpec.attentionType === 'full_attention'
            ? 'Global NoPE (1M)'
            : 'Local SWA-2048 (RoPE)'
        }`
      : viewMode === 'dflash'
        ? `DFlash-2 · Block-16 Diffusion · ${currentCycle?.acceptedCount ?? 8}/15 accepted`
        : viewMode === 'vision'
          ? `ViT-G/14 · 50L → 2×2 Merge → 6,656`
          : `${layerSpec.label} · ${
              activeToken.kind === 'draft_accepted'
                ? `DFlash-2 Burst #${activeToken.draftSlot}`
                : activeToken.kind === 'vision'
                  ? 'Perception Visual Injection'
                  : 'Residual Spine Flow'
            }`;

  const toggleFullscreen = () => {
    if (!document.fullscreenElement) {
      document.documentElement.requestFullscreen?.().catch(() => {});
    } else {
      document.exitFullscreen?.().catch(() => {});
    }
  };

  return (
    <div className={focus ? 'atlas-shell focused' : 'atlas-shell'} data-view={viewMode} data-guided={guided} data-collapsed={inspectorCollapsed}>
      {focus && <button className="btn-ghost leave-focus" onClick={()=>setFocus(false)} title="Exit focus mode (F)">
        <Minimize2 size={15}/> Exit focus
      </button>}
      <div
        className="figure-canvas"
        ref={canvasHostRef}
        style={{
          position: 'fixed',
          inset: 0,
          zIndex: 1,
        }}
      />

      {stage && <div ref={marker} className="signal-marker" aria-hidden="true">
        <i/><span><b>{position+1}</b><em>{stage.caption}</em></span>
      </div>}

      {/* 3D Projected Research-Figure Callouts */}
      {showLabels &&
        viewMode !== 'parameters' &&
        labels
          .filter((l) => l.visible)
          .map((lbl) => (
            <button
              key={lbl.id}
              onClick={() => {
                if (!lbl.action) return;
                if (lbl.action.type === 'layer') {
                  setReturnLayer(guidePosition.current);
                  setPlaying(false);
                  setActiveLayerIndex(lbl.action.index);
                  setViewMode('layer');
                } else if (lbl.action.type === 'view') {
                  if (lbl.action.view === viewMode) resetCamera();
                  else setViewMode(lbl.action.view);
                } else if (lbl.action.type === 'tensor') {
                  setDeepModalTensorId(lbl.action.tensorId);
                  setDeepModalTab('weights');
                }
              }}
              onPointerEnter={()=>viewMode==='model' && setEmphasis(letters[lbl.id] ?? '')}
              onPointerLeave={()=>setEmphasis('')}
              data-highlight={emphasis !== '' && emphasis === letters[lbl.id]}
              data-id={lbl.id} tabIndex={lbl.clickable ? 0 : -1} className={`scene-label ${lbl.clickable ? 'clickable' : ''}`}
              style={{ left: lbl.x, top: lbl.y, '--ink':lbl.color } as React.CSSProperties}
            >
              {letters[lbl.id] && viewMode==='model' ? <i className="plate-letter">{letters[lbl.id]}</i> :
                <span className="scene-label-dot" style={{ background: lbl.color }} />}
              <span>{lbl.text}</span>
              {lbl.badge && <span className="scene-label-badge">{lbl.badge}</span>}
            </button>
          ))}

      {/* 3D Hover Editorial Marginalia Tooltip */}
      {hoverInfo && viewMode !== 'parameters' && (
        <div
          className="glass-panel"
          style={{
            position: 'fixed',
            left: Math.min(window.innerWidth - 300, hoverInfo.x + 16),
            top: Math.max(66, hoverInfo.y - 18),
            zIndex: 45,
            padding: '8px 12px',
            borderRadius: 9,
            pointerEvents: 'none',
            maxWidth: 292,
            borderColor: `${hoverInfo.color}66`,
            background: '#fffdf6',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
            <span style={{ fontSize: 12, fontWeight: 600, color: hoverInfo.color }}>
              {hoverInfo.title}
            </span>
            {hoverInfo.badge && (
              <span className="mono" style={{ fontSize: 9.5, color: 'var(--text-muted)' }}>
                {hoverInfo.badge}
              </span>
            )}
          </div>
          <div className="mono" style={{ fontSize: 10.5, color: 'var(--text-secondary)', marginTop: 3 }}>
            {hoverInfo.subtitle}
          </div>
        </div>
      )}

      <TopBar
        viewMode={viewMode}
        onChangeView={(v) => v === viewMode ? resetCamera() : setViewMode(v)}
        liveMode={liveMode}
        onToggleLive={handleToggleLiveMode}
        onOpenLiveConfig={() => setLiveConfigOpen(true)}
        onOpenFieldGuide={() => setFieldGuideOpen(true)}
        showLabels={showLabels}
        onToggleLabels={() => setShowLabels((s) => !s)}
        reduceMotion={reduceMotion}
        onToggleReduceMotion={() => setReduceMotion((r) => !r)}
      />

      {viewMode !== 'parameters' && (
        <section className="heading">
          <div className="eyebrow">{{
            model:closeUp?'Fig. 1b  /  First four layers':'Fig. 1  /  Model architecture', layer:'Fig. 2  /  Decoder layer', dflash:'Fig. 3  /  Speculative decoding', vision:'Fig. 4  /  Vision encoder'
          }[viewMode]}</div>
          <h1>{{
            model:closeUp?'Attention range':<>Muse Glimmer 1.5 <small>30B</small></>,
            layer:<>{layerSpec.label} · {layerSpec.attentionType==='full_attention'?'Global NoPE':'Local SWA'}</>,
            dflash:'DFlash-2',vision:'ViT-G/14'
          }[viewMode]}</h1>
          <div className="specs">{({
            model:closeUp?['8,192 positions','512 per block']:['29.78B parameters','52 layers','1M context'],
            layer:['32Q / 2KV','Gated attention','SwiGLU 19,968'],
            dflash:['2.77B','Block-16','Rank-256 selector'],
            vision:['1.92B','50 layers','2×2 merge']
          }[viewMode]).map(spec=><span key={spec}>{spec}</span>)}</div>
        </section>
      )}

      {/* Unified Bottom Canvas Controls Bar */}
      {viewMode !== 'parameters' && (
        <div className="cameras"
          style={{
            position: 'fixed',
            bottom: 154,
            left: 22,
            right: inspectorCollapsed ? 24 : 384,
            zIndex: 25,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 12,
            pointerEvents: 'none',
            transition: 'right 0.2s ease',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, pointerEvents: 'auto', minWidth: 0 }}>
            {closeUp ? (
              <div className="preset-list compare">
                <button className="btn-ghost" onClick={()=>chooseStage(0)}>Overview</button>
                {stages.map((s,i)=>s.op==='local'||s.op==='global'?<button className={'btn-ghost '+(i===position?'active':'')} key={s.op} onClick={()=>chooseStage(i)}>{s.op==='local'?'Local':'Global'}</button>:null)}
              </div>
            ) : viewMode === 'layer' ? (
              <>
                {returnLayer!==null && <button className="btn-ghost" onClick={()=>setViewMode('model')}>← Back to token</button>}
                <button
                  onClick={() => setOnlyThisLayer((o) => !o)}
                  className={`btn-ghost ${onlyThisLayer ? 'active' : ''}`}
                >
                  <span
                    style={{
                      width: 7.5,
                      height: 7.5,
                      borderRadius: 99,
                      background: onlyThisLayer ? '#ae4323' : '#706757',
                    }}
                  />
                  Isolate layer
                </button>
                <span
                  className="mono"
                  style={{
                    fontSize: 10.5,
                    color: 'var(--text-muted)',
                    whiteSpace: 'nowrap',
                    overflow: 'hidden',
                    textOverflow: 'ellipsis',
                  }}
                >
                  Scroll out or Esc to return
                </span>
              </>
            ) : (
              <>
                <select className="camera-select btn-ghost" value={cameraPreset} aria-label="Camera preset"
                  onChange={e=>handleCameraPreset(e.target.value as CameraPreset)}>
                  {cameraOptions.map(([id,label])=><option key={id} value={id}>{label}</option>)}
                </select>
                <div className="preset-list"
                  style={{
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: 2,
                    padding: 3,
                    borderRadius: 9,
                    background: 'rgba(255,252,244, 0.92)',
                    border: '1px solid var(--border-subtle)',
                    boxShadow: '0 2px 10px rgba(27,25,23,0.05)',
                    flexShrink: 0,
                  }}
                >
                  <Compass size={13} color="#706757" style={{ margin: '0 3px 0 5px' }} />
                  {cameraOptions.map(([id, label]) => (
                    <button
                      key={id}
                      onClick={() => handleCameraPreset(id)}
                      className={`btn-ghost ${cameraPreset === id ? 'active' : ''}`}
                      style={{ padding: '4px 8px', fontSize: 11, border: 'none' }}
                    >
                      {label}
                    </button>
                  ))}
                </div>
                <span
                  className="mono hide-narrow-hint"
                  style={{
                    fontSize: 10.5,
                    color: 'var(--text-muted)',
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: 5,
                    whiteSpace: 'nowrap',
                    overflow: 'hidden',
                    textOverflow: 'ellipsis',
                  }}
                >
                  <MousePointerClick size={12} style={{ flexShrink: 0 }} /> Drag to orbit · Click to inspect
                </span>
              </>
            )}
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 5, pointerEvents: 'auto', flexShrink: 0 }}>
            <button className="btn-ghost" onClick={()=>setFocus(true)} title="Focus mode (F)"><Scan size={14}/></button>
            <button
              className="btn-ghost"
              style={{ padding: '5.5px 7.5px' }}
              onClick={() => engineRef.current?.zoomBy(1.22)}
              title="Zoom out"
            >
              <ZoomOut size={14} />
            </button>
            <button
              className="btn-ghost"
              style={{ padding: '5.5px 7.5px' }}
              onClick={() => engineRef.current?.zoomBy(0.82)}
              title="Zoom in"
            >
              <ZoomIn size={14} />
            </button>
            <button
              className="btn-ghost"
              style={{ padding: '5.5px 7.5px' }}
              onClick={() => resetCamera()}
              title="Reset camera (R)"
            >
              <RotateCcw size={14} />
            </button>
            {document.fullscreenEnabled && <button
              className="btn-ghost"
              style={{ padding: '5.5px 7.5px' }}
              onClick={toggleFullscreen}
              title="Fullscreen"
            >
              <Maximize2 size={14} />
            </button>}
          </div>
        </div>
      )}

      {guided && !inspectorCollapsed && <Walkthrough stages={stages} index={position} view={viewMode} token={activeToken}
        cycle={currentCycle} layer={activeLayerIndex} onSelect={chooseStage} onInspect={showInspector}
        onReplay={()=>{seek(0);setPlaying(true)}} onCollapse={()=>setInspectorCollapsed(true)}
        onLayer={idx=>{setReturnLayer(position);setActiveLayerIndex(idx);setPlaying(false);setViewMode('layer')}}/>}
      {guided && inspectorCollapsed && <div className="compact-guide">
        <div><button title="Previous stage" onClick={()=>{setPlaying(false);advance(-1)}}>←</button>
          <span>{position+1}/{stages.length}</span><strong>{stage?.title}</strong>
          <button title="Next stage" onClick={()=>{setPlaying(false);advance(1)}}>→</button></div>
        <p>{stage?.explanation}</p>
      </div>}
      {(!guided || inspectorCollapsed) && <RightInspector key={viewMode} onGuide={liveMode?undefined:showGuide} onEmphasis={setEmphasis}
        viewMode={viewMode}
        collapsed={inspectorCollapsed}
        onToggleCollapse={() => {
          if(guided && window.innerWidth<1000) showInspector();
          setInspectorCollapsed((c) => !c);
        }}
        activeToken={activeToken}
        activeLayerIndex={activeLayerIndex}
        onSelectLayer={(idx) => {setPlaying(false);setActiveLayerIndex(idx)}}
        onChangeView={(v) => v === viewMode ? resetCamera() : setViewMode(v)}
        currentCycle={currentCycle}
        dflashPhase={dflashPhase}
        onChangeDFlashPhase={(p) => setDflashPhase(p)}
        visionPreset={visionPreset}
        onChangeVisionPreset={(p) => setVisionPreset(p)}
        onOpenDeepModal={(tab) => setDeepModalTab(tab)}
      />}

      {viewMode === 'parameters' && (
        <ParametersView
          onJumpToLayer={(idx) => {
            setActiveLayerIndex(idx);
            setViewMode('layer');
          }}
          onJumpToView={(v) => setViewMode(v)}
          onInspectWeights={() => setDeepModalTab('weights')}
        />
      )}

      {viewMode !== 'parameters' && (
        <PlaybackDock
          scrubber={scrubber}
          onSeek={v=>{setPlaying(false);seek(v)}}
          scenarios={SCENARIOS}
          scenarioIndex={scenarioIndex}
          onSelectScenario={handleSelectScenario}
          tokens={liveMode ? liveTokens : activeTokens}
          activeTokenIndex={safeTokenIndex}
          onSelectToken={(idx) => {setPlaying(false);setActiveTokenIndex(idx);setStageIndex(0);seek(1)}}
          playing={playing}
          onTogglePlay={() => setPlaying((p) => !p)}
          speed={speed}
          onCycleSpeed={() => setSpeed((s) => (s === 0.5 ? 1 : s === 1 ? 2 : 0.5))}
          stepMode={stepMode}
          onChangeStepMode={(m) => {
            if(m==='stage') {
              showGuide();
              return;
            }
            setStepMode(m);
          }}
          onStepPrev={()=>{setPlaying(false);handleStepPrev()}}
          onStepNext={()=>{setPlaying(false);handleStepNext()}}
          onReset={() => {
            if(guided){setStageIndex(0);seek(0);resetCamera();return;}
            setActiveTokenIndex(0);
            setActiveLayerIndex(0);
            resetCamera();
          }}
          stageLabel={stageLabel}
          liveMode={liveMode}
          liveOnline={Boolean(probeResult?.online)}
          livePrompt={livePrompt}
          onChangeLivePrompt={setLivePrompt}
          onSendLivePrompt={handleSendLivePrompt}
          onStopLiveStream={handleStopLiveStream}
          onToggleLiveMode={handleToggleLiveMode}
          onOpenLiveConfig={() => setLiveConfigOpen(true)}
          liveTelemetry={liveTelemetry}
          liveImageAttached={Boolean(liveConfig.imageDataUrl)}
          onAttachLiveImage={(dataUrl) => setLiveConfig((c) => ({ ...c, imageDataUrl: dataUrl }))}
        />
      )}

      {deepModalTab && <DeepInspectorModal
        initialDomain={deepModalTensorId ? 'llm' : viewMode === 'vision' || viewMode === 'dflash' ? viewMode : 'llm'}
        tab={deepModalTab}
        onChangeTab={(t) => setDeepModalTab(t)}
        onClose={() => setDeepModalTab(null)}
        activeToken={activeToken}
        tokens={activeTokens}
        activeLayerIndex={activeLayerIndex}
        initialTensorId={deepModalTensorId}
      />}

      <FieldGuideModal
        open={fieldGuideOpen}
        onClose={() => setFieldGuideOpen(false)}
        onNavigate={(v, layerIdx) => {
          setFocus(false);
          if (typeof layerIdx === 'number') setActiveLayerIndex(layerIdx);
          setViewMode(v);
        }}
      />

      {liveConfigOpen && <LiveConfigModal
        open={liveConfigOpen}
        onClose={() => setLiveConfigOpen(false)}
        config={liveConfig}
        onUpdateConfig={config => {
          setLiveConfig(config);
          handleProbe(config.baseUrl);
        }}
        probeResult={probeResult}
        probing={probing}
        onProbe={handleProbe}
        liveMode={liveMode}
        onEnableLiveMode={() => setLiveMode(true)}
      />}
    </div>
  );
}
