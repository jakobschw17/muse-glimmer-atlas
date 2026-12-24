import React, { useMemo, useState } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  ArrowUpRight,
  Grid3X3,
  Activity,
  Layers,
  Zap,
  Eye,
  GitBranch,
  Table2,
  PanelRightClose,
  PanelRightOpen,
  FileText,
} from 'lucide-react';
import { DFLASH_TARGET_LAYER_IDS, LLM_LAYERS } from '../data/architecture';
import {
  DFlashCycle,
  synthesizeHiddenVector,
  TraceToken,
  VISION_PRESETS,
  VisionPreset,
} from '../data/scenarios';
import { DFlashPhase, ViewMode } from '../engine/GlimmerScene';

interface RightInspectorProps {
  onGuide?: ()=>void;
  onEmphasis: (letter:string)=>void;
  viewMode: ViewMode;
  collapsed: boolean;
  onToggleCollapse: () => void;
  activeToken: TraceToken;
  activeLayerIndex: number;
  onSelectLayer: (idx: number) => void;
  onChangeView: (v: ViewMode) => void;
  currentCycle: DFlashCycle | null;
  dflashPhase: DFlashPhase;
  onChangeDFlashPhase: (p: DFlashPhase) => void;
  visionPreset: VisionPreset['id'];
  onChangeVisionPreset: (p: VisionPreset['id']) => void;
  onOpenDeepModal: (tab: 'vector' | 'logits' | 'matrix_flow' | 'weights' | 'attention') => void;
}

const VectorMiniViz: React.FC<{
  vector: Float32Array;
  mode: 'peaks' | 'grid';
}> = ({ vector, mode }) => {
  if (mode === 'grid') {
    const cells = Array.from(vector.slice(0, 128));
    return (
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(16, 1fr)',
          gap: 2,
          padding: 5,
          background: '#f3ede1',
          borderRadius: 7,
          border: '1px solid var(--border-subtle)',
        }}
      >
        {cells.map((v, idx) => {
          const mag = Math.min(1, Math.abs(v) / 1.45);
          const bg =
            v >= 0
              ? `rgba(49,95,117, ${0.14 + mag * 0.86})`
              : `rgba(176,67,34, ${0.14 + mag * 0.86})`;
          return (
            <div
              key={idx}
              style={{
                height: 8,
                borderRadius: 1.5,
                background: bg,
              }}
            />
          );
        })}
      </div>
    );
  }

  const bars = Array.from(vector.slice(0, 64));
  return (
    <div className="vector-plot"
      style={{
        height: 72,
        display: 'flex',
        alignItems: 'center',
        gap: 1.5,
        padding: '4px 6px',
        background: '#f3ede1',
        borderRadius: 7,
        border: '1px solid var(--border-subtle)',
        position: 'relative',
      }}
    >
      <div
        style={{
          position: 'absolute',
          left: 0,
          right: 0,
          top: '50%',
          height: 1,
          background: 'rgba(70,50,24, 0.16)',
        }}
      />
      {bars.map((v, i) => {
        const h = Math.min(30, Math.max(2, Math.abs(v) * 25));
        const pos = v >= 0;
        return (
          <div
            key={i}
            style={{
              flex: 1,
              height: '100%',
              display: 'flex',
              flexDirection: 'column',
              justifyContent: 'center',
              alignItems: 'center',
            }}
          >
            <div
              style={{
                width: '100%',
                height: h,
                borderRadius: 1,
                background: pos ? '#315f75' : '#b14d2c',
                transform: pos ? `translateY(-${h / 2}px)` : `translateY(${h / 2}px)`,
              }}
            />
          </div>
        );
      })}
    </div>
  );
};

export const RightInspector: React.FC<RightInspectorProps> = ({
  onEmphasis,onGuide,
  viewMode,
  collapsed,
  onToggleCollapse,
  activeToken,
  activeLayerIndex,
  onSelectLayer,
  onChangeView,
  currentCycle,
  dflashPhase,
  onChangeDFlashPhase,
  visionPreset,
  onChangeVisionPreset,
  onOpenDeepModal,
}) => {
  const [vecVizMode, setVecVizMode] = useState<'peaks' | 'grid'>('peaks');
  const [layerGridOpen, setLayerGridOpen] = useState(false);
  const [selectedSlot, setSelectedSlot] = useState(1);

  const layerSpec = LLM_LAYERS[activeLayerIndex];
  const vector = useMemo(
    () => synthesizeHiddenVector(activeToken.tokenId, activeLayerIndex, 128),
    [activeToken.tokenId, activeLayerIndex]
  );

  if (viewMode === 'parameters') return null;

  if (collapsed) {
    return (
      <button
        onClick={onToggleCollapse}
        className="glass-panel"
        style={{
          position: 'fixed',
          top: 90,
          right: 20,
          zIndex: 30,
          padding: '8px 12px',
          borderRadius: 10,
          color: 'var(--text-primary)',
          display: 'flex',
          alignItems: 'center',
          gap: 7,
          cursor: 'pointer',
          fontSize: 12,
        }}
        title="Expand Inspector (I)"
      >
        <PanelRightOpen size={14} color="#ae4323" />
        <span>Inspector</span>
      </button>
    );
  }

  const slotData = currentCycle?.slots[selectedSlot] ?? currentCycle?.slots[1] ?? null;

  return (
    <aside
      className="glass-panel" data-view={viewMode}
      style={{
        position: 'fixed',
        top: 88,
        right: 20,
        maxHeight: 'calc(100vh - 242px)',
        width: 340,
        borderRadius: 12,
        zIndex: 30,
        display: 'flex',
        flexDirection: 'column',
        overflow: 'hidden',
      }}
    >
      {/* Editorial Inspector Header */}
      <div
        style={{
          padding: '16px 19px',
          borderBottom: '1px solid var(--border-subtle)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          background: 'rgba(234,226,209, 0.5)',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          {viewMode === 'model' && <Activity size={18} color="#ae4323" />}
          {viewMode === 'layer' && <Layers size={14} color="#315f75" />}
          {viewMode === 'dflash' && <Zap size={14} color="#873e57" />}
          {viewMode === 'vision' && <Eye size={14} color="#306a55" />}
          <span className="display-font" style={{ fontSize: 15, fontWeight: 600, color: '#28251f' }}>
            {viewMode === 'model' && 'Token inspector'}
            {viewMode === 'layer' && 'Layer Anatomy'}
            {viewMode === 'dflash' && 'DFlash-2 Speculative'}
            {viewMode === 'vision' && 'ViT-G/14 Perception'}
          </span>
        </div>
        {onGuide && <button className="return-guide" onClick={onGuide}>Walkthrough</button>}
        <button
          onClick={onToggleCollapse}
          style={{
            background: 'transparent',
            border: 'none',
            color: 'var(--text-muted)',
            cursor: 'pointer',
            display: 'flex',
            padding: 3,
          }}
          title="Collapse Inspector (I)"
        >
          <PanelRightClose size={15} />
        </button>
      </div>

      {/* Scrollable Body */}
      <div
        style={{
          flex: 1,
          overflowY: 'auto',
          padding: '18px 19px',
          display: 'flex',
          flexDirection: 'column',
          gap: 15,
        }}
      >
        {/* ==================== MODEL VIEW INSPECTOR ==================== */}
        {viewMode === 'model' && (
          <>
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span className="eyebrow">Active Token</span>
                <span
                  className="mono"
                  style={{
                    fontSize: 10,
                    padding: '2px 7px',
                    borderRadius: 5,
                    background:
                      activeToken.kind === 'draft_accepted'
                        ? 'var(--mulberry-soft)'
                        : activeToken.kind === 'vision'
                          ? 'var(--sage-soft)'
                          : activeToken.kind === 'bonus' || activeToken.kind === 'generated'
                            ? 'var(--terracotta-soft)'
                            : 'var(--cobalt-soft)',
                    color:
                      activeToken.kind === 'draft_accepted'
                        ? '#873e57'
                        : activeToken.kind === 'vision'
                          ? '#306a55'
                          : activeToken.kind === 'bonus' || activeToken.kind === 'generated'
                            ? '#ae4323'
                            : '#315f75',
                    fontWeight: 500,
                  }}
                >
                  {activeToken.kind === 'draft_accepted'
                    ? `DFlash-2 #${activeToken.draftSlot}`
                    : activeToken.kind === 'bonus'
                      ? 'Target Bonus'
                      : activeToken.kind === 'vision'
                        ? 'Visual Token'
                        : activeToken.kind === 'generated'
                          ? 'Generated'
                          : 'Prompt'}
                </span>
              </div>
              <div
                style={{
                  marginTop: 4,
                  display: 'flex',
                  alignItems: 'baseline',
                  gap: 10,
                }}
              >
                <span
                  className="mono"
                  style={{ fontSize: 25, fontWeight: 600, color: '#28251f', letterSpacing: '-0.02em' }}
                >
                  {activeToken.text.trim() || '␣'}
                </span>
                <span className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                  ID {activeToken.tokenId.toLocaleString()}
                </span>
              </div>
            </div>

            {/* 6,656-dim Residual Vector */}
            <div>
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  marginBottom: 6,
                }}
              >
                <span style={{ fontSize: 12, fontWeight: 500, color: 'var(--text-secondary)' }}>
                  Simulated vector · {layerSpec.label}
                </span>
                <button
                  onClick={() => onOpenDeepModal('vector')}
                  style={{
                    background: 'transparent',
                    border: 'none',
                    color: '#315f75',
                    fontSize: 11,
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: 3,
                    cursor: 'pointer',
                    fontWeight: 500,
                  }}
                  className="mono"
                >
                  6,656 dims <ArrowUpRight size={12} />
                </button>
              </div>
              <VectorMiniViz vector={vector} mode={vecVizMode} />
              <div
                style={{
                  marginTop: 6,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  fontSize: 10.5,
                  color: 'var(--text-muted)',
                }}
              >
                <div style={{ display: 'flex', gap: 10 }}>
                  <span>
                    <span style={{ color: '#315f75' }}>●</span> Positive
                  </span>
                  <span>
                    <span style={{ color: '#ae4323' }}>●</span> Negative
                  </span>
                </div>
                <button
                  onClick={() => setVecVizMode((m) => (m === 'peaks' ? 'grid' : 'peaks'))}
                  style={{
                    background: '#eee7d9',
                    border: '1px solid var(--border-subtle)',
                    borderRadius: 5,
                    padding: '2px 7px',
                    color: 'var(--text-secondary)',
                    fontSize: 10.5,
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: 4,
                    cursor: 'pointer',
                  }}
                >
                  {vecVizMode === 'peaks' ? <Grid3X3 size={11} /> : <Activity size={11} />}
                  {vecVizMode === 'peaks' ? 'Matrix' : 'Peaks'}
                </button>
              </div>
            </div>

            {/* Softcapped Next-Token Probabilities */}
            <div style={{ paddingTop: 10, borderTop: '1px solid var(--border-subtle)' }}>
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  marginBottom: 8,
                }}
              >
                <span style={{ fontSize: 12, fontWeight: 500, color: 'var(--text-secondary)' }}>
                  Next token probabilities
                </span>
                <button
                  onClick={() => onOpenDeepModal('logits')}
                  style={{
                    background: 'transparent',
                    border: 'none',
                    color: '#ae4323',
                    cursor: 'pointer',
                    display: 'flex',
                  }}
                  title="Explore softcapping & temperature"
                >
                  <ArrowUpRight size={14} />
                </button>
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 7 }}>
                {activeToken.topNext.slice(0, 4).map((cand, idx) => (
                  <div
                    key={idx}
                    style={{
                      display: 'grid',
                      gridTemplateColumns: '74px 1fr 42px',
                      alignItems: 'center',
                      gap: 8,
                      fontSize: 11.5,
                    }}
                  >
                    <span
                      className="mono"
                      style={{
                        color: idx === 0 ? '#28251f' : 'var(--text-secondary)',
                        fontWeight: idx === 0 ? 600 : 400,
                        overflow: 'hidden',
                        textOverflow: 'ellipsis',
                        whiteSpace: 'nowrap',
                      }}
                    >
                      {cand.text.trim() || '␣'}
                    </span>
                    <div
                      style={{
                        height: 6,
                        borderRadius: 99,
                        background: 'rgba(70,50,24, 0.09)',
                        overflow: 'hidden',
                      }}
                    >
                      <div
                        style={{
                          width: `${cand.prob * 100}%`,
                          height: '100%',
                          borderRadius: 99,
                          background: idx === 0 ? '#b14d2c' : '#706757',
                        }}
                      />
                    </div>
                    <span className="mono" style={{ textAlign: 'right', fontSize: 10.5, color: 'var(--text-muted)' }}>
                      {(cand.prob * 100).toFixed(1)}%
                    </span>
                  </div>
                ))}
              </div>
              <div className="softcap-note" style={{ marginTop: 7, fontSize: 10.5, color: 'var(--text-muted)' }}>
                Logits scaled by <span className="mono">0.1961</span> then softcapped at{' '}
                <span className="mono">±20.0</span>.
              </div>
            </div>

            <section className="figure-key">
              <h3>Reading the figure</h3>
              {([
                ['a','Vision encoder','Turns image patches into tokens.', 'vision','#306a55'],
                ['b','Decoder','Every fourth layer sees the full context.', 'layer','#315f75'],
                ['c','DFlash-2 drafter','Proposes several tokens at once.', 'dflash','#873e57'],
              ] as const).map(([letter,name,detail,view,color])=>(
                <button key={view} title={detail}
                  onPointerEnter={()=>onEmphasis(letter)} onPointerLeave={()=>onEmphasis('')}
                  onFocus={()=>onEmphasis(letter)} onBlur={()=>onEmphasis('')}
                  onClick={()=>onChangeView(view)} style={{'--ink':color} as React.CSSProperties}>
                  <i className="plate-letter">{letter}</i>
                  <span><strong>{name}</strong><span>{detail}</span></span>
                  <ArrowUpRight size={14}/>
                </button>
              ))}
            </section>
          </>
        )}

        {/* ==================== LAYER VIEW INSPECTOR ==================== */}
        {viewMode === 'layer' && (
          <>
            <div>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
                <button
                  className="btn-ghost"
                  style={{ padding: '5px 7px' }}
                  aria-label="Previous layer" disabled={activeLayerIndex===0}
                  onClick={() => onSelectLayer(Math.max(0, activeLayerIndex - 1))}
                >
                  <ChevronLeft size={14} />
                </button>
                <button
                  onClick={() => setLayerGridOpen((o) => !o)}
                  className="btn-ghost"
                  style={{ flex: 1, justifyContent: 'center', fontWeight: 600 }}
                >
                  <span className="mono">
                    Layer {String(activeLayerIndex + 1).padStart(2, '0')} / 52
                  </span>
                </button>
                <button
                  className="btn-ghost"
                  style={{ padding: '5px 7px' }}
                  aria-label="Next layer" disabled={activeLayerIndex===51}
                  onClick={() => onSelectLayer(Math.min(51, activeLayerIndex + 1))}
                >
                  <ChevronRight size={14} />
                </button>
              </div>

              {layerGridOpen && (
                <div
                  style={{
                    marginTop: 8,
                    padding: 8,
                    borderRadius: 9,
                    background: '#f3ede1',
                    border: '1px solid var(--border-strong)',
                  }}
                >
                  <div className="eyebrow" style={{ marginBottom: 6 }}>
                    13 Quartets × [3 Local RoPE + 1 Global NoPE]
                  </div>
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(8, 1fr)', gap: 4 }}>
                    {LLM_LAYERS.map((l) => {
                      const isG = l.attentionType === 'full_attention';
                      const sel = l.index === activeLayerIndex;
                      return (
                        <button
                          key={l.index}
                          onClick={() => {
                            onSelectLayer(l.index);
                            setLayerGridOpen(false);
                          }}
                          className="mono"
                          style={{
                            position: 'relative',
                            padding: '4px 0',
                            fontSize: 10,
                            borderRadius: 4,
                            cursor: 'pointer',
                            border: sel
                              ? '1.5px solid #28251f'
                              : l.isDFlashTap
                                ? '1px solid #873e57'
                                : `1px solid ${isG ? 'rgba(176,67,34,0.4)' : 'rgba(49,95,117,0.28)'}`,
                            background: sel
                              ? isG
                                ? '#ae4323'
                                : '#315f75'
                              : isG
                                ? 'rgba(176,67,34,0.14)'
                                : 'rgba(49,95,117,0.09)',
                            color: sel ? '#fffdf6' : isG ? '#863318' : '#315f75',
                          }}
                          title={`${l.label} (${isG ? 'Global NoPE' : 'Local SWA'})${l.isDFlashTap ? ' · DFlash-2 Tap' : ''}`}
                        >
                          {l.index + 1}
                          {l.isDFlashTap && (
                            <span
                              style={{
                                position: 'absolute',
                                top: 1,
                                right: 2,
                                width: 4,
                                height: 4,
                                borderRadius: 99,
                                background: sel ? '#fffdf6' : '#873e57',
                              }}
                            />
                          )}
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginTop: 10 }}>
                <span
                  className="mono"
                  style={{
                    fontSize: 10.5,
                    padding: '3px 8px',
                    borderRadius: 5,
                    background:
                      layerSpec.attentionType === 'full_attention'
                        ? 'var(--terracotta-soft)'
                        : 'var(--cobalt-soft)',
                    border: `1px solid ${
                      layerSpec.attentionType === 'full_attention'
                        ? 'rgba(176,67,34,0.38)'
                        : 'rgba(49,95,117,0.34)'
                    }`,
                    color: layerSpec.attentionType === 'full_attention' ? '#863318' : '#315f75',
                    fontWeight: 500,
                  }}
                >
                  {layerSpec.attentionType === 'full_attention'
                    ? 'Global Full · NoPE (θ=0)'
                    : 'Local SWA-2048 · RoPE 500k'}
                </span>
                {layerSpec.isDFlashTap && (
                  <span
                    className="mono"
                    style={{
                      fontSize: 10.5,
                      padding: '3px 8px',
                      borderRadius: 5,
                      background: 'var(--mulberry-soft)',
                      border: '1px solid rgba(135,62,87,0.4)',
                      color: '#873e57',
                    }}
                  >
                    DFlash-2 Tap #{(layerSpec.dflashTapSlot ?? 0) + 1}
                  </span>
                )}
              </div>
            </div>

            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6 }}>
                <span className="mono" style={{ fontSize: 11.5, color: '#28251f', fontWeight: 600 }}>
                  {activeToken.text.trim() || '␣'}
                </span>
                <button
                  onClick={() => onOpenDeepModal('vector')}
                  className="mono"
                  style={{
                    background: 'transparent',
                    border: 'none',
                    color: '#315f75',
                    fontSize: 10.5,
                    cursor: 'pointer',
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: 3,
                  }}
                >
                  Hidden 6,656 <ArrowUpRight size={11} />
                </button>
              </div>
              <VectorMiniViz vector={vector} mode="peaks" />
            </div>

            <button
              onClick={() => onOpenDeepModal('attention')}
              style={{
                textAlign: 'left',
                padding: '10px 12px',
                borderRadius: 9,
                background: 'var(--cobalt-soft)',
                border: '1px solid rgba(49,95,117, 0.24)',
                cursor: 'pointer',
                color: 'var(--text-primary)',
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span style={{ fontSize: 12, fontWeight: 600, color: '#315f75' }}>
                  Gated GQA · 32 Q / 2 KV (16:1)
                </span>
                <ArrowUpRight size={13} color="#315f75" />
              </div>
              <div className="mono" style={{ fontSize: 10.5, color: 'var(--text-secondary)', marginTop: 4 }}>
                qk_scale = 3.87 · σ(gate_proj) ⊙ Attn
              </div>
              <div className="mono" style={{ fontSize: 10, color: 'var(--text-muted)', marginTop: 2 }}>
                {layerSpec.attentionType === 'full_attention'
                  ? `Global NoPE KV: ${layerSpec.kvPrecisionNVFP4}`
                  : `Local SWA-2048 KV: ${layerSpec.kvPrecisionNVFP4} (O(1) cap)`}
              </div>
            </button>

            <div
              style={{
                padding: '10px 12px',
                borderRadius: 9,
                background: 'var(--plum-soft)',
                border: '1px solid rgba(109, 76, 156, 0.24)',
              }}
            >
              <div style={{ fontSize: 12, fontWeight: 600, color: '#675182' }}>
                Sandwich RMSNorm + SwiGLU 3×
              </div>
              <div className="mono" style={{ fontSize: 10.5, color: 'var(--text-secondary)', marginTop: 4 }}>
                4 RMSNorms/layer (pre ε=1e-5, post ε=1e-8)
              </div>
              <div className="mono" style={{ fontSize: 10.5, color: 'var(--text-muted)', marginTop: 2 }}>
                MLP: 6,656 → 19,968 → 6,656 (398.7M/L)
              </div>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
              <button
                className="btn-ghost active"
                style={{ justifyContent: 'center', padding: '8px 10px' }}
                onClick={() => onOpenDeepModal('matrix_flow')}
              >
                <GitBranch size={13} /> Matrix flow
              </button>
              <button
                className="btn-ghost"
                style={{ justifyContent: 'center', padding: '8px 10px' }}
                onClick={() => onOpenDeepModal('weights')}
              >
                <Table2 size={13} /> Matrices
              </button>
            </div>
          </>
        )}

        {/* ==================== DFLASH-2 STUDIO INSPECTOR ==================== */}
        {viewMode === 'dflash' && (
          <>
            <div>
              <div className="eyebrow" style={{ marginBottom: 6 }}>
                Speculative Pipeline Phase
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 5 }}>
                {(
                  [
                    ['auto', 'Auto Loop'],
                    ['tap', '1 · Tap [1..49]'],
                    ['diffuse', '2 · Conv+Bidir'],
                    ['select', '3 · Lattice'],
                    ['verify', '4 · Verify 16×'],
                  ] as [DFlashPhase, string][]
                ).map(([p, lbl]) => (
                  <button
                    key={p}
                    onClick={() => onChangeDFlashPhase(p)}
                    className={`btn-ghost ${dflashPhase === p ? 'active' : ''}`}
                    style={{
                      justifyContent: 'center',
                      fontSize: 11,
                      padding: '5px 8px',
                      gridColumn: p === 'auto' ? 'span 2' : undefined,
                      borderColor: dflashPhase === p ? 'rgba(135,62,87,0.55)' : undefined,
                      background: dflashPhase === p ? 'var(--mulberry-soft)' : undefined,
                    }}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            </div>

            {currentCycle && (
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 6 }}>
                <div
                  style={{
                    padding: '8px 6px',
                    borderRadius: 8,
                    background: 'var(--sage-soft)',
                    border: '1px solid rgba(48,106,85,0.24)',
                    textAlign: 'center',
                  }}
                >
                  <div className="mono" style={{ fontSize: 15, fontWeight: 700, color: '#306a55' }}>
                    {currentCycle.acceptedCount}/15
                  </div>
                  <div style={{ fontSize: 9.5, color: 'var(--text-muted)' }}>Accepted</div>
                </div>
                <div
                  style={{
                    padding: '8px 6px',
                    borderRadius: 8,
                    background: 'var(--terracotta-soft)',
                    border: '1px solid rgba(176,67,34,0.26)',
                    textAlign: 'center',
                  }}
                >
                  <div className="mono" style={{ fontSize: 15, fontWeight: 700, color: '#ae4323' }}>
                    +{currentCycle.totalEmitted}
                  </div>
                  <div style={{ fontSize: 9.5, color: 'var(--text-muted)' }}>Tok / Pass</div>
                </div>
                <div
                  style={{
                    padding: '8px 6px',
                    borderRadius: 8,
                    background: 'var(--mulberry-soft)',
                    border: '1px solid rgba(135,62,87,0.26)',
                    textAlign: 'center',
                  }}
                >
                  <div className="mono" style={{ fontSize: 15, fontWeight: 700, color: '#873e57' }}>
                    {currentCycle.effectiveSpeedup}×
                  </div>
                  <div style={{ fontSize: 9.5, color: 'var(--text-muted)' }}>Speedup</div>
                </div>
              </div>
            )}

            {currentCycle && (
              <div>
                <div className="eyebrow" style={{ marginBottom: 6 }}>
                  Block-16 Draft Slots (Click to inspect lattice)
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 4 }}>
                  {currentCycle.slots.map((s) => {
                    const sel = s.slot === selectedSlot;
                    const bg =
                      s.status === 'anchor'
                        ? 'var(--cobalt-soft)'
                        : s.status === 'accepted'
                          ? 'var(--sage-soft)'
                          : s.status === 'rejected'
                            ? 'var(--mulberry-soft)'
                            : 'rgba(70,50,24,0.04)';
                    const border = sel
                      ? '#28251f'
                      : s.status === 'accepted'
                        ? 'rgba(48,106,85,0.38)'
                        : s.status === 'rejected'
                          ? 'rgba(135,62,87,0.5)'
                          : 'var(--border-subtle)';
                    return (
                      <button
                        key={s.slot}
                        onClick={() => setSelectedSlot(s.slot)}
                        className="mono"
                        style={{
                          padding: '5px 4px',
                          borderRadius: 6,
                          background: bg,
                          border: `${sel ? '1.5px' : '1px'} solid ${border}`,
                          color: s.status === 'discarded' ? '#504a40' : 'var(--text-primary)',
                          fontSize: 10,
                          cursor: 'pointer',
                          overflow: 'hidden',
                          textOverflow: 'ellipsis',
                          whiteSpace: 'nowrap',
                          textAlign: 'left',
                        }}
                        title={`Slot ${s.slot}: ${s.draftedToken} (${s.status})`}
                      >
                        <span style={{ opacity: 0.55, marginRight: 3 }}>{s.slot}</span>
                        {s.draftedToken.trim()}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            {slotData && (
              <div
                style={{
                  padding: '10px 11px',
                  borderRadius: 9,
                  background: '#f3ede1',
                  border: '1px solid var(--border-subtle)',
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span className="eyebrow">Slot #{slotData.slot} · Candidate Lattice</span>
                  <span
                    className="mono"
                    style={{
                      fontSize: 10,
                      fontWeight: 600,
                      color:
                        slotData.status === 'accepted'
                          ? '#306a55'
                          : slotData.status === 'rejected'
                            ? '#873e57'
                            : '#315f75',
                    }}
                  >
                    {slotData.status.toUpperCase()}
                  </span>
                </div>
                {slotData.bonusToken && (
                  <div
                    className="mono"
                    style={{
                      marginTop: 6,
                      padding: '4px 7px',
                      borderRadius: 5,
                      background: 'var(--terracotta-soft)',
                      color: '#863318',
                      fontSize: 10.5,
                    }}
                  >
                    Rejected "{slotData.draftedToken.trim()}" → Bonus "{slotData.bonusToken.trim()}"
                  </div>
                )}
                <div style={{ marginTop: 8, display: 'flex', flexDirection: 'column', gap: 5 }}>
                  {slotData.topCandidates.map((c, idx) => (
                    <div
                      key={idx}
                      style={{
                        display: 'grid',
                        gridTemplateColumns: '68px 1fr 38px',
                        alignItems: 'center',
                        gap: 6,
                        fontSize: 10.5,
                      }}
                    >
                      <span
                        className="mono"
                        style={{
                          color: c.selected ? '#28251f' : 'var(--text-muted)',
                          fontWeight: c.selected ? 600 : 400,
                        }}
                      >
                        {c.text.trim()}
                      </span>
                      <div style={{ height: 5, borderRadius: 99, background: 'rgba(70,50,24,0.09)' }}>
                        <div
                          style={{
                            width: `${Math.min(100, c.score * 130)}%`,
                            height: '100%',
                            borderRadius: 99,
                            background: c.selected ? '#ae4323' : 'rgba(135,62,87,0.42)',
                          }}
                        />
                      </div>
                      <span className="mono" style={{ textAlign: 'right', color: 'var(--text-muted)' }}>
                        {(c.score * 100).toFixed(0)}%
                      </span>
                    </div>
                  ))}
                </div>
                <div className="mono" style={{ marginTop: 8, fontSize: 10, color: 'var(--text-muted)' }}>
                  2-tap Conv coupling (k=2, g=16): {(slotData.convCoupling * 100).toFixed(0)}% · Tap IDs [
                  {DFLASH_TARGET_LAYER_IDS.join(',')}]
                </div>
              </div>
            )}

            <button
              className="btn-ghost"
              style={{ justifyContent: 'center' }}
              onClick={() => onOpenDeepModal('weights')}
            >
              <Table2 size={13} /> Inspect DFlash-2 Tensors (2.77B)
            </button>
          </>
        )}

        {/* ==================== VISION ENCODER INSPECTOR ==================== */}
        {viewMode === 'vision' && (
          <>
            <div>
              <div className="eyebrow" style={{ marginBottom: 7 }}>
                Vision input
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                {(Object.values(VISION_PRESETS) as VisionPreset[]).map((vp) => {
                  const active = vp.id === visionPreset;
                  return (
                    <button
                      key={vp.id}
                      onClick={() => onChangeVisionPreset(vp.id)}
                      style={{
                        textAlign: 'left',
                        padding: '8px 10px',
                        borderRadius: 8,
                        background: active ? 'var(--sage-soft)' : '#f3ede1',
                        border: `1px solid ${active ? 'rgba(48,106,85,0.55)' : 'var(--border-subtle)'}`,
                        cursor: 'pointer',
                        color: 'var(--text-primary)',
                      }}
                    >
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                        <span style={{ fontSize: 12, fontWeight: 600 }}>{vp.title}</span>
                        <span className="mono" style={{ fontSize: 9.5, color: '#306a55', fontWeight: 600 }}>
                          {vp.modality.toUpperCase()}
                        </span>
                      </div>
                      <div className="mono" style={{ fontSize: 10, color: 'var(--text-muted)', marginTop: 2 }}>
                        {vp.resolution} · {vp.mergedTokens.toLocaleString()} vis tokens
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            <div
              style={{
                padding: '10px 12px',
                borderRadius: 9,
                background: '#f3ede1',
                border: '1px solid var(--border-subtle)',
                display: 'flex',
                flexDirection: 'column',
                gap: 8,
              }}
            >
              <div className="eyebrow">Perception Encoder Pipeline</div>
              {[
                ['1 · Tubelet Patch Embed', '14×14×2 → 1,536 + IJ + RoPE2D(10k)', '#306a55'],
                ['2 · ViT-G/14 Tower (50L)', '37 Window + 13 Full · 16h×96 · MLP 8,960', '#306a55'],
                ['3 · 2×2 Spatial Merge', 'PixelShuffle (4×1,536 → 6,144)', '#315f75'],
                ['4 · GELU Vision Adapter', 'fc1 6,144→4,096 · fc2 4,096→4,096', '#675182'],
                ['5 · LLM Projection', '4,096 → 6,656 (ID 200092 / 200091)', '#ae4323'],
              ].map(([title, desc, col]) => (
                <div key={title} style={{ borderLeft: `2px solid ${col}`, paddingLeft: 8 }}>
                  <div style={{ fontSize: 11.5, fontWeight: 600, color: col }}>{title}</div>
                  <div className="mono" style={{ fontSize: 10, color: 'var(--text-secondary)' }}>
                    {desc}
                  </div>
                </div>
              ))}
            </div>

            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, marginBottom: 4 }}>
                <span style={{ color: 'var(--text-secondary)' }}>Visual Token Budget</span>
                <span className="mono" style={{ color: '#306a55', fontWeight: 600 }}>
                  {VISION_PRESETS[visionPreset].mergedTokens.toLocaleString()} / 4,096
                </span>
              </div>
              <div style={{ height: 6, borderRadius: 99, background: 'rgba(70,50,24,0.09)' }}>
                <div
                  style={{
                    width: `${(VISION_PRESETS[visionPreset].mergedTokens / 4096) * 100}%`,
                    height: '100%',
                    borderRadius: 99,
                    background: '#306a55',
                  }}
                />
              </div>
              <div className="mono" style={{ fontSize: 10, color: 'var(--text-muted)', marginTop: 4 }}>
                4× compression via 2×2 merge · 1.922B total vision params
              </div>
            </div>

            <button
              className="btn-ghost"
              style={{ justifyContent: 'center' }}
              onClick={() => onOpenDeepModal('weights')}
            >
              <Table2 size={13} /> Inspect ViT-G/14 Tensors
            </button>
          </>
        )}
      </div>
    </aside>
  );
};
