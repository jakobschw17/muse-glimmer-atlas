import React, { useMemo, useState } from 'react';
import { ArrowUpRight, Cpu, Database, Layers, Zap, Eye } from 'lucide-react';
import {
  computeKVCacheGB,
  formatParams,
  LLM_LAYERS,
  MUSE_GLIMMER_CONFIG,
} from '../data/architecture';

interface ParametersViewProps {
  onJumpToLayer: (idx: number) => void;
  onJumpToView: (v: 'dflash' | 'vision') => void;
  onInspectWeights: () => void;
}

export const ParametersView: React.FC<ParametersViewProps> = ({
  onJumpToLayer,
  onJumpToView,
  onInspectWeights,
}) => {
  const [scope, setScope] = useState<'main' | 'full'>('full');
  const [quantScheme, setQuantScheme] = useState<'bf16' | 'nvfp4' | 'int4'>('nvfp4');
  const [contextPow, setContextPow] = useState(17);

  const contextTokens = Math.pow(2, contextPow);
  const kvStats = useMemo(
    () => computeKVCacheGB(contextTokens, quantScheme),
    [contextTokens, quantScheme]
  );

  const P = MUSE_GLIMMER_CONFIG.params;
  const totalParams = scope === 'full' ? P.combinedTotal : P.mainTotal;
  const qInfo = MUSE_GLIMMER_CONFIG.quantization[quantScheme];
  // Keep the full BF16 byte count until display. Quantized sizes are estimates.
  const weightGB = quantScheme === 'bf16'
    ? totalParams * qInfo.llmBytesPerParam / 1e9
    : qInfo.mainWeightsGB + (scope === 'full' ? qInfo.dflashWeightsGB : 0);
  const estimatedGB = weightGB + kvStats.totalGB;

  const weightGroups = [
    {
      name: 'LLM SwiGLU MLP (52L × 3×19,968)',
      params: P.llmMlp,
      color: '#675182',
      desc: 'Dense 3× SwiGLU FFN across all 52 layers. Quantized to NVFP4 (weights & activations) on Blackwell.',
    },
    {
      name: 'LLM Gated GQA Attention (52L)',
      params: P.llmAttention,
      color: '#315f75',
      desc: '32 Q heads, 2 KV heads (16:1 GQA), plus self_attn.gate_proj [4096×6656]. Retains BF16 activations.',
    },
    {
      name: 'Embed + LM Head (Untied · 202K)',
      params: P.embed + P.lmHead,
      color: '#ae4323',
      desc: 'Separate input embed_tokens and output lm_head [202,048 × 6,656] with 20·tanh logit softcapping.',
    },
    {
      name: 'ViT-G/14 Vision + Adapter (50L)',
      params: P.visionTotal,
      color: '#306a55',
      desc: '1.853B Perception Encoder tower + 69.2M 2×2 PixelShuffle GELU adapter & 6,656 projection.',
    },
    ...(scope === 'full'
      ? [
          {
            name: 'DFlash-2 Speculative Drafter (5L)',
            params: P.dflashTotal,
            color: '#873e57',
            desc: '5 bidirectional block-16 layers + 5-layer fc tap fusion + 2-tap dynamic conv + rank-256 selector.',
          },
        ]
      : []),
    {
      name: 'Sandwich RMSNorms (209 norms)',
      params: P.llmNorms + (scope === 'full' ? P.dflashNorms : 0),
      color: '#706757',
      desc: '4 RMSNorms per LLM layer (pre ε=1e-5, post ε=1e-8) + final norm.',
    },
  ];

  const [hoveredGroup, setHoveredGroup] = useState(0);

  return (
    <div className="parameters"
      style={{
        position: 'fixed',
        inset: 0,
        top: 64,
        bottom: 0,
        overflowY: 'auto',
        padding: '24px 28px 42px',
        zIndex: 25,
        background: 'rgba(250,246,237, 0.96)',
        backdropFilter: 'blur(8px)',
      }}
    >
      <div style={{ maxWidth: 1240, margin: '0 auto', display: 'flex', flexDirection: 'column', gap: 18 }}>
        {/* Paper Table Header */}
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'flex-end',
            flexWrap: 'wrap',
            gap: 12,
            paddingBottom: 14,
            borderBottom: '1px solid var(--border-subtle)',
          }}
        >
          <div>
            <div className="eyebrow" style={{ color: '#ae4323', marginBottom: 4 }}>
              Parameters & KV cache
            </div>
            <h1 className="display-font" style={{ fontSize: 28, fontWeight: 500, letterSpacing: '-0.02em', color: '#28251f' }}>
              Muse Glimmer 1.5 — <em>{scope === 'full' ? '32.55B Full System' : '29.78B Main Checkpoint'}</em>
            </h1>
            <p style={{ fontSize: 12.5, color: 'var(--text-secondary)', marginTop: 3 }}>
              Based on <span className="mono">meta-models/Muse-Glimmer-1.5-30B</span> &{' '}
              <span className="mono">Muse-Glimmer-1.5-30B-assistant</span> tensor headers. Select any layer tile to inspect it in 3D.
            </p>
          </div>

          <div
            style={{
              display: 'inline-flex',
              padding: 3,
              borderRadius: 9,
              background: '#eee7d9',
              border: '1px solid var(--border-subtle)',
            }}
          >
            <button
              onClick={() => setScope('main')}
              className={`btn-ghost ${scope === 'main' ? 'active' : ''}`}
              style={{ border: 'none', background: scope === 'main' ? '#fffdf6' : 'transparent' }}
            >
              29.78B Main Model
            </button>
            <button
              onClick={() => setScope('full')}
              className={`btn-ghost ${scope === 'full' ? 'active' : ''}`}
              style={{ border: 'none', background: scope === 'full' ? '#fffdf6' : 'transparent' }}
            >
              32.55B (+ DFlash-2)
            </button>
          </div>
        </div>

        {/* Main 2-Column Grid */}
        <div style={{ display: 'grid', gridTemplateColumns: '1.65fr 1fr', gap: 16 }}>
          <div className="glass-panel" style={{ borderRadius: 12, padding: 18 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', flexWrap: 'wrap', gap: 5, marginBottom: 12 }}>
              <div>
                <div className="eyebrow">EXACT LEARNED PARAMETERS</div>
                <div className="mono" style={{ fontSize: 26, fontWeight: 600, letterSpacing: '-0.02em', color: '#28251f' }}>
                  {totalParams.toLocaleString()}
                </div>
              </div>
              <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                52 Dense LLM Layers · 483.9M weights / layer
              </div>
            </div>

            {/* 13 Quartets × 4 Layers Plate */}
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(13, 1fr)', gap: 5 }}>
              {Array.from({ length: 13 }, (_, q) => (
                <div key={q} style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                  <div className="mono" style={{ fontSize: 9, color: 'var(--text-muted)', textAlign: 'center' }}>
                    Q{q + 1}
                  </div>
                  {[0, 1, 2, 3].map((inQ) => {
                    const idx = q * 4 + inQ;
                    const layer = LLM_LAYERS[idx];
                    const isGlobal = layer.attentionType === 'full_attention';
                    return (
                      <button
                        key={idx}
                        onClick={() => onJumpToLayer(idx)}
                        style={{
                          position: 'relative',
                          height: 44,
                          borderRadius: 5,
                          border: layer.isDFlashTap
                            ? '1.5px solid #873e57'
                            : `1px solid ${isGlobal ? 'rgba(176,67,34,0.45)' : 'rgba(49,95,117,0.28)'}`,
                          background: isGlobal
                            ? 'rgba(176,67,34, 0.14)'
                            : 'rgba(49,95,117, 0.08)',
                          cursor: 'pointer',
                          display: 'flex',
                          flexDirection: 'column',
                          alignItems: 'center',
                          justifyContent: 'center',
                          color: isGlobal ? '#863318' : '#315f75',
                          transition: 'transform 0.12s ease',
                        }}
                        title={`${layer.label} · ${isGlobal ? 'Global NoPE' : 'Local SWA-2048'} · 483.9M params${
                          layer.isDFlashTap ? ' · DFlash-2 Target Tap' : ''
                        }`}
                      >
                        <span className="mono" style={{ fontSize: 10, fontWeight: 600 }}>
                          {layer.label}
                        </span>
                        <span className="mono" style={{ fontSize: 8.5, opacity: 0.78 }}>
                          {isGlobal ? 'NoPE' : 'SWA'}
                        </span>
                        {layer.isDFlashTap && (
                          <span
                            style={{
                              position: 'absolute',
                              top: 3,
                              right: 3,
                              width: 5,
                              height: 5,
                              borderRadius: 99,
                              background: '#873e57',
                            }}
                          />
                        )}
                      </button>
                    );
                  })}
                </div>
              ))}
            </div>

            {/* Proportional Subsystem Bar */}
            <div style={{ marginTop: 14, display: 'flex', gap: 5, height: 34 }}>
              <div
                style={{
                  flex: P.embed + P.lmHead,
                  borderRadius: 6,
                  background: 'rgba(176,67,34,0.12)',
                  border: '1px solid rgba(176,67,34,0.36)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  fontSize: 10.5,
                  color: '#863318',
                  fontWeight: 500,
                }}
                className="mono"
              >
                Embed + LM Head · 2.69B
              </div>
              <button
                onClick={() => onJumpToView('vision')}
                style={{
                  flex: P.visionTotal,
                  borderRadius: 6,
                  background: 'rgba(48,106,85,0.12)',
                  border: '1px solid rgba(48,106,85,0.38)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  gap: 4,
                  fontSize: 10.5,
                  color: '#306a55',
                  cursor: 'pointer',
                  fontWeight: 500,
                }}
                className="mono"
              >
                <Eye size={11} /> ViT-G/14 · 1.92B
              </button>
              {scope === 'full' && (
                <button
                  onClick={() => onJumpToView('dflash')}
                  style={{
                    flex: P.dflashTotal,
                    borderRadius: 6,
                    background: 'rgba(135,62,87,0.12)',
                    border: '1px solid rgba(135,62,87,0.4)',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    gap: 4,
                    fontSize: 10.5,
                    color: '#873e57',
                    cursor: 'pointer',
                    fontWeight: 500,
                  }}
                  className="mono"
                >
                  <Zap size={11} /> DFlash-2 · 2.77B
                </button>
              )}
            </div>

            <div
              style={{
                marginTop: 10,
                display: 'flex',
                gap: 16,
                flexWrap: 'wrap',
                fontSize: 11,
                color: 'var(--text-muted)',
              }}
            >
              <span>
                <span style={{ color: '#315f75' }}>■</span> Local SWA-2048 (×39)
              </span>
              <span>
                <span style={{ color: '#ae4323' }}>■</span> Global Full NoPE (×13)
              </span>
              <span>
                <span style={{ color: '#873e57' }}>●</span> DFlash-2 Tap: L02, L14, L26, L38, L50 (0-idx [1, 13, 25, 37, 49])
              </span>
            </div>
          </div>

          {/* Right: Weight Groups */}
          <div className="glass-panel" style={{ borderRadius: 12, padding: 18, display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span className="display-font" style={{ fontSize: 17, fontWeight: 600 }}>
                Weight Groups
              </span>
              <button
                onClick={onInspectWeights}
                className="mono"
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
              >
                Inspect matrices <ArrowUpRight size={12} />
              </button>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
              {weightGroups.map((wg, idx) => {
                const pct = ((wg.params / totalParams) * 100).toFixed(1);
                const active = idx === hoveredGroup;
                return (
                  <div
                    key={wg.name}
                    onMouseEnter={() => setHoveredGroup(idx)} onClick={() => setHoveredGroup(idx)}
                    style={{
                      padding: '7px 10px',
                      borderRadius: 7,
                      background: active ? '#eee7d9' : 'transparent',
                      border: active ? '1px solid var(--border-strong)' : '1px solid transparent',
                      cursor: 'pointer',
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10, fontSize: 12 }}>
                      <span style={{ display: 'flex', alignItems: 'center', gap: 7, minWidth: 0 }}>
                        <span style={{ width: 8, height: 8, borderRadius: 99, background: wg.color, flexShrink: 0 }} />
                        <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{wg.name}</span>
                      </span>
                      <span className="mono" style={{ color: wg.color, fontSize: 11, fontWeight: 600, flexShrink: 0, whiteSpace: 'nowrap' }}>
                        {formatParams(wg.params)} · {pct}%
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>

            <div
              style={{
                marginTop: 'auto',
                padding: '10px 12px',
                borderRadius: 8,
                background: '#f3ede1',
                border: '1px solid var(--border-subtle)',
              }}
            >
              <div style={{ fontSize: 12, fontWeight: 600, color: weightGroups[hoveredGroup]?.color }}>
                {weightGroups[hoveredGroup]?.name}
              </div>
              <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', marginTop: 4, lineHeight: 1.48 }}>
                {weightGroups[hoveredGroup]?.desc}
              </div>
            </div>
          </div>
        </div>

        {/* Bottom Lab: QAD Quantization + 1M KV-Cache */}
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1.25fr', gap: 16 }}>
          <div className="glass-panel" style={{ borderRadius: 12, padding: 18 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 10 }}>
              <Cpu size={15} color="#315f75" />
              <span className="display-font" style={{ fontSize: 17, fontWeight: 600 }}>
                Quantization-Aware Distillation (QAD)
              </span>
            </div>
            <div style={{ display: 'flex', gap: 6, marginBottom: 12 }}>
              {(['bf16', 'nvfp4', 'int4'] as const).map((s) => (
                <button
                  key={s}
                  onClick={() => setQuantScheme(s)}
                  className={`btn-ghost ${quantScheme === s ? 'active' : ''}`}
                  style={{ flex: 1, justifyContent: 'center' }}
                >
                  {MUSE_GLIMMER_CONFIG.quantization[s].shortName}
                </button>
              ))}
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline' }}>
              <div>
                <div className="eyebrow">WEIGHT FOOTPRINT ({scope === 'full' ? 'MAIN + DFLASH-2' : 'MAIN ONLY'})</div>
                <div className="mono" style={{ fontSize: 25, fontWeight: 600, color: '#28251f' }}>
                  {weightGB.toFixed(2)} GB
                </div>
              </div>
              <div style={{ textAlign: 'right' }}>
                <div className="eyebrow">QUALITY DELTA</div>
                <div className="mono" style={{ fontSize: 13, color: '#306a55', fontWeight: 600 }}>
                  {qInfo.accuracyDelta}
                </div>
              </div>
            </div>
            <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', marginTop: 8, lineHeight: 1.48 }}>
              <strong>Target:</strong> {qInfo.targetHw}. {qInfo.details}
            </div>
          </div>

          <div className="glass-panel" style={{ borderRadius: 12, padding: 18 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <Database size={15} color="#ae4323" />
                <span className="display-font" style={{ fontSize: 17, fontWeight: 600 }}>
                  1M-Context KV-Cache Lab (3:1 SWA + 16:1 GQA)
                </span>
              </div>
              <span className="mono" style={{ fontSize: 12, color: '#ae4323', fontWeight: 600 }}>
                {contextTokens >= 1048576
                  ? '1,048,576 (1M)'
                  : `${(contextTokens / 1024).toFixed(0)}K`}{' '}
                tokens
              </span>
            </div>

            <input
              type="range" aria-label="Context length in powers of two"
              min={12}
              max={20}
              step={1}
              value={contextPow}
              onChange={(e) => setContextPow(Number(e.target.value))}
              className="atlas-slider"
              style={{ width: '100%', marginBottom: 18 }}
            />

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 10 }}>
              <div style={{ padding: '9px 10px', borderRadius: 8, background: 'var(--cobalt-soft)', border: '1px solid rgba(49,95,117,0.22)' }}>
                <div className="eyebrow">39 LOCAL SWA (CAPPED)</div>
                <div className="mono" style={{ fontSize: 16, fontWeight: 700, color: '#315f75', marginTop: 2 }}>
                  {(kvStats.localGB * 1000).toFixed(0)} MB
                </div>
                <div className="mono" style={{ fontSize: 9.5, color: '#504a40' }}>
                  O(1) past 2,048 tok
                </div>
              </div>
              <div style={{ padding: '9px 10px', borderRadius: 8, background: 'var(--terracotta-soft)', border: '1px solid rgba(176,67,34,0.25)' }}>
                <div className="eyebrow">13 GLOBAL NoPE KV</div>
                <div className="mono" style={{ fontSize: 16, fontWeight: 700, color: '#ae4323', marginTop: 2 }}>
                  {kvStats.globalGB.toFixed(2)} GB
                </div>
                <div className="mono" style={{ fontSize: 9.5, color: '#504a40' }}>
                  2 KV heads · {qInfo.shortName}
                </div>
              </div>
              <div style={{ padding: '9px 10px', borderRadius: 8, background: 'var(--sage-soft)', border: '1px solid rgba(48,106,85,0.25)' }}>
                <div className="eyebrow">VS NAIVE 52L MHA</div>
                <div className="mono" style={{ fontSize: 16, fontWeight: 700, color: '#306a55', marginTop: 2 }}>
                  {kvStats.compressionRatio.toFixed(0)}× smaller
                </div>
                <div className="mono" style={{ fontSize: 9.5, color: '#504a40' }}>
                  {kvStats.totalGB.toFixed(2)} vs {kvStats.naiveDenseBF16GB.toFixed(0)} GB
                </div>
              </div>
            </div>

            <div className="memory-estimate" aria-live="polite">
              <div className="memory-total">
                <Layers size={14} color="#ae4323" />
                <span>{qInfo.shortName} weights + decoder KV cache</span>
                <strong className="mono">{estimatedGB.toFixed(2)} GB</strong>
              </div>
              <div className="memory-budgets">
                {[24, 32].map(budget => {
                  const remaining = budget - estimatedGB;
                  return (
                    <div key={budget}>
                      <span>{budget} GB budget</span>
                      <strong className="mono" style={{ color: remaining < 0 ? '#923819' : '#315f75' }}>
                        {Math.abs(remaining).toFixed(2)} GB {remaining < 0 ? 'over' : 'left'}
                      </strong>
                    </div>
                  );
                })}
              </div>
              <p>Estimate for one sequence. Activations, runtime buffers{scope === 'full' ? ' and the drafter cache' : ''} require additional memory.</p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
