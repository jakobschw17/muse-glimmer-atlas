import React, { useMemo, useState } from 'react';
import { X, Activity, Flame, GitBranch, Table2, Eye } from 'lucide-react';
import {
  DFLASH_TENSORS,
  formatParams,
  getLayerTensors,
  LLM_LAYERS,
  TensorMatrixSpec,
  VISION_TENSORS,
} from '../data/architecture';
import {
  computeSoftmaxWithTemp,
  synthesizeAttentionWeights,
  synthesizeHiddenVector,
  synthesizeWeightSample,
  TraceToken,
} from '../data/scenarios';

export type DeepModalTab = 'vector' | 'logits' | 'matrix_flow' | 'weights' | 'attention';

interface DeepInspectorModalProps {
  tab: DeepModalTab | null;
  onChangeTab: (t: DeepModalTab) => void;
  onClose: () => void;
  activeToken: TraceToken;
  tokens: TraceToken[];
  activeLayerIndex: number;
  initialTensorId?: string;
  initialDomain: 'llm' | 'dflash' | 'vision';
}

export const DeepInspectorModal: React.FC<DeepInspectorModalProps> = ({
  tab,
  onChangeTab,
  onClose,
  activeToken,
  tokens,
  activeLayerIndex,
  initialTensorId,
  initialDomain,
}) => {
  const [temperature, setTemperature] = useState(1.0);
  const [useSoftcap, setUseSoftcap] = useState(true);
  const [tensorDomain, setTensorDomain] = useState(initialDomain);

  const layerTensors = useMemo(() => getLayerTensors(activeLayerIndex), [activeLayerIndex]);
  const activeTensorList: TensorMatrixSpec[] =
    tensorDomain === 'llm' ? layerTensors : tensorDomain === 'dflash' ? DFLASH_TENSORS : VISION_TENSORS;

  const [selectedTensorId, setSelectedTensorId] = useState<string>(initialTensorId || 'attn_gate_proj');
  const selectedTensor =
    activeTensorList.find((t) => t.id === selectedTensorId) ?? activeTensorList[0];

  const vector512 = useMemo(
    () => synthesizeHiddenVector(activeToken.tokenId, activeLayerIndex, 512),
    [activeToken.tokenId, activeLayerIndex]
  );

  const weightGrid = useMemo(
    () => synthesizeWeightSample(selectedTensor.name, 16),
    [selectedTensor.name]
  );

  const attnMatrix = useMemo(
    () => synthesizeAttentionWeights(activeLayerIndex, activeToken.index, tokens.length),
    [activeLayerIndex, activeToken.index, tokens.length]
  );

  const adjustedLogits = useMemo(
    () => computeSoftmaxWithTemp(activeToken.topNext, temperature, useSoftcap),
    [activeToken.topNext, temperature, useSoftcap]
  );

  if (!tab) return null;

  const layerSpec = LLM_LAYERS[activeLayerIndex];
  const l2Norm = Math.sqrt(vector512.reduce((acc, v) => acc + v * v, 0) * (6656 / 512));

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div
        className="glass-panel"
        onClick={(e) => e.stopPropagation()}
        style={{
          width: 'min(980px, 94vw)',
          maxHeight: '86vh',
          borderRadius: 14,
          display: 'flex',
          flexDirection: 'column',
          overflow: 'hidden',
          background: '#fffdf6',
        }}
      >
        <div
          style={{
            padding: '13px 18px',
            borderBottom: '1px solid var(--border-subtle)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 12,
            background: '#f3ede1',
          }}
        >
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            {(
              [
                ['vector', '6,656-Dim Vector', <Activity size={13} key="v" />],
                ['logits', 'Softcap Logits', <Flame size={13} key="l" />],
                ['attention', '32-Head GQA', <Eye size={13} key="a" />],
                ['matrix_flow', 'Matrix Flow', <GitBranch size={13} key="mf" />],
                ['weights', 'HF Weight Tensors', <Table2 size={13} key="w" />],
              ] as [DeepModalTab, string, React.ReactNode][]
            ).map(([id, label, icon]) => (
              <button
                key={id}
                onClick={() => onChangeTab(id)}
                className={`btn-ghost ${tab === id ? 'active' : ''}`}
              >
                {icon}
                <span>{label}</span>
              </button>
            ))}
          </div>
          <button className="btn-ghost" aria-label="Close dialog" onClick={onClose} style={{ padding: '5.5px 7.5px' }}>
            <X size={15} />
          </button>
        </div>

        <div style={{ flex: 1, overflowY: 'auto', padding: 20 }}>
          {tab === 'vector' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline' }}>
                <div>
                  <div className="eyebrow">RESIDUAL STREAM VECTOR · {layerSpec.label}</div>
                  <h2 className="display-font" style={{ fontSize: 21, fontWeight: 500, marginTop: 2 }}>
                    Token "{activeToken.text.trim()}" (ID {activeToken.tokenId.toLocaleString()}) · 6,656 dims
                  </h2>
                </div>
                <div className="mono" style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                  ‖x‖₂ ≈ <strong style={{ color: '#315f75' }}>{l2Norm.toFixed(2)}</strong> ·{' '}
                  {layerSpec.attentionType === 'full_attention' ? 'Global NoPE' : 'Local RoPE 500k'}
                </div>
              </div>

              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(32, 1fr)',
                  gap: 2.5,
                  padding: 10,
                  borderRadius: 10,
                  background: '#f3ede1',
                  border: '1px solid var(--border-subtle)',
                }}
              >
                {Array.from(vector512).map((v, i) => {
                  const mag = Math.min(1, Math.abs(v) / 1.5);
                  return (
                    <div
                      key={i}
                      title={`dim[${i * 13}] = ${v.toFixed(4)}`}
                      style={{
                        height: 15,
                        borderRadius: 2,
                        background:
                          v >= 0
                            ? `rgba(49,95,117, ${0.12 + mag * 0.88})`
                            : `rgba(176,67,34, ${0.12 + mag * 0.88})`,
                      }}
                    />
                  );
                })}
              </div>
              <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                Illustrative sample of 512 strided coordinates (stride 13) across the 6,656-dim residual highway. Sandwich post-norms (ε = 1e-8) keep residual variance bounded across all 52 dense layers.
              </div>
            </div>
          )}

          {tab === 'logits' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
                <div>
                  <div className="eyebrow">UNTIED LM HEAD [6,656 → 202,048]</div>
                  <h2 className="display-font" style={{ fontSize: 21, fontWeight: 500, marginTop: 2 }}>
                    Output Multiplier (0.1961) &amp; Logit Softcapping (20 · tanh(z / 20))
                  </h2>
                </div>
                <div className="logit-controls" style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                  <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 12 }}>
                    <input
                      type="checkbox"
                      checked={useSoftcap}
                      onChange={(e) => setUseSoftcap(e.target.checked)}
                    />
                    Softcap ±20.0
                  </label>
                  <div style={{ display: 'inline-flex', gap: 4 }}>
                    {[0.4, 0.7, 1.0, 1.5, 2.0].map((t) => (
                      <button
                        key={t}
                        onClick={() => setTemperature(t)}
                        className={`btn-ghost mono ${temperature === t ? 'active' : ''}`}
                        style={{ padding: '4px 8px', fontSize: 11 }}
                      >
                        T={t}
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                {adjustedLogits.map((c, idx) => (
                  <div
                    key={idx} className="logit-row"
                    style={{
                      display: 'grid',
                      gridTemplateColumns: '110px 82px 82px 1fr 64px',
                      alignItems: 'center',
                      gap: 12,
                      padding: '8px 12px',
                      borderRadius: 9,
                      background: idx === 0 ? 'var(--terracotta-soft)' : '#f3ede1',
                      border: `1px solid ${idx === 0 ? 'rgba(176,67,34,0.4)' : 'var(--border-subtle)'}`,
                    }}
                  >
                    <span className="mono" style={{ fontWeight: 600, color: idx === 0 ? '#863318' : '#28251f' }}>
                      {c.text.trim() || '␣'}
                    </span>
                    <span className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                      raw {c.rawLogit.toFixed(1)}
                    </span>
                    <span className="mono" style={{ fontSize: 11, color: '#315f75' }}>
                      cap {c.softcappedLogit.toFixed(2)}
                    </span>
                    <div style={{ height: 7, borderRadius: 99, background: 'rgba(70,50,24,0.09)' }}>
                      <div
                        style={{
                          width: `${c.adjProb * 100}%`,
                          height: '100%',
                          borderRadius: 99,
                          background: idx === 0 ? '#ae4323' : '#315f75',
                        }}
                      />
                    </div>
                    <span className="mono" style={{ textAlign: 'right', fontWeight: 600 }}>
                      {(c.adjProb * 100).toFixed(1)}%
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {tab === 'attention' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline' }}>
                <div>
                  <div className="eyebrow">GATED GROUPED-QUERY ATTENTION (16:1 RATIO)</div>
                  <h2 className="display-font" style={{ fontSize: 21, fontWeight: 500, marginTop: 2 }}>
                    {layerSpec.label} · 32 Query Heads sharing 2 KV Heads (qk_scale = 3.87)
                  </h2>
                </div>
                <span className="mono" style={{ fontSize: 11.5, color: layerSpec.attentionType === 'full_attention' ? '#ae4323' : '#315f75', fontWeight: 600 }}>
                  {layerSpec.attentionType === 'full_attention' ? 'Global Full (NoPE)' : 'Local SWA-2048 (RoPE 500k)'}
                </span>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 14 }}>
                {[0, 1].map((kvGroup) => (
                  <div
                    key={kvGroup}
                    style={{
                      padding: 12,
                      borderRadius: 10,
                      background: '#f3ede1',
                      border: '1px solid var(--border-subtle)',
                    }}
                  >
                    <div className="mono" style={{ fontSize: 11, color: kvGroup === 0 ? '#315f75' : '#306a55', marginBottom: 8, fontWeight: 600 }}>
                      KV Head #{kvGroup} → Query Heads {kvGroup * 16}..{kvGroup * 16 + 15}
                    </div>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
                      {attnMatrix.slice(kvGroup * 16, kvGroup * 16 + 16).map((row, rIdx) => (
                        <div key={rIdx} style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                          <span className="mono" style={{ width: 24, fontSize: 9.5, color: 'var(--text-muted)' }}>
                            H{kvGroup * 16 + rIdx}
                          </span>
                          <div style={{ flex: 1, display: 'flex', gap: 2 }}>
                            {row.map((w, cIdx) => (
                              <div
                                key={cIdx}
                                title={`Head ${kvGroup * 16 + rIdx} → "${tokens[cIdx]?.text}": ${(w * 100).toFixed(1)}%`}
                                style={{
                                  flex: 1,
                                  height: 11,
                                  borderRadius: 2,
                                  background:
                                    layerSpec.attentionType === 'full_attention'
                                      ? `rgba(176,67,34, ${0.08 + Math.min(1, w * 2.2) * 0.92})`
                                      : `rgba(49,95,117, ${0.08 + Math.min(1, w * 2.2) * 0.92})`,
                                }}
                              />
                            ))}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
              <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                Each attention output is multiplied by σ(self_attn.gate_proj(x)) before o_proj — suppressing noisy sinks and stabilizing 1M-context NoPE retrieval.
              </div>
            </div>
          )}

          {tab === 'matrix_flow' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <div className="eyebrow">EXACT TENSOR SHAPE DAG · MUSE GLIMMER 1.5 ({layerSpec.label})</div>
              {[
                ['1. Pre-Attention RMSNorm', '[B, T, 6656] → [B, T, 6656]', 'input_layernorm (ε = 1e-5)', '#315f75'],
                ['2. Gated GQA Projections', 'Q [4096] · K [256] · V [256] · Gate [4096]', '32 Q heads × 128, 2 KV heads × 128 (16:1 GQA)', '#315f75'],
                [
                  '3. Positional Encoding + Attention',
                  layerSpec.attentionType === 'full_attention'
                    ? 'NoPE (rope_theta = 0) · Full 1M Context'
                    : 'RoPE (θ = 500,000) · Sliding Window 2,048',
                  'Scaled dot-product with qk_scale_factor = 3.87',
                  layerSpec.attentionType === 'full_attention' ? '#ae4323' : '#315f75',
                ],
                ['4. Multiplicative Gate + o_proj + Post-Norm', 'σ(Gate) ⊙ Attn [4096] → [6656] → + Residual', 'self_attn.gate_proj + o_proj + post_attention_layernorm (ε=1e-8)', '#873e57'],
                ['5. Pre-FFN Norm + SwiGLU 3× MLP', '[6656] → gate [19968] ⊙ up [19968] → down [6656]', 'SiLU(gate_proj) ⊙ up_proj · NVFP4 on Blackwell', '#675182'],
                ['6. Post-FFN Norm + Residual Add', '[B, T, 6656] → Next Layer (+ DFlash-2 Tap if L ∈ {1,13,25,37,49})', 'post_feedforward_layernorm (ε = 1e-8)', '#306a55'],
              ].map(([title, shape, detail, col]) => (
                <div
                  key={title}
                  style={{
                    padding: '10px 14px',
                    borderRadius: 9,
                    background: '#f3ede1',
                    border: '1px solid var(--border-subtle)',
                    borderLeft: `3px solid ${col}`,
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    gap: 12,
                  }}
                >
                  <div>
                    <div style={{ fontSize: 13, fontWeight: 600, color: col }}>{title}</div>
                    <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', marginTop: 2 }}>{detail}</div>
                  </div>
                  <div className="mono" style={{ fontSize: 11.5, color: '#28251f', textAlign: 'right' }}>
                    {shape}
                  </div>
                </div>
              ))}
            </div>
          )}

          {tab === 'weights' && (
            <div style={{ display: 'grid', gridTemplateColumns: '280px 1fr', gap: 16 }}>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                <div style={{ display: 'flex', gap: 4 }}>
                  {(
                    [
                      ['llm', 'LLM 52L'],
                      ['dflash', 'DFlash-2'],
                      ['vision', 'ViT-G/14'],
                    ] as const
                  ).map(([dom, lbl]) => (
                    <button
                      key={dom}
                      onClick={() => {
                        setTensorDomain(dom);
                        setSelectedTensorId('');
                      }}
                      className={`btn-ghost ${tensorDomain === dom ? 'active' : ''}`}
                      style={{ flex: 1, justifyContent: 'center', padding: '5px 6px', fontSize: 11 }}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 4, maxHeight: 370, overflowY: 'auto' }}>
                  {activeTensorList.map((t) => {
                    const sel = t.id === selectedTensor.id;
                    return (
                      <button
                        key={t.id}
                        onClick={() => setSelectedTensorId(t.id)}
                        style={{
                          textAlign: 'left',
                          padding: '8px 10px',
                          borderRadius: 8,
                          background: sel ? 'var(--terracotta-soft)' : '#f3ede1',
                          border: `1px solid ${sel ? 'rgba(176,67,34,0.5)' : 'var(--border-subtle)'}`,
                          cursor: 'pointer',
                          color: 'var(--text-primary)',
                        }}
                      >
                        <div style={{ fontSize: 12, fontWeight: 600 }}>{t.shortLabel}</div>
                        <div className="mono" style={{ fontSize: 10, color: 'var(--text-muted)', marginTop: 2 }}>
                          [{t.shape[0].toLocaleString()} × {t.shape[1].toLocaleString()}] · {formatParams(t.params)}
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                <div>
                  <div className="eyebrow">TENSOR NAME</div>
                  <div className="mono" style={{ fontSize: 12.5, color: '#315f75', marginTop: 2, wordBreak: 'break-all', fontWeight: 500 }}>
                    {selectedTensor.name}
                  </div>
                  <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginTop: 5 }}>
                    {selectedTensor.role}
                  </div>
                  <div
                    className="mono"
                    style={{
                      marginTop: 7,
                      padding: '6px 10px',
                      borderRadius: 7,
                      background: '#f3ede1',
                      border: '1px solid var(--border-subtle)',
                      fontSize: 11.5,
                      color: '#863318',
                    }}
                  >
                    {selectedTensor.formula}
                  </div>
                </div>

                <div
                  style={{
                    display: 'grid',
                    gridTemplateColumns: 'repeat(16, 1fr)',
                    gap: 3,
                    padding: 10,
                    borderRadius: 10,
                    background: '#f3ede1',
                    border: '1px solid var(--border-subtle)',
                  }}
                >
                  {weightGrid.flatMap((row, r) =>
                    row.map((val, c) => {
                      const mag = Math.min(1, Math.abs(val) / 0.1);
                      return (
                        <div
                          key={`${r}-${c}`}
                          title={`[${r}, ${c}] = ${val >= 0 ? '+' : ''}${val.toFixed(4)}`}
                          style={{
                            aspectRatio: '1',
                            borderRadius: 2,
                            background:
                              val >= 0
                                ? `rgba(48,106,85, ${0.12 + mag * 0.88})`
                                : `rgba(176,67,34, ${0.12 + mag * 0.88})`,
                          }}
                        />
                      );
                    })
                  )}
                </div>

                <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)', display: 'flex', justifyContent: 'space-between' }}>
                  <span>
                    Shape: [{selectedTensor.shape[0].toLocaleString()} × {selectedTensor.shape[1].toLocaleString()}] ({selectedTensor.dtype})
                  </span>
                  <span>BF16 Size: {((selectedTensor.params * 2) / 1e6).toFixed(2)} MB</span>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
