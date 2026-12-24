import React from 'react';
import { X, ArrowUpRight, Layers, Zap, Eye, Database, Bookmark } from 'lucide-react';
import { ViewMode } from '../engine/GlimmerScene';

interface FieldGuideModalProps {
  open: boolean;
  onClose: () => void;
  onNavigate: (view: ViewMode, layerIndex?: number) => void;
}

export const FieldGuideModal: React.FC<FieldGuideModalProps> = ({
  open,
  onClose,
  onNavigate,
}) => {
  if (!open) return null;

  const cards = [
    {
      icon: <Layers size={15} color="#315f75" />,
      color: '#315f75',
      fig: '§ 1',
      title: '13 Hybrid Quartets · 3:1 Local RoPE / Global NoPE',
      body: 'Muse Glimmer 1.5 stacks 52 dense layers in 13 repeating quartets: 3 Local Sliding-Window layers (W=2,048, RoPE θ=500,000) followed by 1 Global Full-Attention layer with NoPE (layer_rope_theta = 0). With 16:1 GQA (32Q / 2KV), only the 13 global layers retain the full context in the KV cache.',
      cta: 'Layer 04 (NoPE)',
      action: () => onNavigate('layer', 3),
    },
    {
      icon: <Bookmark size={15} color="#675182" />,
      color: '#675182',
      fig: '§ 2',
      title: 'Gated Attention + 4 Sandwich RMSNorms + Logit Softcap',
      body: 'Every attention block computes self_attn.gate_proj [4,096 × 6,656] to multiplicatively gate attention output before o_proj, flanked by pre- and post-RMSNorms (ε=1e-5 / 1e-8). The untied LM head scales by 0.1961 and applies final_logit_softcapping = 20·tanh(z/20).',
      cta: 'Layer 01 (RoPE)',
      action: () => onNavigate('layer', 0),
    },
    {
      icon: <Zap size={15} color="#873e57" />,
      color: '#873e57',
      fig: '§ 3',
      title: 'DFlash-2 · Parallel Block-16 Speculative Diffusion',
      body: 'A 2.77B 5-layer drafter taps hidden states from target layers [1, 13, 25, 37, 49] (33,280 → 6,656), runs bidirectional attention with 2-tap dynamic grouped convolutions (attention_conv & mlp_conv), and decodes a coherent 16-token draft through a rank-256 candidate_selector lattice — verified in one parallel pass.',
      cta: 'DFlash-2 Studio',
      action: () => onNavigate('dflash'),
    },
    {
      icon: <Eye size={15} color="#306a55" />,
      color: '#306a55',
      fig: '§ 4',
      title: 'Perception Encoder · ViT-G/14 (50 Layers, 1.92B)',
      body: 'Slices images & 2-frame video tubelets (14×14×2 = 1,176 dims) through 50 ViT layers (37 window + 13 full), merges 2×2 neighborhoods via PixelShuffle (4×1,536 → 6,144), compresses through a 2-layer GELU adapter (4,096), and projects directly into the 6,656-dim LLM stream.',
      cta: 'Vision Encoder',
      action: () => onNavigate('vision'),
    },
    {
      icon: <Database size={15} color="#ae4323" />,
      color: '#ae4323',
      fig: '§ 5',
      title: 'NVFP4 Blackwell & INT4w/INT8a QAD + Live :8000 Mode',
      body: 'The main NVFP4 weights occupy about 17.5 GB. The KV cache and runtime require additional memory. Select Live to stream real completions from your local muse-inference server at http://127.0.0.1:8000/v1.',
      cta: 'Parameters & KV Lab',
      action: () => onNavigate('parameters'),
    },
  ];

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div
        className="glass-panel"
        onClick={(e) => e.stopPropagation()}
        style={{
          width: 'min(820px, 92vw)',
          maxHeight: '85vh',
          borderRadius: 14,
          overflow: 'hidden',
          display: 'flex',
          flexDirection: 'column',
          background: '#fffdf6',
        }}
      >
        <div
          style={{
            padding: '16px 20px',
            borderBottom: '1px solid var(--border-subtle)',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            background: '#f3ede1',
          }}
        >
          <div>
            <div className="eyebrow" style={{ color: '#ae4323' }}>
              ARCHITECTURE FIELD GUIDE
            </div>
            <h2 className="display-font" style={{ fontSize: 22, fontWeight: 500, marginTop: 2 }}>
              Inside <em>Muse Glimmer 1.5</em> (30B) &amp; DFlash-2
            </h2>
          </div>
          <button className="btn-ghost" aria-label="Close dialog" onClick={onClose} style={{ padding: '5.5px 7.5px' }}>
            <X size={15} />
          </button>
        </div>

        <div style={{ padding: 20, overflowY: 'auto', display: 'grid', gap: 11 }}>
          <p style={{fontSize:13,lineHeight:1.6,color:'var(--text-secondary)'}}>
            Follow the numbered marker in Stage mode. Select a step to pause there, drag the timeline to scrub through it, or use the arrow keys to step. Drag the figure to orbit, scroll or pinch to zoom and select a layer to look inside.
            Replay uses illustrative traces. Vectors are simulated. Live mode uses illustrative probabilities when the server omits log probabilities.
          </p>
          {cards.map((c) => (
            <div
              key={c.title}
              style={{
                padding: '13px 15px',
                borderRadius: 10,
                background: '#faf6ed',
                border: '1px solid var(--border-subtle)',
                display: 'flex',
                flexDirection: 'column',
                gap: 7,
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <span className="mono" style={{ fontSize: 10.5, color: c.color, fontWeight: 600 }}>
                    {c.fig}
                  </span>
                  {c.icon}
                  <span className="display-font" style={{ fontSize: 16, fontWeight: 600 }}>
                    {c.title}
                  </span>
                </div>
                <button
                  onClick={() => {
                    c.action();
                    onClose();
                  }}
                  className="btn-ghost"
                  style={{ fontSize: 11, color: c.color, borderColor: `${c.color}55` }}
                >
                  {c.cta} <ArrowUpRight size={12} />
                </button>
              </div>
              <p style={{ fontSize: 12.5, color: 'var(--text-secondary)', lineHeight: 1.58 }}>
                {c.body}
              </p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
