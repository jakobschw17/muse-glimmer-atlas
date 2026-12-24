import React, { useState } from 'react';
import { X, Radio, RefreshCw, CheckCircle2, AlertCircle } from 'lucide-react';
import { LiveEndpointConfig, LiveProbeResult } from '../services/liveInference';

interface LiveConfigModalProps {
  open: boolean;
  onClose: () => void;
  config: LiveEndpointConfig;
  onUpdateConfig: (c: LiveEndpointConfig) => void;
  probeResult: LiveProbeResult | null;
  probing: boolean;
  onProbe: (url: string) => void;
  liveMode: boolean;
  onEnableLiveMode: () => void;
}

export const LiveConfigModal: React.FC<LiveConfigModalProps> = ({
  open,
  onClose,
  config,
  onUpdateConfig,
  probeResult,
  probing,
  onProbe,
  liveMode,
  onEnableLiveMode,
}) => {
  const [draftUrl, setDraftUrl] = useState(config.baseUrl);
  const [draftModel, setDraftModel] = useState(config.model);

  const [temperature, setTemperature] = useState(String(config.temperature));
  const [testedUrl, setTestedUrl] = useState(config.baseUrl);
  const url = draftUrl.trim();
  const valid = /^https?:\/\//i.test(url) && URL.canParse(url);
  const result = testedUrl === url ? probeResult : null;

  if (!open) return null;

  const applyAndProbe = () => {
    setTestedUrl(url);
    onProbe(url);
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div
        className="glass-panel"
        onClick={(e) => e.stopPropagation()}
        style={{
          width: 'min(520px, 92vw)',
          borderRadius: 14,
          overflow: 'hidden',
          background: '#fffdf6',
        }}
      >
        <div
          style={{
            padding: '14px 18px',
            borderBottom: '1px solid var(--border-subtle)',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            background: '#f3ede1',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <Radio size={15} color="#306a55" />
            <span className="display-font" style={{ fontSize: 17, fontWeight: 600 }}>
              Live inference
            </span>
          </div>
          <button className="btn-ghost" aria-label="Close dialog" onClick={onClose} style={{ padding: '5px 7px' }}>
            <X size={15} />
          </button>
        </div>

        <div style={{ padding: 18, display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div
            style={{
              padding: '10px 12px',
              borderRadius: 9,
              background: result?.online ? 'var(--sage-soft)' : 'var(--ochre-soft)',
              border: `1px solid ${
                result?.online ? 'rgba(48,106,85, 0.35)' : 'rgba(176, 122, 30, 0.35)'
              }`,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 10,
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 12 }}>
              {result?.online ? (
                <CheckCircle2 size={16} color="#306a55" />
              ) : (
                <AlertCircle size={16} color="#b57b28" />
              )}
              <div>
                <div style={{ fontWeight: 600, color: result?.online ? '#306a55' : '#b57b28' }}>
                  {result?.online
                    ? `Online (${result.latencyMs} ms)`
                    : probing ? 'Testing endpoint…' : result ? 'Endpoint unavailable' : 'Connect your own server'}
                </div>
                <div className="mono" style={{ fontSize: 10.5, color: 'var(--text-secondary)' }}>
                  {result?.online
                    ? `Models: ${result.models.join(', ') || 'default'}`
                    : result?.error || 'Test the connection before sending a prompt.'}
                </div>
              </div>
            </div>
            <button className="btn-ghost" onClick={applyAndProbe} disabled={!valid || probing}>
              <RefreshCw size={12} /> {probing ? 'Probing...' : 'Test'}
            </button>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
            <label className="eyebrow">OpenAI-Compatible Base URL</label>
            <input
              type="text"
              value={draftUrl}
              onChange={(e) => setDraftUrl(e.target.value)}
              className="mono"
              style={{
                background: '#fffdf6',
                border: '1px solid var(--border-strong)',
                borderRadius: 8,
                padding: '8px 10px',
                color: 'var(--text-primary)',
                fontSize: 12.5,
              }}
            />
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 110px', gap: 10 }}>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              <label className="eyebrow">Model ID</label>
              <input
                type="text"
                value={draftModel}
                onChange={(e) => setDraftModel(e.target.value)}
                className="mono"
                style={{
                  background: '#fffdf6',
                  border: '1px solid var(--border-strong)',
                  borderRadius: 8,
                  padding: '8px 10px',
                  color: 'var(--text-primary)',
                  fontSize: 12.5,
                }}
              />
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              <label className="eyebrow">Temp</label>
              <input
                type="number"
                step={0.1}
                min={0}
                max={2}
                value={temperature}
                onChange={(e) =>
                  setTemperature(e.target.value)
                }
                className="mono"
                style={{
                  background: '#fffdf6',
                  border: '1px solid var(--border-strong)',
                  borderRadius: 8,
                  padding: '8px 10px',
                  color: 'var(--text-primary)',
                  fontSize: 12.5,
                }}
              />
            </div>
          </div>

          {result?.models && result.models.length > 0 && (
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              {result.models.map((m) => (
                <button
                  key={m}
                  onClick={() => setDraftModel(m)}
                  className={`btn-ghost mono ${draftModel === m ? 'active' : ''}`}
                  style={{ fontSize: 11 }}
                >
                  {m}
                </button>
              ))}
            </div>
          )}

          <div
            className="mono"
            style={{
              fontSize: 10.5,
              color: 'var(--text-muted)',
              padding: '8px 10px',
              borderRadius: 8,
              background: '#f3ede1',
              border: '1px solid var(--border-subtle)',
            }}
          >
            Prompts and images go directly to the URL above. Use a trusted endpoint that allows this site through CORS. 127.0.0.1 refers to this device.
          </div>

          <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8 }}>
            <button className="btn-ghost" onClick={onClose}>
              Close
            </button>
            <button
              className="btn-ghost"
              style={{ background: '#28251f', borderColor: '#28251f', color: '#fffdf6' }}
              disabled={!valid || !temperature || Number(temperature)<0 || Number(temperature)>2}
              onClick={() => {
                onUpdateConfig({ ...config, baseUrl: url, model: draftModel.trim(), temperature: Number(temperature) });
                if (!liveMode) onEnableLiveMode();
                onClose();
              }}
            >
              Save &amp; {liveMode ? 'Keep Live' : 'Enter Live Mode'}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
