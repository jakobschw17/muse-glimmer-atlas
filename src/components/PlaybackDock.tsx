import React, { useRef, useState } from 'react';
import {
  Play,
  Pause,
  SkipBack,
  SkipForward,
  RotateCcw,
  Radio,
  Send,
  Square,
  ImagePlus,
  ChevronDown,
  BookMarked,
  Sliders,
} from 'lucide-react';
import { InferenceScenario, TraceToken } from '../data/scenarios';
import { LiveTelemetry } from '../services/liveInference';

export type StepGranularity = 'stage' | 'token' | 'layer' | 'dflash';

interface PlaybackDockProps {
  scrubber: React.RefObject<HTMLInputElement|null>;
  onSeek: (v:number)=>void;
  scenarios: InferenceScenario[];
  scenarioIndex: number;
  onSelectScenario: (idx: number) => void;
  tokens: TraceToken[];
  activeTokenIndex: number;
  onSelectToken: (idx: number) => void;
  playing: boolean;
  onTogglePlay: () => void;
  speed: number;
  onCycleSpeed: () => void;
  stepMode: StepGranularity;
  onChangeStepMode: (m: StepGranularity) => void;
  onStepPrev: () => void;
  onStepNext: () => void;
  onReset: () => void;
  stageLabel: string;
  liveMode: boolean;
  liveOnline: boolean;
  livePrompt: string;
  onChangeLivePrompt: (p: string) => void;
  onSendLivePrompt: () => void;
  onStopLiveStream: () => void;
  onToggleLiveMode: () => void;
  onOpenLiveConfig: () => void;
  liveTelemetry: LiveTelemetry;
  liveImageAttached: boolean;
  onAttachLiveImage: (dataUrl: string | null) => void;
}

export const PlaybackDock: React.FC<PlaybackDockProps> = ({
  scrubber,onSeek,
  scenarios,
  scenarioIndex,
  onSelectScenario,
  tokens,
  activeTokenIndex,
  onSelectToken,
  playing,
  onTogglePlay,
  speed,
  onCycleSpeed,
  stepMode,
  onChangeStepMode,
  onStepPrev,
  onStepNext,
  onReset,
  stageLabel,
  liveMode,
  liveOnline,
  livePrompt,
  onChangeLivePrompt,
  onSendLivePrompt,
  onStopLiveStream,
  onToggleLiveMode,
  onOpenLiveConfig,
  liveTelemetry,
  liveImageAttached,
  onAttachLiveImage,
}) => {
  const [scenarioMenuOpen, setScenarioMenuOpen] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const currentScenario = scenarios[scenarioIndex];

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    e.target.value = '';
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        onAttachLiveImage(reader.result);
      }
    };
    reader.readAsDataURL(file);
  };

  const busy = liveTelemetry.status === 'connecting' || liveTelemetry.status === 'streaming';
  const picker = useRef<HTMLDivElement>(null);
  React.useEffect(()=>{
    if(!scenarioMenuOpen)return;
    const dismiss=(e:PointerEvent)=>{if(!picker.current?.contains(e.target as Node)) setScenarioMenuOpen(false)};
    window.addEventListener('pointerdown',dismiss);
    return ()=>window.removeEventListener('pointerdown',dismiss);
  },[scenarioMenuOpen]);
  const track = useRef<HTMLDivElement>(null);
  React.useEffect(()=>{
    const el = track.current?.querySelector('.selected');
    el?.scrollIntoView({block:'nearest',inline:'nearest'});
  },[activeTokenIndex,scenarioIndex]);
  return (
    <div
      className="glass-panel dock"
      style={{
        position: 'fixed',
        left: 20,
        right: 20,
        bottom: 16,
        borderRadius: 12,
        zIndex: 35,
        padding: '10px 16px 11px',
        display: 'flex',
        flexDirection: 'column',
        gap: 9,
      }}
    >
      {/* Top Row: Scenario + Token Chips OR Live Prompt Composer */}
      {!liveMode ? (
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <div ref={picker} style={{ position: 'relative', flexShrink: 0 }}>
            <button
              className="btn-ghost"
              onClick={() => setScenarioMenuOpen((o) => !o)}
              style={{
                background: '#eee7d9',
                borderColor: 'rgba(70,50,24, 0.18)',
                color: 'var(--text-primary)',
                padding: '6px 10px',
              }}
            >
              <BookMarked size={12} color="#ae4323" />
              <span>{currentScenario.shortTitle}</span>
              <ChevronDown size={13} />
            </button>

            {scenarioMenuOpen && (
              <div
                className="glass-panel scenarios"
                style={{
                  position: 'absolute',
                  bottom: 40,
                  left: 0,
                  width: 324,
                  borderRadius: 11,
                  padding: 8,
                  zIndex: 60,
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 4,
                  background: '#fffdf6',
                }}
              >
                <div className="eyebrow" style={{ padding: '4px 8px' }}>
                  Curated Muse Glimmer 1.5 Traces
                </div>
                {scenarios.map((sc, idx) => (
                  <button
                    key={sc.id}
                    onClick={() => {
                      onSelectScenario(idx);
                      setScenarioMenuOpen(false);
                    }}
                    style={{
                      textAlign: 'left',
                      padding: '8px 10px',
                      borderRadius: 8,
                      border:
                        idx === scenarioIndex
                          ? '1px solid rgba(176,67,34,0.45)'
                          : '1px solid transparent',
                      background:
                        idx === scenarioIndex ? 'var(--terracotta-soft)' : 'transparent',
                      cursor: 'pointer',
                      color: 'var(--text-primary)',
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                      <span style={{ fontSize: 12, fontWeight: 600 }}>{sc.shortTitle}</span>
                      <span className="mono" style={{ fontSize: 9.5, color: '#ae4323' }}>
                        {sc.tag}
                      </span>
                    </div>
                    <div style={{ fontSize: 10.5, color: 'var(--text-muted)', marginTop: 2 }}>
                      {sc.promptSummary}
                    </div>
                  </button>
                ))}
              </div>
            )}
          </div>

          <div ref={track} className="track"
            style={{
              flex: 1,
              display: 'flex',
              alignItems: 'center',
              gap: 5,
              overflowX: 'auto',
              padding: '2px 2px',
            }}
          >
            {tokens.map((tok, idx) => (
              <button
                key={`${tok.index}-${tok.text}`}
                onClick={() => onSelectToken(idx)}
                className={`token-pill ${tok.kind} ${idx === activeTokenIndex ? 'selected' : ''}`}
                aria-current={idx===activeTokenIndex ? 'step':undefined} title={`${tok.text} (ID ${tok.tokenId}) · ${tok.kind}`}
              >
                {tok.text}
              </button>
            ))}
          </div>

          <div
            className="mono"
            style={{ fontSize: 11, color: 'var(--text-muted)', flexShrink: 0, paddingLeft: 6 }}
          >
            {activeTokenIndex + 1} / {tokens.length} tokens
          </div>
        </div>
      ) : (
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            style={{ display: 'none' }}
            onChange={handleFileChange}
          />
          <button
            className={`btn-ghost ${liveImageAttached ? 'active' : ''}`}
            onClick={() =>
              liveImageAttached ? onAttachLiveImage(null) : fileInputRef.current?.click()
            }
            title={liveImageAttached ? 'Remove attached image' : 'Attach image for ViT-G/14 Vision Encoder'}
          >
            <ImagePlus size={14} color={liveImageAttached ? '#306a55' : undefined} />
            <span style={{ fontSize: 11.5 }}>{liveImageAttached ? 'Image ✓' : 'Image'}</span>
          </button>

          <input
            type="text"
            value={livePrompt}
            onChange={(e) => onChangeLivePrompt(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !busy) {
                onSendLivePrompt();
              }
            }}
            placeholder="Enter a prompt…"
            style={{
              flex: 1,
              background: '#fffdf6',
              border: '1px solid var(--border-strong)',
              borderRadius: 8,
              padding: '7px 12px',
              color: 'var(--text-primary)',
              fontSize: 12.5,
              outline: 'none',
            }}
          />

          {busy ? (
            <button
              onClick={onStopLiveStream}
              className="btn-ghost"
              style={{
                background: 'var(--mulberry-soft)',
                borderColor: 'rgba(135,62,87, 0.5)',
                color: '#873e57',
              }}
            >
              <Square size={12} fill="#873e57" /> Stop
            </button>
          ) : (
            <button
              disabled={!livePrompt.trim()}
              onClick={onSendLivePrompt}
              className="btn-ghost"
              style={{
                background: '#28251f',
                borderColor: '#28251f',
                color: '#fffdf6',
              }}
            >
              <Send size={13} /> Stream
            </button>
          )}

          <button className="btn-ghost" onClick={onOpenLiveConfig} title="Configure endpoint">
            <Sliders size={13} />
          </button>
        </div>
      )}

      {/* Scrubber Slider OR Live Streaming Output */}
      {!liveMode ? (
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          {stepMode==='stage' ? <input key="stage" className="atlas-slider stage-scrub" type="range" min="0" max="1000"
            aria-label="Progress within step" ref={scrubber} defaultValue={0} onChange={e=>onSeek(Number(e.target.value)/1000)}/> :
          <input key="token"
            type="range"
            min={0}
            max={Math.max(0, tokens.length - 1)}
            value={activeTokenIndex}
            onChange={(e) => onSelectToken(Number(e.target.value))}
            className="atlas-slider" aria-label="Token position"
            style={{ flex: 1, background:`linear-gradient(90deg,#ae4323,#ae4323 ${100*activeTokenIndex/Math.max(1,tokens.length-1)}%,#d9cdb9 0)` }}
          />}
        </div>
      ) : (
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 8,
            overflowX: 'auto',
            minHeight: 24,
          }}
        >
          {tokens.length > 0 ? (
            tokens.slice(-18).map((t, i) => (
              <span
                key={`${t.index}-${i}`}
                className={`token-pill ${t.kind}`}
                style={{ cursor: 'default' }}
              >
                {t.text}
              </span>
            ))
          ) : (
            <span className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
              {liveTelemetry.errorMessage
                ? `⚠ ${liveTelemetry.errorMessage} — start "muse-inference serve" on :8000 or return to Replay`
                : liveOnline
                  ? '● Connected to the configured endpoint — send a prompt to drive the 3D architecture live.'
                  : 'No connection yet. Check the endpoint settings.'}
            </span>
          )}
        </div>
      )}

      {/* Bottom Transport Row */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 12,
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 7 }}>
          <button className="btn-ghost" style={{ padding: '5.5px 7.5px' }} onClick={onReset} title="Reset">
            <RotateCcw size={13} />
          </button>
          <button
            className="btn-ghost"
            style={{ padding: '5.5px 7.5px' }}
            onClick={onStepPrev}
            title="Step previous (←)"
          >
            <SkipBack size={13} />
          </button>
          <button
            onClick={onTogglePlay}
            style={{
              width: 32,
              height: 32,
              borderRadius: 999,
              border: 'none',
              background: '#ae4323',
              color: '#fffdf6',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              cursor: 'pointer',
            }}
            title="Play / Pause (Space)" aria-pressed={playing}
          >
            {playing ? (
              <Pause size={14} fill="#fffdf6" />
            ) : (
              <Play size={14} fill="#fffdf6" style={{ marginLeft: 1 }} />
            )}
          </button>
          <button
            className="btn-ghost"
            style={{ padding: '5.5px 7.5px' }}
            onClick={onStepNext}
            title="Step next (→)"
          >
            <SkipForward size={13} />
          </button>

          <button className="btn-ghost mono" onClick={onCycleSpeed} style={{ fontSize: 11 }}>
            {speed}×
          </button>

          {!liveMode && (
            <div style={{ display: 'inline-flex', alignItems: 'center', gap: 4, marginLeft: 4 }}>
              <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>Step by</span>
              {(['stage','token', 'layer', 'dflash'] as StepGranularity[]).map((m) => (
                <button
                  key={m}
                  onClick={() => onChangeStepMode(m)}
                  className={`btn-ghost ${stepMode === m ? 'active' : ''}`}
                  style={{ padding: '4px 8px', fontSize: 11 }}
                >
                  {m === 'stage' ? 'Stage' : m === 'token' ? 'Token' : m === 'layer' ? 'Layer' : 'DFlash'}
                </button>
              ))}
            </div>
          )}
        </div>

        <div
          className="mono"
          style={{
            fontSize: 11,
            color: 'var(--text-secondary)',
            display: 'flex',
            alignItems: 'center',
            gap: 7,
          }}
        >
          <span
            style={{
              width: 6.5,
              height: 6.5,
              borderRadius: 99,
              background: liveMode ? (liveOnline ? '#306a55' : '#b57b28') : '#ae4323',
            }}
          />
          {liveMode && liveTelemetry.totalGenerated > 0
            ? `${liveTelemetry.tokensPerSec} tok/s · TTFT ${liveTelemetry.ttftMs ?? '—'}ms · ${liveTelemetry.burstEvents} bursts`
            : stageLabel}
        </div>

        <button
          onClick={liveMode ? onToggleLiveMode : onOpenLiveConfig}
          className={`btn-ghost ${liveMode ? 'active' : ''}`}
          style={{ fontSize: 11.5 }}
        >
          <Radio size={13} color={liveMode ? '#306a55' : '#706757'} />
          <span>{liveMode ? 'Return to Replay' : 'Live inference'}</span>
        </button>
      </div>
    </div>
  );
};
