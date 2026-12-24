import React, { useState } from 'react';
import {
  BookOpen,
  Settings,
  Radio,
} from 'lucide-react';
import { ViewMode } from '../engine/GlimmerScene';

interface TopBarProps {
  viewMode: ViewMode;
  onChangeView: (v: ViewMode) => void;
  liveMode: boolean;
  onToggleLive: () => void;
  onOpenLiveConfig: () => void;
  onOpenFieldGuide: () => void;
  showLabels: boolean;
  onToggleLabels: () => void;
  reduceMotion: boolean;
  onToggleReduceMotion: () => void;
}

const NAV_ITEMS: { id: ViewMode; label: string }[] = [
  { id: 'model', label: 'Model' },
  { id: 'layer', label: 'Layer' },
  { id: 'dflash', label: 'DFlash-2' },
  { id: 'vision', label: 'Vision' },
  { id: 'parameters', label: 'Parameters' },
];

export const TopBar: React.FC<TopBarProps> = ({
  viewMode,
  onChangeView,
  liveMode,
  onToggleLive,
  onOpenLiveConfig,
  onOpenFieldGuide,
  showLabels,
  onToggleLabels,
  reduceMotion,
  onToggleReduceMotion,
}) => {
  const [settingsOpen, setSettingsOpen] = useState(false);

  React.useEffect(()=>{
    if(!settingsOpen)return;
    const dismiss=(e:PointerEvent)=>{if(!(e.target as Element).closest('.tools'))setSettingsOpen(false)};
    window.addEventListener('pointerdown',dismiss);
    return ()=>window.removeEventListener('pointerdown',dismiss);
  },[settingsOpen]);
  return (
    <header>
      <div className="brand">
        <img src="./glimmer.svg" width="36" height="36" alt=""/>
        Glimmer <span>Atlas</span>
      </div>
      <nav aria-label="Architecture views">
        {NAV_ITEMS.map(item=><button key={item.id} aria-pressed={viewMode===item.id}
          onClick={()=>onChangeView(item.id)}>{item.label}</button>)}
      </nav>
      <div className="tools">
        <button className="btn-ghost" onClick={liveMode ? onToggleLive : onOpenLiveConfig} title={liveMode?'Return to replay':'Configure live inference'}>
          <Radio size={16}/><span>{liveMode ? 'Replay' : 'Live'}</span>
        </button>
        <button className="btn-ghost" onClick={onOpenFieldGuide} title="Field guide (?)"><BookOpen size={16}/><span>Field guide</span></button>
        <button className="btn-ghost" onClick={()=>setSettingsOpen(o=>!o)} title="Display settings"><Settings size={16}/></button>
        {settingsOpen && (
          <div
            className="glass-panel"
            style={{
              position: 'absolute',
              top: 44,
              right: 0,
              width: 244,
              borderRadius: 11,
              padding: 14,
              zIndex: 55,
              background: '#fffdf6',
            }}
          >
            <div className="eyebrow" style={{ marginBottom: 10 }}>
              Display & shortcuts
            </div>
            <label
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                fontSize: 12.5,
                padding: '6px 0',
                cursor: 'pointer',
              }}
            >
              <span>Show labels (L)</span>
              <input type="checkbox" checked={showLabels} onChange={onToggleLabels} />
            </label>
            <label
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                fontSize: 12.5,
                padding: '6px 0',
                cursor: 'pointer',
              }}
            >
              <span>Reduce Motion</span>
              <input type="checkbox" checked={reduceMotion} onChange={onToggleReduceMotion} />
            </label>
            <div
              style={{
                marginTop: 10,
                paddingTop: 10,
                borderTop: '1px solid var(--border-subtle)',
                fontSize: 10.5,
                color: 'var(--text-muted)',
                display: 'grid',
                gap: 4,
              }}
              className="mono"
            >
              <div>F · Toggle focus mode</div>
              <div>Space · Play / Pause flow</div>
              <div>← / → · Step layer or token</div>
              <div>R · Reset view · Esc · Model</div>
              <div>? · Field guide</div>
            </div>
          </div>
        )}
      </div>
    </header>
  );
};
