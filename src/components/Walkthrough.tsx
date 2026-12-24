import { useEffect, useRef } from 'react';
import { ArrowRight, ArrowUpRight, PanelRightClose, RotateCcw } from 'lucide-react';
import type { Stage } from '../data/journey';
import type { TraceToken, DFlashCycle } from '../data/scenarios';
import type { ViewMode } from '../engine/GlimmerScene';

interface Props {
  stages: Stage[];
  index: number;
  token: TraceToken;
  cycle: DFlashCycle | null;
  view: ViewMode;
  layer: number;
  onSelect: (i:number)=>void;
  onInspect: ()=>void;
  onCollapse: ()=>void;
  onLayer: (layer:number)=>void;
  onReplay: ()=>void;
}

function Illustration({stage,token,cycle}:{stage:Stage;token:TraceToken;cycle:DFlashCycle|null}) {
  const {op}=stage;
  if(op==='readout'){
    return <div className="guide-probs">{token.topNext.slice(0,3).map((c,i)=>
      <div key={i}><span>{c.text.trim()||'␣'}</span><div><i style={{width:c.prob*100+'%'}}/></div>{(c.prob*100).toFixed(1)}%</div>
    )}</div>
  }
  if(op==='verify' && cycle) {
    return <><div className="guide-slots">{cycle.slots.slice(1).map(s=>
      <span className={s.status} key={s.slot} title={s.draftedToken+' · '+s.status}>{s.status==='accepted'?'✓':s.status==='rejected'?'×':'·'}</span>)}</div><div className="draft-result">Kept {cycle.acceptedCount} · Added 1 · Emitted {cycle.totalEmitted}</div></>
  }
  if(op==='local'||op==='global') return <div className="guide-io"><span>512 per block</span><ArrowRight size={16}/><span>{op==='local'?'4':'16'} of 16 read</span></div>;
  if(op==='stack') return (
    <div className="guide-layers" aria-label="52 layers in 13 groups of four">
      {Array.from({length:52},(_,i)=><i key={i} className={i>=4?'lit':''}/>)}
    </div>
  );
  return <div className="guide-io"><span>{stage.input}</span><ArrowRight size={16}/><span>{stage.output}</span></div>;
}

export function Walkthrough({stages,index,token,cycle,view,layer,onSelect,onInspect,onCollapse,onLayer,onReplay}:Props) {

  const list=useRef<HTMLOListElement>(null);
  useEffect(()=>{
    list.current?.querySelector('[data-status=current]')?.scrollIntoView({block:'nearest'});
  },[index]);
  const subject=view==='vision'?'Vision encoder':view==='dflash'?'Draft verification':view==='layer'?`Layer ${layer+1}`:'Token journey';
  return <aside className="walkthrough glass-panel" aria-label="Guided walkthrough">
      <div className="walk-head">
        <h2>{subject}</h2>
        <button onClick={onInspect}>Inspector <ArrowUpRight size={13}/></button>
        <button onClick={onCollapse} title="Collapse walkthrough (I)"><PanelRightClose size={15}/></button>
      </div>
      <section className="walk-body">
        <div className="walk-summary">
          {view==='model' || view==='layer' ? <><code>{token.text.trim() || '␣'}</code><span>ID {token.tokenId.toLocaleString('en-US')}</span></> : <span>{view==='dflash'&&cycle ? `Anchor · ${cycle.anchorText}` : 'Image to tokens'}</span>}
          <button onClick={onReplay} title="Replay this step"><RotateCcw size={13}/> Replay step</button>
        </div>
        <ol ref={list}>
          {stages.map((s,i)=><li key={s.op} data-status={i===index?'current':i<index?'done':'next'}>
            <button aria-current={i===index?'step':undefined} onClick={()=>onSelect(i)}><i>{i+1}</i>{s.title}</button>
            {i===index && <div className="step-explanation">
              <p>{s.explanation}</p>
              <Illustration stage={s} token={token} cycle={cycle}/>
              {(s.op==='local'||s.op==='global'||s.op==='stack') &&
                <button className="open-layer" onClick={()=>onLayer(s.op==='local'?0:s.op==='global'?3:51)}>
                  Inside layer {s.op==='local'?1:s.op==='global'?4:52} <ArrowUpRight size={13}/>
                </button>}
            </div>}
          </li>)}
        </ol>
        <div className="walk-footer"><span>Illustrative replay</span><span>{index+1} / {stages.length}</span></div>
      </section>
    </aside>;
}
