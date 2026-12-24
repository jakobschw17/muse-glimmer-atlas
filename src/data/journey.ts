import type { ViewMode } from '../engine/GlimmerScene';
import type { TraceToken, VisionPreset, DFlashCycle } from './scenarios';
import type { LayerSpec } from './architecture';

export type Operation =
  | 'embed' | 'local' | 'global' | 'stack' | 'scores' | 'readout'
  | 'norm' | 'qkv' | 'mix' | 'add' | 'expand' | 'contract' | 'residual'
  | 'patch' | 'encode' | 'merge' | 'project'
  | 'tap' | 'diffuse' | 'select' | 'verify';

export interface Stage {
  op: Operation;
  title: string;
  caption: string;
  explanation: string;
  input: string;
  output: string;
  duration: number;
}

export function journey(view: ViewMode, token: TraceToken, layer: LayerSpec,
  vision: VisionPreset, cycle: DFlashCycle | null): Stage[] {
  const name = token.text.trim() || '␣';
  const best = token.topNext[0];
  const next = best?.text.trim() || '␣';
  const full = layer.attentionType === 'full_attention';
  const stage = (op:Operation, title:string, caption:string, explanation:string,
    input:string, output:string, duration=6):Stage => ({op,title,caption,explanation,input,output,duration});
  const image = [
    stage('patch','Divide the input', 'Patch grid',
      vision.frames>1 ? 'Group frames in pairs. Each 14 × 14 region across a pair becomes one visual unit.' :
      'Split the image into 14 × 14 patches. Each patch becomes a list of numbers describing that small region.',
      vision.resolution,'1,536 per patch'),
    stage('encode','Connect the patches','Vision transformer',
      'Across 50 layers, nearby patches share detail. Full attention also links distant parts of the scene.',
      'Patch vectors','Visual features'),
    stage('merge','Merge neighbors','2 × 2 merge',
      'Place four neighboring feature vectors end to end. Each new position represents a larger area of the image.',
      '4 × 1,536','6,144 values'),
    stage('project','Enter the decoder','Vision adapter',
      'The adapter maps each merged feature to the same width as a text embedding. The decoder can now process both together.',
      '6,144 values','6,656 values'),
  ];
  if(view==='vision') return image;
  if(view==='dflash') return [
    stage('tap','Collect five layer states','Feature fusion',
      'The five branches carry information from layers 2, 14, 26, 38 and 50. The drafter combines them into one vector per position.',
      '5 × 6,656','6,656 values'),
    stage('diffuse','Draft in parallel','Parallel draft',
      'One known token anchors 15 empty positions. Five smaller layers exchange information across those positions in parallel.',
      cycle?.anchorText.trim() || 'Anchor','15 proposals'),
    stage('select','Choose candidates','Candidate selection',
      'For each position, the selector narrows the vocabulary to a shortlist. A proposed token is chosen for each slot.',
      'Vocabulary','16 per slot'),
    stage('verify','Check the draft','Target verification',
      cycle ? `The decoder checks the block in one pass. This example keeps the first ${cycle.acceptedCount} proposals and adds one token from the decoder. Later proposals are discarded.` :
      'The decoder checks the proposals together. Only the valid prefix survives, followed by one decoder token.',
      '15 proposals',cycle ? `${cycle.totalEmitted} emitted` : 'Valid prefix',8),
  ];
  if(view==='layer') return [
    stage('norm','Normalize the input','RMSNorm',
      'A copy of the running state is rescaled before attention. The original stays on the bypass path for the first addition.',
      '6,656 values','6,656 values'),
    stage('qkv','Form queries, keys and values','Q · K · V · gate',
      'Queries ask what to find. Keys describe what can match, and values carry the information. A fourth branch controls how much passes through.',
      '1 state','4 projections',8),
    stage('mix','Gather context','Gated attention',
      `Each of 32 query heads weights values from ${full?'all available positions':'a window of up to 2,048 positions'}. Groups of 16 heads share keys and values. The gate scales the result.`,
      '32 × 128','4,096 values',8),
    stage('add','Add the attention update','Residual addition',
      'Project the attention result back to model width, normalize it, then add the original state carried along the upper path.',
      '4,096 values','6,656 values'),
    stage('expand','Expand and gate features','SwiGLU',
      'Two projections widen the state. A smooth gate on one branch controls which features from the other branch pass through.',
      '6,656 values','19,968 features'),
    stage('contract','Return to model width','Down projection',
      'Combine the gated features into a smaller update. Normalize it so it can be added to the state after attention.',
      '19,968 features','6,656 values'),
    stage('residual','Pass on the updated state','Layer output',
      `Add the second update to the state that bypassed the feed-forward block. The result goes to ${layer.index===51?'the output head':`layer ${layer.index+2}`}.`,
      'State + update',layer.index===51?'Output head':`Layer ${layer.index+2}`),
  ];
  if(view==='parameters') return [];
  return [
    ...(token.kind==='vision' ? image : [stage('embed','Embed the token', 'Embedding',
      `The ID for “${name}” selects one row of the embedding table. Its 6,656 numbers are the starting state for this token.`,
      `ID ${token.tokenId.toLocaleString('en-US')}`,'6,656 values')]),
    stage('local','Read nearby context','Layers 1–3',
      'Each blue layer reads the latest 2,048 positions. In this 8,192-position example, only the four blue blocks are in reach.',
      'Local attention','3 layers'),
    stage('global','Read the full context','Layer 4',
      'Layer 4 can read all 16 blocks, including the oldest positions. The lines show which positions are available, not their weights.',
      'Full attention','1 layer'),
    stage('stack','Repeat across the stack','Layers 5–52',
      'The same rhythm repeats 12 more times. Blue sheets read locally, rust sheets read globally. Each layer passes a revised state to the next.',
      '12 × 4 layers','Layer 52',9),
    stage('scores','Score the vocabulary','Output head',
      'The output head compares the final state with every vocabulary entry. It produces a score for each possible next token.',
      '6,656 values','202,048 scores'),
    stage('readout','Predict the next token','Next token',
      `“${next}” has the highest probability here. The bars show the top three after softmax over the example shortlist.`,
      'Top candidate',next,7),
  ];
}
