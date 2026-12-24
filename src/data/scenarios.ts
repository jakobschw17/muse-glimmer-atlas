// Curated high-fidelity inference traces + deterministic activation / lattice / logit synthesis
// tailored to Meta's Muse Glimmer 1.5 30B + ViT-G/14 + DFlash-2 (Block-16).

export type TokenKind = 'vision' | 'prompt' | 'generated' | 'draft_accepted' | 'draft_rejected' | 'bonus';

export interface CandidateToken {
  text: string;
  tokenId: number;
  rawLogit: number; // before 20 * tanh(z / 20) softcapping
  softcappedLogit: number;
  prob: number;
}

export interface DFlashDraftSlot {
  slot: number; // 0..15 (0 is anchor, 1..15 are parallel MASK -> drafted)
  draftedToken: string;
  tokenId: number;
  status: 'anchor' | 'accepted' | 'rejected' | 'discarded';
  bonusToken?: string;
  confidence: number;
  convCoupling: number; // strength of 2-tap dynamic conv from slot-1
  topCandidates: { text: string; score: number; selected: boolean }[];
}

export interface DFlashCycle {
  cycleIndex: number;
  anchorTokenIndex: number;
  anchorText: string;
  acceptedCount: number; // how many of 15 drafted tokens passed target verification
  totalEmitted: number; // acceptedCount + 1 bonus token
  effectiveSpeedup: number;
  slots: DFlashDraftSlot[];
}

export interface TraceToken {
  index: number;
  text: string;
  tokenId: number;
  kind: TokenKind;
  draftCycle?: number; // which DFlash-2 burst produced it
  draftSlot?: number;
  topNext: CandidateToken[];
  visionRelevance: number; // 0..1 how strongly this token attends to visual tokens
  globalAttentionStrength: number; // 0..1 activity in NoPE global layers
}

export interface VisionPreset {
  id: 'code_ui' | 'blueprint' | 'video_robot';
  title: string;
  subtitle: string;
  modality: 'image' | 'video';
  resolution: string;
  rawPatches: number;
  mergedTokens: number;
  frames: number;
  accentHex: string;
}

export interface InferenceScenario {
  id: string;
  title: string;
  shortTitle: string;
  tag: string;
  description: string;
  hasVision: boolean;
  visionPreset?: VisionPreset;
  contextLengthLabel: string;
  promptSummary: string;
  tokens: TraceToken[];
  dflashCycles: DFlashCycle[];
}

export function softcapLogit(raw: number, cap = 20.0): number {
  return cap * Math.tanh(raw / cap);
}

export function computeSoftmaxWithTemp(
  candidates: CandidateToken[],
  temperature: number,
  useSoftcap = true
): (CandidateToken & { adjProb: number })[] {
  const t = Math.max(0.05, temperature);
  const scores = candidates.map((c) => (useSoftcap ? c.softcappedLogit : c.rawLogit) / t);
  const maxS = Math.max(...scores);
  const exps = scores.map((s) => Math.exp(s - maxS));
  const sum = exps.reduce((a, b) => a + b, 0);
  return candidates.map((c, i) => ({
    ...c,
    adjProb: exps[i] / sum,
  }));
}

function makeCandidates(items: [string, number, number][]): CandidateToken[] {
  const raw = items.map(([text, tokenId, rawLogit]) => ({
    text,
    tokenId,
    rawLogit,
    softcappedLogit: softcapLogit(rawLogit, 20.0),
    prob: 0,
  }));
  const maxL = Math.max(...raw.map((r) => r.softcappedLogit));
  const exps = raw.map((r) => Math.exp(r.softcappedLogit - maxL));
  const sum = exps.reduce((a, b) => a + b, 0);
  return raw.map((r, i) => ({ ...r, prob: exps[i] / sum }));
}

function buildDFlashCycle(
  cycleIndex: number,
  anchorTokenIndex: number,
  anchorText: string,
  drafted: string[],
  acceptedCount: number,
  bonusToken: string,
  altPool: string[][]
): DFlashCycle {
  const slots: DFlashDraftSlot[] = [];
  for (let s = 0; s < 16; s++) {
    const isAnchor = s === 0;
    const tok = isAnchor ? anchorText : drafted[s - 1] ?? '·';
    let status: DFlashDraftSlot['status'] = 'anchor';
    if (!isAnchor) {
      if (s <= acceptedCount) status = 'accepted';
      else if (s === acceptedCount + 1) status = 'rejected';
      else status = 'discarded';
    }
    const alts = altPool[s] ?? [tok, 'the', 'return', 'data'];
    const topCandidates = alts.slice(0, 5).map((t, idx) => ({
      text: idx === 0 ? tok : t,
      score: Math.max(0.04, (idx === 0 ? 0.62 - s * 0.022 : 0.21 / (idx + 0.6)) + (s % 3) * 0.02),
      selected: idx === 0,
    }));
    slots.push({
      slot: s,
      draftedToken: tok,
      tokenId: 12000 + ((cycleIndex * 997 + s * 419 + tok.charCodeAt(0) * 31) % 180000),
      status,
      bonusToken: status === 'rejected' ? bonusToken : undefined,
      confidence: isAnchor ? 1.0 : Math.max(0.18, 0.96 - s * 0.046),
      convCoupling: isAnchor ? 0 : Math.min(0.98, 0.58 + (s % 4) * 0.11),
      topCandidates,
    });
  }
  const totalEmitted = acceptedCount + 1;
  return {
    cycleIndex,
    anchorTokenIndex,
    anchorText,
    acceptedCount,
    totalEmitted,
    effectiveSpeedup: Number((totalEmitted / 1.38).toFixed(1)),
    slots,
  };
}

export const VISION_PRESETS: Record<VisionPreset['id'], VisionPreset> = {
  code_ui: {
    id: 'code_ui',
    title: 'IDE Profiling Screenshot',
    subtitle: '14×14 spatial patches → 2×2 merge → 1,024 visual tokens',
    modality: 'image',
    resolution: '896 × 896 px',
    rawPatches: 4096,
    mergedTokens: 1024,
    frames: 1,
    accentHex: '#34d399',
  },
  blueprint: {
    id: 'blueprint',
    title: 'Thermal Fin CAD Schematic',
    subtitle: 'High-res technical diagram (up to 4,096 visual tokens)',
    modality: 'image',
    resolution: '1792 × 896 px',
    rawPatches: 8192,
    mergedTokens: 2048,
    frames: 1,
    accentHex: '#2dd4bf',
  },
  video_robot: {
    id: 'video_robot',
    title: 'Robotic Arm 2-Frame Tubelets',
    subtitle: 'Temporal patch_temporal=2 with 4× video compression',
    modality: 'video',
    resolution: '448 × 448 × 8f',
    rawPatches: 4096,
    mergedTokens: 512,
    frames: 8,
    accentHex: '#38bdf8',
  },
};

export const SCENARIOS: InferenceScenario[] = [
  {
    id: 'agentic_dflash',
    title: 'Agentic Code Patch · DFlash-2 Burst',
    shortTitle: 'Agentic Code + DFlash-2',
    tag: 'DFlash-2 Block-16',
    description:
      'Muse Glimmer 1.5 generates a fused Triton/Helion kernel patch while DFlash-2 drafts 16 tokens in parallel and verifies 8+ tokens per target pass.',
    hasVision: false,
    contextLengthLabel: '18.4K tokens (Local SWA + Global NoPE)',
    promptSummary: 'Fix the race condition in the KV block scale reduction kernel',
    tokens: [
      {
        index: 0,
        text: 'Fix',
        tokenId: 18422,
        kind: 'prompt',
        visionRelevance: 0.05,
        globalAttentionStrength: 0.42,
        topNext: makeCandidates([
          [' the', 279, 14.2],
          [' race', 12044, 12.1],
          [' KV', 49811, 10.4],
          [' kernel', 16210, 9.8],
          [' this', 420, 8.9],
        ]),
      },
      {
        index: 1,
        text: ' the',
        tokenId: 279,
        kind: 'prompt',
        visionRelevance: 0.04,
        globalAttentionStrength: 0.35,
        topNext: makeCandidates([
          [' NVFP4', 184210, 15.8],
          [' race', 12044, 13.4],
          [' scale', 9820, 11.2],
          [' block', 2565, 10.6],
          [' reduction', 14219, 9.4],
        ]),
      },
      {
        index: 2,
        text: ' NVFP4',
        tokenId: 184210,
        kind: 'prompt',
        visionRelevance: 0.05,
        globalAttentionStrength: 0.72,
        topNext: makeCandidates([
          [' kernel', 16210, 16.4],
          [' block', 2565, 14.9],
          [' scale', 9820, 13.1],
          [' KV', 49811, 11.7],
          [' quant', 31022, 10.1],
        ]),
      },
      {
        index: 3,
        text: ' kernel',
        tokenId: 16210,
        kind: 'prompt',
        visionRelevance: 0.06,
        globalAttentionStrength: 0.68,
        topNext: makeCandidates([
          [':', 25, 15.2],
          [' race', 12044, 13.9],
          [' reduction', 14219, 12.3],
          [' in', 304, 11.2],
          [' sync', 19402, 10.1],
        ]),
      },
      {
        index: 4,
        text: ' →',
        tokenId: 200142,
        kind: 'prompt',
        visionRelevance: 0.04,
        globalAttentionStrength: 0.81,
        topNext: makeCandidates([
          ['def', 755, 17.6],
          ['@hl', 88412, 16.1],
          ['async', 7621, 12.4],
          ['#', 2, 11.8],
          ['import', 1175, 10.2],
        ]),
      },
      // DFlash-2 Cycle 0 emits 8 accepted + 1 bonus in ONE target verification pass!
      {
        index: 5,
        text: 'def',
        tokenId: 755,
        kind: 'draft_accepted',
        draftCycle: 0,
        draftSlot: 1,
        visionRelevance: 0.04,
        globalAttentionStrength: 0.58,
        topNext: makeCandidates([
          [' scale_kv', 144210, 17.9],
          [' reduce_fp4', 151002, 15.2],
          [' quantize', 74211, 13.8],
          [' fuse', 44120, 12.1],
          [' pack', 8890, 10.5],
        ]),
      },
      {
        index: 6,
        text: ' scale_kv',
        tokenId: 144210,
        kind: 'draft_accepted',
        draftCycle: 0,
        draftSlot: 2,
        visionRelevance: 0.04,
        globalAttentionStrength: 0.64,
        topNext: makeCandidates([
          ['(x,', 4419, 18.4],
          ['(k,', 4421, 16.1],
          ['(q,', 4429, 13.2],
          ['(', 7, 12.4],
          ['_block', 19220, 11.0],
        ]),
      },
      {
        index: 7,
        text: '(x,',
        tokenId: 4419,
        kind: 'draft_accepted',
        draftCycle: 0,
        draftSlot: 3,
        visionRelevance: 0.03,
        globalAttentionStrength: 0.51,
        topNext: makeCandidates([
          [' block', 2565, 17.2],
          [' scale', 9820, 15.8],
          [' eps', 11920, 12.9],
          [' dim', 5520, 11.4],
          [' mask', 8922, 10.3],
        ]),
      },
      {
        index: 8,
        text: ' block',
        tokenId: 2565,
        kind: 'draft_accepted',
        draftCycle: 0,
        draftSlot: 4,
        visionRelevance: 0.03,
        globalAttentionStrength: 0.49,
        topNext: makeCandidates([
          ['=16):', 98421, 18.8],
          ['_size', 11284, 15.4],
          ['=32):', 98439, 13.1],
          [',', 11, 11.9],
          [': int', 22190, 10.8],
        ]),
      },
      {
        index: 9,
        text: '=16):',
        tokenId: 98421,
        kind: 'draft_accepted',
        draftCycle: 0,
        draftSlot: 5,
        visionRelevance: 0.03,
        globalAttentionStrength: 0.62,
        topNext: makeCandidates([
          [' amax', 61029, 17.4],
          [' return', 471, 15.3],
          [' s', 274, 14.1],
          [' x', 865, 12.8],
          [' #', 674, 10.9],
        ]),
      },
      {
        index: 10,
        text: ' amax',
        tokenId: 61029,
        kind: 'draft_accepted',
        draftCycle: 0,
        draftSlot: 6,
        visionRelevance: 0.04,
        globalAttentionStrength: 0.74,
        topNext: makeCandidates([
          [' = x', 28411, 18.1],
          [' = tl', 99120, 16.2],
          [' = torch', 42190, 14.0],
          ['.clamp', 51209, 11.8],
          [' /= ', 33120, 10.4],
        ]),
      },
      {
        index: 11,
        text: ' = x',
        tokenId: 28411,
        kind: 'draft_accepted',
        draftCycle: 0,
        draftSlot: 7,
        visionRelevance: 0.03,
        globalAttentionStrength: 0.59,
        topNext: makeCandidates([
          ['.abs()', 41920, 18.6],
          ['.view', 19422, 15.7],
          ['.amax', 71022, 14.1],
          ['.float', 11924, 11.2],
          [' *', 353, 10.1],
        ]),
      },
      {
        index: 12,
        text: '.abs()',
        tokenId: 41920,
        kind: 'draft_accepted',
        draftCycle: 0,
        draftSlot: 8,
        visionRelevance: 0.03,
        globalAttentionStrength: 0.61,
        topNext: makeCandidates([
          ['.amax(', 71044, 16.9],
          ['.max(', 22910, 16.4],
          ['.reduce', 48120, 13.5],
          ['.clamp', 51209, 11.2],
          [' / 6.0', 89112, 10.8],
        ]),
      },
      {
        index: 13,
        text: '.amax(',
        tokenId: 71044,
        kind: 'bonus',
        draftCycle: 0,
        draftSlot: 9,
        visionRelevance: 0.04,
        globalAttentionStrength: 0.88,
        topNext: makeCandidates([
          ['-1,', 14920, 18.5],
          ['dim=-1', 42019, 16.7],
          ['keepdim', 55102, 13.4],
          ['0)', 15, 10.2],
          ['axis=', 24192, 9.8],
        ]),
      },
      // DFlash-2 Cycle 1
      {
        index: 14,
        text: '-1,',
        tokenId: 14920,
        kind: 'draft_accepted',
        draftCycle: 1,
        draftSlot: 1,
        visionRelevance: 0.03,
        globalAttentionStrength: 0.52,
        topNext: makeCandidates([
          [' keepdim', 55102, 19.1],
          [' True)', 19410, 15.0],
          [' )', 1120, 12.1],
          [' dtype', 29012, 10.4],
          [' out=', 19400, 9.2],
        ]),
      },
      {
        index: 15,
        text: ' keepdim',
        tokenId: 55102,
        kind: 'draft_accepted',
        draftCycle: 1,
        draftSlot: 2,
        visionRelevance: 0.03,
        globalAttentionStrength: 0.54,
        topNext: makeCandidates([
          ['=True)', 49120, 19.5],
          ['=False)', 49128, 11.4],
          [' )', 1120, 10.1],
          [',', 11, 9.8],
          ['=1)', 49144, 8.9],
        ]),
      },
      {
        index: 16,
        text: '=True)',
        tokenId: 49120,
        kind: 'draft_accepted',
        draftCycle: 1,
        draftSlot: 3,
        visionRelevance: 0.04,
        globalAttentionStrength: 0.71,
        topNext: makeCandidates([
          [' return', 471, 17.8],
          [' / 6.0', 89112, 16.2],
          ['.to(', 14928, 14.9],
          [' + 1e-8', 66102, 12.4],
          [' * 0.196', 99124, 10.6],
        ]),
      },
      {
        index: 17,
        text: ' return',
        tokenId: 471,
        kind: 'bonus',
        draftCycle: 1,
        draftSlot: 4,
        visionRelevance: 0.04,
        globalAttentionStrength: 0.82,
        topNext: makeCandidates([
          [' pack_fp4', 188201, 18.2],
          [' x /', 19420, 16.5],
          [' amax', 61029, 14.3],
          [' quant(', 74219, 12.7],
          [' (x,', 2819, 11.1],
        ]),
      },
    ],
    dflashCycles: [
      buildDFlashCycle(
        0,
        4,
        '→',
        [
          'def',
          ' scale_kv',
          '(x,',
          ' block',
          '=16):',
          ' amax',
          ' = x',
          '.abs()',
          '.max(',
          '-1)',
          ' scale',
          ' = amax',
          ' / 6.0',
          ' return',
          ' fp4',
        ],
        8,
        '.amax(',
        [
          ['→'],
          ['def', '@hl', 'async', 'class', 'fn'],
          [' scale_kv', ' reduce_fp4', ' quant_kv', ' pack_kv', ' fuse'],
          ['(x,', '(k,', '(q,', '(kv,', '(t,'],
          [' block', ' scale', ' eps', ' dim', ' g'],
          ['=16):', '=32):', '_size', ': int', ','],
          [' amax', ' s', ' return', ' x', ' #'],
          [' = x', ' = tl', ' = torch', '.clamp', ' :='],
          ['.abs()', '.view', '.amax', '.float', '.to'],
          ['.max(', '.amax(', '.reduce', '.clamp', ' / 6'],
          ['-1)', '-1,', 'dim=-1', '0)', 'axis='],
          [' scale', ' s', ' inv', ' fp8', ' return'],
          [' = amax', ' = s', ' /= 6', '.clamp', ' *'],
          [' / 6.0', ' / 448', '.to', ' + 1e-8', ' *'],
          [' return', ' yield', ' q', ' out', ' x'],
          [' fp4', ' pack', ' (x,', ' q,', ' s'],
        ]
      ),
      buildDFlashCycle(
        1,
        13,
        '.amax(',
        [
          '-1,',
          ' keepdim',
          '=True)',
          ' / 6.0',
          ' return',
          ' pack_fp4',
          '(x,',
          ' amax)',
          ' # sync',
          ' done',
          ' with',
          ' warp',
          ' barrier',
          ' fp8',
          ' scale',
        ],
        3,
        ' return',
        [
          ['.amax('],
          ['-1,', 'dim=-1', 'keepdim', '0,', 'axis='],
          [' keepdim', ' True)', ' out=', ' dtype', ')'],
          ['=True)', '=False)', '=1)', ',', ')'],
          [' / 6.0', ' return', '.to(', ' + 1e-8', '.clamp'],
          [' return', ' scale', ' s =', ' q =', ' out'],
          [' pack_fp4', ' x /', ' quant', ' (x,', ' amax'],
          ['(x,', '(q,', '(kv,', '(s,', '(out'],
          [' amax)', ' scale)', ' 16)', ' fp8)', ' True)'],
          [' # sync', ' # ok', '\n', ' ;', ' )'],
          [' done', ' warp', ' block', ' barrier', ' end'],
          [' with', ' in', ' for', ' by', ' on'],
          [' warp', ' tile', ' lane', ' CTA', ' SM'],
          [' barrier', ' sync', ' fence', ' mask', ' sum'],
          [' fp8', ' bf16', ' nvfp4', ' int4', ' e4m3'],
          [' scale', ' bias', ' norm', ' out', ' kv'],
        ]
      ),
    ],
  },
  {
    id: 'multimodal_vision',
    title: 'Multimodal UI Vision · ViT-G/14 → LLM',
    shortTitle: 'Vision UI + Reasoning',
    tag: 'ViT-G/14 + 52L',
    description:
      'Perception Encoder slices an 896×896 IDE profiling screenshot into 14×14 patches, applies 2×2 pixel-shuffle + GELU adapter, and injects 1,024 visual tokens into Muse Glimmer 1.5.',
    hasVision: true,
    visionPreset: VISION_PRESETS.code_ui,
    contextLengthLabel: '1,024 visual + 312 text tokens',
    promptSummary: '<image> Which GPU kernel dominates latency in this flamegraph?',
    tokens: [
      {
        index: 0,
        text: '<image>',
        tokenId: 200092,
        kind: 'vision',
        visionRelevance: 1.0,
        globalAttentionStrength: 0.92,
        topNext: makeCandidates([
          ['[vis#001]', 200092, 16.5],
          ['Which', 14210, 14.1],
          ['The', 791, 11.4],
          ['Analyze', 44129, 10.9],
          ['Describe', 39201, 9.8],
        ]),
      },
      {
        index: 1,
        text: '×1024 patches',
        tokenId: 200092,
        kind: 'vision',
        visionRelevance: 1.0,
        globalAttentionStrength: 0.95,
        topNext: makeCandidates([
          [' Which', 14210, 16.8],
          [' Find', 8922, 13.5],
          [' What', 3639, 12.9],
          [' Explain', 31029, 11.4],
          [' Look', 11840, 9.7],
        ]),
      },
      {
        index: 2,
        text: ' Which',
        tokenId: 14210,
        kind: 'prompt',
        visionRelevance: 0.45,
        globalAttentionStrength: 0.55,
        topNext: makeCandidates([
          [' kernel', 16210, 16.1],
          [' layer', 6610, 14.2],
          [' trace', 11290, 12.6],
          [' span', 9412, 11.0],
          [' function', 734, 10.3],
        ]),
      },
      {
        index: 3,
        text: ' kernel',
        tokenId: 16210,
        kind: 'prompt',
        visionRelevance: 0.62,
        globalAttentionStrength: 0.71,
        topNext: makeCandidates([
          [' dominates', 42019, 16.8],
          [' takes', 5097, 14.4],
          [' stalls', 58120, 12.9],
          [' uses', 5829, 11.3],
          [' runs', 11920, 10.2],
        ]),
      },
      {
        index: 4,
        text: ' dominates',
        tokenId: 42019,
        kind: 'prompt',
        visionRelevance: 0.76,
        globalAttentionStrength: 0.79,
        topNext: makeCandidates([
          [' latency?', 48921, 17.4],
          [' time?', 8920, 14.8],
          [' GPU', 19412, 13.1],
          [' this', 420, 11.7],
          [' the', 279, 10.9],
        ]),
      },
      {
        index: 5,
        text: ' latency?',
        tokenId: 48921,
        kind: 'prompt',
        visionRelevance: 0.88,
        globalAttentionStrength: 0.91,
        topNext: makeCandidates([
          [' flash_mla', 178210, 17.5],
          [' gemm_nvfp4', 184220, 16.9],
          [' The', 791, 14.2],
          [' SwiGLU', 169412, 13.1],
          [' RMSNorm', 155920, 10.4],
        ]),
      },
      {
        index: 6,
        text: ' gemm_nvfp4',
        tokenId: 184220,
        kind: 'draft_accepted',
        draftCycle: 0,
        draftSlot: 1,
        visionRelevance: 0.94,
        globalAttentionStrength: 0.89,
        topNext: makeCandidates([
          [' takes', 5097, 18.2],
          [' accounts', 11492, 15.9],
          [' consumes', 29412, 13.7],
          [' spans', 38410, 12.4],
          [' (64%', 77210, 11.8],
        ]),
      },
      {
        index: 7,
        text: ' takes',
        tokenId: 5097,
        kind: 'draft_accepted',
        draftCycle: 0,
        draftSlot: 2,
        visionRelevance: 0.82,
        globalAttentionStrength: 0.68,
        topNext: makeCandidates([
          [' 64.2%', 99210, 18.9],
          [' 64%', 77214, 16.1],
          [' most', 1455, 13.4],
          [' 4.8ms', 81920, 12.2],
          [' over', 927, 10.9],
        ]),
      },
      {
        index: 8,
        text: ' 64.2%',
        tokenId: 99210,
        kind: 'draft_accepted',
        draftCycle: 0,
        draftSlot: 3,
        visionRelevance: 0.96,
        globalAttentionStrength: 0.85,
        topNext: makeCandidates([
          [' of', 315, 19.1],
          [' total', 2860, 15.2],
          [' GPU', 19412, 13.8],
          [' wall', 7102, 11.4],
          [' (4.8', 81921, 10.6],
        ]),
      },
      {
        index: 9,
        text: ' of',
        tokenId: 315,
        kind: 'draft_accepted',
        draftCycle: 0,
        draftSlot: 4,
        visionRelevance: 0.54,
        globalAttentionStrength: 0.51,
        topNext: makeCandidates([
          [' step', 3094, 18.3],
          [' frame', 3812, 16.0],
          [' total', 2860, 14.9],
          [' decode', 19422, 13.8],
          [' kernel', 16210, 11.7],
        ]),
      },
      {
        index: 10,
        text: ' step',
        tokenId: 3094,
        kind: 'draft_accepted',
        draftCycle: 0,
        draftSlot: 5,
        visionRelevance: 0.68,
        globalAttentionStrength: 0.62,
        topNext: makeCandidates([
          [' time', 892, 18.7],
          [' latency', 19842, 16.4],
          [' budget', 7420, 13.1],
          [' compute', 11290, 11.8],
          [' duration', 14920, 10.5],
        ]),
      },
      {
        index: 11,
        text: ' time',
        tokenId: 892,
        kind: 'draft_accepted',
        draftCycle: 0,
        draftSlot: 6,
        visionRelevance: 0.65,
        globalAttentionStrength: 0.66,
        topNext: makeCandidates([
          [' inside', 4871, 17.2],
          [' during', 2391, 16.6],
          [' across', 4028, 14.8],
          [' at', 520, 13.2],
          ['.', 13, 12.1],
        ]),
      },
      {
        index: 12,
        text: ' inside',
        tokenId: 4871,
        kind: 'bonus',
        draftCycle: 0,
        draftSlot: 7,
        visionRelevance: 0.79,
        globalAttentionStrength: 0.84,
        topNext: makeCandidates([
          [' SwiGLU', 169412, 18.8],
          [' MLP', 44120, 16.2],
          [' layers', 11920, 13.9],
          [' FFN', 38912, 12.8],
          [' down_proj', 98210, 11.4],
        ]),
      },
      {
        index: 13,
        text: ' SwiGLU',
        tokenId: 169412,
        kind: 'generated',
        visionRelevance: 0.88,
        globalAttentionStrength: 0.91,
        topNext: makeCandidates([
          [' FFN.', 38913, 18.4],
          [' down_proj', 98210, 16.7],
          [' blocks.', 9820, 14.2],
          [' layers.', 11921, 12.5],
          ['.', 13, 11.1],
        ]),
      },
    ],
    dflashCycles: [
      buildDFlashCycle(
        0,
        5,
        'latency?',
        [
          ' gemm_nvfp4',
          ' takes',
          ' 64.2%',
          ' of',
          ' step',
          ' time',
          ' during',
          ' SwiGLU',
          ' MLP',
          ' fusion',
          ' across',
          ' all',
          ' 52',
          ' dense',
          ' layers.',
        ],
        6,
        ' inside',
        [
          ['latency?'],
          [' gemm_nvfp4', ' flash_mla', ' The', ' SwiGLU', ' RMSNorm'],
          [' takes', ' accounts', ' consumes', ' spans', ' uses'],
          [' 64.2%', ' 64%', ' 4.8ms', ' most', ' over'],
          [' of', ' total', ' GPU', ' wall', ' step'],
          [' step', ' frame', ' decode', ' total', ' kernel'],
          [' time', ' latency', ' budget', ' compute', ' cost'],
          [' during', ' inside', ' across', ' at', '.'],
          [' SwiGLU', ' MLP', ' FFN', ' attention', ' down_proj'],
          [' MLP', ' FFN', ' blocks', ' layers', ' pass'],
          [' fusion', ' GEMM', ' compute', ' stage', ' execution'],
          [' across', ' in', ' for', ' over', ' on'],
          [' all', ' the', ' 52', ' dense', ' active'],
          [' 52', ' 39', ' 13', ' decoder', ' target'],
          [' dense', ' hybrid', ' local', ' global', ' LLM'],
          [' layers.', ' blocks.', ' passes.', ' steps.', ' ops.'],
        ]
      ),
    ],
  },
  {
    id: 'long_context_1m',
    title: '1M-Context Needle Retrieval · NoPE Global Layers',
    shortTitle: '1M Context NoPE',
    tag: '1,048,576 ctx',
    description:
      'Shows how the 13 Global Full-Attention NoPE layers (rope_theta = 0) retrieve an exact SHA-256 key buried 840,000 tokens back while the 39 Local SWA-2048 layers stay O(1) memory.',
    hasVision: false,
    contextLengthLabel: '842,190 / 1,048,576 tokens',
    promptSummary: 'Retrieve the signing key ID from commit #842k in the monorepo log',
    tokens: [
      {
        index: 0,
        text: '[ctx:842K]',
        tokenId: 200018,
        kind: 'prompt',
        visionRelevance: 0.0,
        globalAttentionStrength: 0.99,
        topNext: makeCandidates([
          [' Retrieve', 29410, 16.2],
          [' Find', 8922, 14.1],
          [' Locate', 34120, 12.8],
          [' Extract', 22810, 11.4],
          [' Verify', 28190, 10.2],
        ]),
      },
      {
        index: 1,
        text: ' Retrieve',
        tokenId: 29410,
        kind: 'prompt',
        visionRelevance: 0.0,
        globalAttentionStrength: 0.78,
        topNext: makeCandidates([
          [' signing', 18422, 16.5],
          [' commit', 5984, 14.9],
          [' key', 1401, 13.7],
          [' the', 279, 12.1],
          [' token', 4037, 10.5],
        ]),
      },
      {
        index: 2,
        text: ' signing',
        tokenId: 18422,
        kind: 'prompt',
        visionRelevance: 0.0,
        globalAttentionStrength: 0.85,
        topNext: makeCandidates([
          [' key', 1401, 18.2],
          [' hash', 4912, 15.1],
          [' cert', 11290, 13.2],
          [' ID', 3110, 11.8],
          [' pub', 8840, 10.4],
        ]),
      },
      {
        index: 3,
        text: ' key:',
        tokenId: 1401,
        kind: 'prompt',
        visionRelevance: 0.0,
        globalAttentionStrength: 0.98,
        topNext: makeCandidates([
          [' ed25519', 142019, 18.8],
          [' sha256', 99120, 15.9],
          [' muse', 77210, 13.4],
          [' 0x9f', 66120, 12.2],
          [' key_', 18429, 10.8],
        ]),
      },
      {
        index: 4,
        text: ' ed25519',
        tokenId: 142019,
        kind: 'draft_accepted',
        draftCycle: 0,
        draftSlot: 1,
        visionRelevance: 0.0,
        globalAttentionStrength: 0.96,
        topNext: makeCandidates([
          [':9f4a', 177412, 19.2],
          ['-prod', 88120, 14.5],
          [':0x', 55120, 12.8],
          ['_', 62, 11.4],
          [' key', 1401, 10.1],
        ]),
      },
      {
        index: 5,
        text: ':9f4a',
        tokenId: 177412,
        kind: 'draft_accepted',
        draftCycle: 0,
        draftSlot: 2,
        visionRelevance: 0.0,
        globalAttentionStrength: 0.97,
        topNext: makeCandidates([
          ['-c21e', 188214, 19.0],
          ['-b04d', 188219, 13.9],
          ['-8812', 188224, 11.8],
          ['77', 4219, 10.6],
          ['00', 410, 9.5],
        ]),
      },
      {
        index: 6,
        text: '-c21e',
        tokenId: 188214,
        kind: 'draft_accepted',
        draftCycle: 0,
        draftSlot: 3,
        visionRelevance: 0.0,
        globalAttentionStrength: 0.95,
        topNext: makeCandidates([
          [' (verified', 41920, 18.4],
          ['-glimmer', 192014, 16.2],
          [' from', 505, 14.1],
          [' at', 520, 12.8],
          ['.', 13, 11.2],
        ]),
      },
      {
        index: 7,
        text: ' (verified',
        tokenId: 41920,
        kind: 'draft_accepted',
        draftCycle: 0,
        draftSlot: 4,
        visionRelevance: 0.0,
        globalAttentionStrength: 0.88,
        topNext: makeCandidates([
          [' @ L52', 155120, 18.1],
          [' via', 3412, 16.4],
          [' in', 304, 14.7],
          [' NoPE', 162109, 13.5],
          [').', 570, 11.9],
        ]),
      },
      {
        index: 8,
        text: ' @ L52',
        tokenId: 155120,
        kind: 'bonus',
        draftCycle: 0,
        draftSlot: 5,
        visionRelevance: 0.0,
        globalAttentionStrength: 0.99,
        topNext: makeCandidates([
          [' NoPE)', 162110, 19.4],
          [' Global)', 142110, 16.2],
          [' full)', 2539, 13.1],
          [' head)', 2010, 11.4],
          ['.', 13, 10.2],
        ]),
      },
    ],
    dflashCycles: [
      buildDFlashCycle(
        0,
        3,
        'key:',
        [
          ' ed25519',
          ':9f4a',
          '-c21e',
          ' (verified',
          ' via',
          ' Global',
          ' NoPE',
          ' KV',
          ' cache',
          ' in',
          ' NVFP4',
          ' 1x16',
          ' block',
          ' mode',
          ').',
        ],
        4,
        ' @ L52',
        [
          ['key:'],
          [' ed25519', ' sha256', ' muse', ' 0x9f', ' key_'],
          [':9f4a', '-prod', ':0x', '_', ' key'],
          ['-c21e', '-b04d', '-8812', '77', '00'],
          [' (verified', '-glimmer', ' from', ' at', '.'],
          [' via', ' @ L52', ' in', ' NoPE', ').'],
          [' Global', ' full', ' 13', ' NVFP4', ' exact'],
          [' NoPE', ' attn', ' layer', ' context', ' span'],
          [' KV', ' cache', ' head', ' key', ' token'],
          [' cache', ' pool', ' bank', ' page', ' block'],
          [' in', ' with', ' using', ' at', ' on'],
          [' NVFP4', ' INT4', ' BF16', ' FP8', ' 4-bit'],
          [' 1x16', ' g32', ' scale', ' format', ' tile'],
          [' block', ' micro', ' tensor', ' cache', ' quant'],
          [' mode', ' precision', ' layout', ' kernel', ' path'],
          [').', '.)', '.', ';', '!'],
        ]
      ),
    ],
  },
  {
    id: 'video_perception',
    title: 'Video Tubelet Motion · 4× Temporal Compression',
    shortTitle: 'Video Tubelets',
    tag: 'Video 2×14×14',
    description:
      '8 video frames enter ViT-G/14 via temporal tubelets (patch_temporal = 2, video_compression_ratio = 4), compressing spatio-temporal motion into 512 fused LLM tokens.',
    hasVision: true,
    visionPreset: VISION_PRESETS.video_robot,
    contextLengthLabel: '512 video + 96 text tokens',
    promptSummary: '<video> Predict the gripper contact phase and torque adjustment',
    tokens: [
      {
        index: 0,
        text: '<video>',
        tokenId: 200091,
        kind: 'vision',
        visionRelevance: 1.0,
        globalAttentionStrength: 0.91,
        topNext: makeCandidates([
          ['[8f→512t]', 200091, 17.1],
          ['Predict', 49120, 14.8],
          ['The', 791, 12.1],
          ['Gripper', 88420, 11.4],
          ['Phase', 24109, 10.2],
        ]),
      },
      {
        index: 1,
        text: '×512 tubelets',
        tokenId: 200091,
        kind: 'vision',
        visionRelevance: 1.0,
        globalAttentionStrength: 0.94,
        topNext: makeCandidates([
          [' Gripper', 88420, 16.9],
          [' Contact', 28190, 15.2],
          [' Predict', 49120, 13.7],
          [' Torque', 51209, 12.0],
          [' Frame', 14210, 10.8],
        ]),
      },
      {
        index: 2,
        text: ' Contact',
        tokenId: 28190,
        kind: 'prompt',
        visionRelevance: 0.84,
        globalAttentionStrength: 0.75,
        topNext: makeCandidates([
          [' phase:', 14209, 17.8],
          [' detected', 11290, 15.4],
          [' at', 520, 13.2],
          [' force', 5402, 12.1],
          [' torque', 51209, 10.9],
        ]),
      },
      {
        index: 3,
        text: ' phase:',
        tokenId: 14209,
        kind: 'prompt',
        visionRelevance: 0.91,
        globalAttentionStrength: 0.87,
        topNext: makeCandidates([
          [' pre-grasp', 114920, 17.9],
          [' micro-slip', 149210, 16.5],
          [' soft-touch', 129410, 14.2],
          [' locked', 11290, 12.1],
          [' approach', 5603, 10.8],
        ]),
      },
      {
        index: 4,
        text: ' pre-grasp',
        tokenId: 114920,
        kind: 'draft_accepted',
        draftCycle: 0,
        draftSlot: 1,
        visionRelevance: 0.95,
        globalAttentionStrength: 0.84,
        topNext: makeCandidates([
          [' →', 200142, 18.6],
          [' at', 520, 15.2],
          [' (f=6)', 89210, 13.9],
          [',', 11, 12.4],
          [' contact', 28190, 11.1],
        ]),
      },
      {
        index: 5,
        text: ' →',
        tokenId: 200142,
        kind: 'draft_accepted',
        draftCycle: 0,
        draftSlot: 2,
        visionRelevance: 0.72,
        globalAttentionStrength: 0.68,
        topNext: makeCandidates([
          [' reduce', 8842, 18.4],
          [' clamp', 51209, 16.1],
          [' damp', 41920, 14.3],
          [' hold', 3772, 12.0],
          [' close', 3345, 10.9],
        ]),
      },
      {
        index: 6,
        text: ' reduce',
        tokenId: 8842,
        kind: 'draft_accepted',
        draftCycle: 0,
        draftSlot: 3,
        visionRelevance: 0.86,
        globalAttentionStrength: 0.79,
        topNext: makeCandidates([
          [' torque', 51209, 19.1],
          [' velocity', 16420, 15.7],
          [' grip', 18422, 13.8],
          [' gain', 7420, 11.9],
          [' Z-force', 99120, 10.4],
        ]),
      },
      {
        index: 7,
        text: ' torque',
        tokenId: 51209,
        kind: 'draft_accepted',
        draftCycle: 0,
        draftSlot: 4,
        visionRelevance: 0.89,
        globalAttentionStrength: 0.82,
        topNext: makeCandidates([
          [' by', 555, 18.7],
          [' to', 311, 16.3],
          [' -18%', 88210, 14.6],
          [' smoothly', 28190, 12.2],
          [' limit', 4018, 10.7],
        ]),
      },
      {
        index: 8,
        text: ' by',
        tokenId: 555,
        kind: 'draft_accepted',
        draftCycle: 0,
        draftSlot: 5,
        visionRelevance: 0.64,
        globalAttentionStrength: 0.59,
        topNext: makeCandidates([
          [' 18%', 88214, 18.2],
          [' 15%', 88211, 16.8],
          [' 22%', 88219, 14.1],
          [' 0.4Nm', 91204, 12.6],
          [' half', 4376, 10.3],
        ]),
      },
      {
        index: 9,
        text: ' 18%',
        tokenId: 88214,
        kind: 'bonus',
        draftCycle: 0,
        draftSlot: 6,
        visionRelevance: 0.92,
        globalAttentionStrength: 0.88,
        topNext: makeCandidates([
          [' (0.42Nm)', 91209, 18.9],
          [' before', 1603, 15.8],
          [' on', 389, 13.4],
          ['.', 13, 12.1],
          [' cleanly', 39201, 10.4],
        ]),
      },
    ],
    dflashCycles: [
      buildDFlashCycle(
        0,
        3,
        'phase:',
        [
          ' pre-grasp',
          ' →',
          ' reduce',
          ' torque',
          ' by',
          ' 15%',
          ' before',
          ' fingertip',
          ' contact',
          ' at',
          ' frame',
          ' t+2',
          ' to',
          ' avoid',
          ' slip.',
        ],
        5,
        ' 18%',
        [
          ['phase:'],
          [' pre-grasp', ' micro-slip', ' soft-touch', ' locked', ' approach'],
          [' →', ' at', ' (f=6)', ',', ' contact'],
          [' reduce', ' clamp', ' damp', ' hold', ' close'],
          [' torque', ' velocity', ' grip', ' gain', ' force'],
          [' by', ' to', ' -18%', ' smoothly', ' limit'],
          [' 15%', ' 18%', ' 22%', ' 0.4Nm', ' half'],
          [' before', ' (0.42Nm)', ' on', ' at', '.'],
          [' fingertip', ' jaw', ' pad', ' object', ' rim'],
          [' contact', ' touch', ' impact', ' grasp', ' closure'],
          [' at', ' on', ' near', ' in', ' by'],
          [' frame', ' step', ' tick', ' slot', ' ms'],
          [' t+2', ' #8', ' 0.2s', ' next', ' end'],
          [' to', ' for', ' and', ' so', ' while'],
          [' avoid', ' prevent', ' stop', ' damp', ' zero'],
          [' slip.', ' bounce.', ' crush.', ' drift.', ' shock.'],
        ]
      ),
    ],
  },
];

// Deterministic realistic 6,656-dim activation synthesis (subsampled cleanly for visualizers)
export function synthesizeHiddenVector(
  tokenId: number,
  layerIndex: number,
  dims = 128
): Float32Array {
  const out = new Float32Array(dims);
  const seed = tokenId * 0.00173 + (layerIndex + 1) * 1.371;
  const isGlobal = layerIndex % 4 === 3;
  const gain = isGlobal ? 1.24 : 0.94;
  for (let i = 0; i < dims; i++) {
    const a = Math.sin(seed + i * 0.37) * 0.55;
    const b = Math.cos(seed * 1.7 - i * 0.89) * 0.35;
    const c = Math.sin(seed * 3.1 + i * 2.13) * 0.22;
    const spike = ((tokenId + layerIndex * 17 + i * 31) % 29 === 0 ? 1.65 : 1.0);
    out[i] = (a + b + c) * gain * spike;
  }
  return out;
}

// Deterministic 16x16 weight tensor sample for any Hugging Face tensor name
export function synthesizeWeightSample(tensorName: string, size = 16): number[][] {
  let hash = 2166136261;
  for (let i = 0; i < tensorName.length; i++) {
    hash ^= tensorName.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  const grid: number[][] = [];
  for (let r = 0; r < size; r++) {
    const row: number[] = [];
    for (let c = 0; c < size; c++) {
      const x = Math.sin((hash & 0xffff) * 0.01 + r * 0.73 + c * 1.19);
      const y = Math.cos((hash >>> 16) * 0.01 - r * 1.41 + c * 0.57);
      // Slight diagonal structure for attention / norm weights
      const diag = tensorName.includes('proj') && Math.abs(r - c) <= 1 ? 0.28 : 0;
      row.push(Number(((x * 0.55 + y * 0.45 + diag) * 0.085).toFixed(4)));
    }
    grid.push(row);
  }
  return grid;
}

// Deterministic 32-head GQA attention matrix (32 Q heads grouped into 2 KV groups × active tokens)
export function synthesizeAttentionWeights(
  layerIndex: number,
  currentTokenIndex: number,
  numTokens: number
): number[][] {
  const isGlobal = layerIndex % 4 === 3;
  const cols = Math.max(1, Math.min(numTokens, currentTokenIndex + 1));
  const matrix: number[][] = [];
  for (let h = 0; h < 32; h++) {
    const kvGroup = h < 16 ? 0 : 1; // 16:1 GQA: heads 0..15 share KV0, heads 16..31 share KV1
    const raw: number[] = [];
    for (let t = 0; t < cols; t++) {
      const dist = cols - 1 - t;
      // Local layers focus heavily on recent tokens; Global NoPE layers attend cleanly to token 0 (sink/vision/needle) & far tokens
      const recency = isGlobal
        ? Math.exp(-dist * 0.12) + (t === 0 ? 1.15 : 0) + (t === 1 ? 0.6 : 0)
        : Math.exp(-dist * 0.58) + (t === 0 ? 0.35 : 0);
      const headMod = 0.5 + 0.5 * Math.sin((layerIndex + 1) * 0.9 + h * 0.61 + t * 1.17 + kvGroup * 2.1);
      raw.push(recency * (0.4 + headMod));
    }
    const sum = raw.reduce((a, b) => a + b, 0) || 1;
    matrix.push(raw.map((v) => v / sum));
  }
  return matrix;
}
