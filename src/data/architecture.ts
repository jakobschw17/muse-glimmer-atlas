// Exact ground-truth architecture specification pulled from:
// - meta-models/Muse-Glimmer-1.5-30B (config.json & model.safetensors.index.json)
// - meta-models/Muse-Glimmer-1.5-30B-assistant (config.json & model.safetensors header)

export type LayerAttentionType = 'sliding_attention' | 'full_attention';

export interface LayerSpec {
  index: number; // 0..51
  label: string; // L01..L52
  quartetIndex: number; // 0..12
  positionInQuartet: number; // 0..3
  attentionType: LayerAttentionType;
  ropeTheta: number; // 500000 for local, 0 (NoPE) for global
  slidingWindow: number | null; // 2048 for local, null (1M full) for global
  isDFlashTap: boolean; // true for indices [1, 13, 25, 37, 49]
  dflashTapSlot: number | null; // 0..4
  kvPrecisionNVFP4: 'BF16' | 'NVFP4 (1×16)';
  kvPrecisionINT4: 'BF16 / FP16' | 'INT4 (g32)';
}

export interface VisionLayerSpec {
  index: number; // 0..49
  label: string; // V01..V50
  attentionType: 'window_attention' | 'full_attention';
}

export interface TensorMatrixSpec {
  id: string;
  name: string;
  shortLabel: string;
  shape: [number, number];
  params: number;
  dtype: string;
  role: string;
  group: 'attention' | 'mlp' | 'norm' | 'embed' | 'vision' | 'dflash';
  formula: string;
}

export const DFLASH_TARGET_LAYER_IDS = [1, 13, 25, 37, 49] as const;

export const MUSE_GLIMMER_CONFIG = {
  modelId: 'meta-models/Muse-Glimmer-1.5-30B',
  assistantId: 'meta-models/Muse-Glimmer-1.5-30B-assistant',
  releaseDate: 'December 2026',
  license: 'Apache 2.0',
  authors: 'Meta Superintelligence Labs',
  architecture: 'MuseGlimmerForConditionalGeneration',
  draftArchitecture: 'DFlash2DraftModel',

  text: {
    hiddenSize: 6656,
    intermediateSize: 19968, // 3.0x SwiGLU expansion
    numLayers: 52,
    numQuartets: 13,
    numLocalLayers: 39,
    numGlobalLayers: 13,
    numAttentionHeads: 32,
    numKVHeads: 2,
    gqaRatio: 16,
    headDim: 128,
    qDim: 4096, // 32 * 128
    kvDim: 256, // 2 * 128
    slidingWindow: 2048,
    ropeThetaLocal: 500000,
    ropeThetaGlobal: 0, // NoPE on global layers
    qkScaleFactor: 3.87,
    outputMultiplier: 0.19611613513818404, // ~ 1 / sqrt(26)
    finalLogitSoftcapping: 20.0,
    rmsNormEps: 1e-5,
    postNormEps: 1e-8,
    vocabSize: 202048, // 200,000 BPE + 2,048 special tokens
    bpeVocab: 200000,
    specialTokens: 2048,
    maxPositionEmbeddings: 1048576, // 1M+ native context
    tieWordEmbeddings: false,
    gatedAttention: true,
    sandwichNormsPerLayer: 4,
    specialIds: {
      bos: 200000,
      eos: 200001,
      pad: 200018,
      video: 200091,
      image: 200092,
      dflashMask: 201818,
    },
  },

  vision: {
    encoderName: 'Perception Encoder (ViT-G/14)',
    hiddenSize: 1536,
    intermediateSize: 8960,
    numLayers: 50,
    numWindowLayers: 37,
    numFullLayers: 13,
    numAttentionHeads: 16,
    headDim: 96,
    patchSize: 14,
    patchTemporal: 2,
    patchInputDim: 1176, // 3 * 14 * 14 * 2
    posEmbGrid: 32, // 32 x 32 = 1024
    useIJPosEncoding: true,
    ropeTheta: 10000,
    mergeSize: 2, // 2x2 pixel-shuffle -> 4 * 1536 = 6144
    mergedDim: 6144,
    adapterHiddenSize: 4096,
    adapterActivation: 'GELU',
    projectionOutSize: 6656,
    maxVisualTokensPerImage: 4096,
    videoCompressionRatio: 4,
  },

  dflash: {
    name: 'DFlash-2 Block-Diffusion Drafter',
    numLayers: 5,
    hiddenSize: 6656,
    intermediateSize: 19968,
    numAttentionHeads: 32,
    numKVHeads: 8,
    gqaRatio: 4,
    headDim: 128,
    qDim: 4096,
    kvDim: 1024,
    isCausal: false, // Bidirectional block diffusion
    slidingWindow: 2048,
    blockSize: 16,
    maskTokenId: 201818,
    targetLayerIds: [1, 13, 25, 37, 49] as number[],
    fusedFeatureDim: 33280, // 5 * 6656
    convKernelSize: 2,
    convGroupSize: 16,
    convKernelProjDim: 1664, // 2 * 2 * (6656 / 16)
    selectorRank: 256,
    selectorTopK: 16,
    sharedEmbedAndLMHead: true,
  },

  // Exact parameter counts verified from safetensors tensor shapes
  params: {
    embed: 1_344_831_488,
    lmHead: 1_344_831_488,
    llmAttention: 4_430_233_600,
    llmAttentionPerLayer: 85_196_800,
    llmMlp: 20_733_493_248,
    llmMlpPerLayer: 398_721_024,
    llmNorms: 1_391_104,
    llmTotal: 27_854_780_928,
    visionTower: 1_852_635_648,
    visionAdapterAndProj: 69_210_112,
    visionTotal: 1_921_845_760,
    mainTotal: 29_776_626_688,
    dflashFcAndNorm: 221_518_336,
    dflashSelector: 105_152_512,
    dflashConv: 110_889_984,
    dflashAttention: 340_788_480,
    dflashMlp: 1_993_605_120,
    dflashNorms: 205_312,
    dflashTotal: 2_772_159_744,
    combinedTotal: 32_548_786_432,
  },

  quantization: {
    bf16: {
      name: 'BF16 Full Precision',
      shortName: 'BF16',
      targetHw: 'H100 / B200 / Multi-GPU Server',
      accuracyDelta: '0.0% (Baseline)',
      mainWeightsGB: 59.55,
      dflashWeightsGB: 5.54,
      llmBytesPerParam: 2.0,
      globalKVBytesPerElem: 2.0,
      localKVBytesPerElem: 2.0,
      details: 'Full BF16 weights, activations, and KV cache across all 52 layers + ViT-G/14.',
    },
    nvfp4: {
      name: 'NVFP4 (Blackwell QAD)',
      shortName: 'NVFP4',
      targetHw: 'NVIDIA RTX 50-Series / Blackwell Tensor Cores',
      accuracyDelta: '-1.3% avg (QAD)',
      mainWeightsGB: 17.45,
      dflashWeightsGB: 1.56,
      llmBytesPerParam: 0.5625, // 4-bit + FP8 1x16 block scale
      globalKVBytesPerElem: 0.5625, // NVFP4 1x16 blocks, no global scale
      localKVBytesPerElem: 2.0, // Local SWA-2048 stays BF16
      details:
        '1×16 NVFP4 weight blocks with FP8 block scales. NVFP4 activations on SwiGLU FFN; Attention & LM Head remain BF16. Global KV is NVFP4; Local SWA-2048 KV stays BF16.',
    },
    int4: {
      name: 'INT4w / INT8a (Universal QAD)',
      shortName: 'INT4',
      targetHw: 'Apple Silicon M-Series / Pre-Blackwell RTX / AMD / CPU',
      accuracyDelta: '-2.0% avg (QAD)',
      mainWeightsGB: 17.85,
      dflashWeightsGB: 1.60,
      llmBytesPerParam: 0.575, // Asymmetric INT4 g256 + FP16 scale/zp
      globalKVBytesPerElem: 0.625, // Asymmetric INT4 group size 32
      localKVBytesPerElem: 2.0, // Local SWA-2048 stays BF16/FP16
      details:
        'Asymmetric INT4 weights (group size 256) with dynamic per-token symmetric INT8 activations across all linears. Global KV is INT4 (g32); Local SWA-2048 stays FP16.',
    },
  },
} as const;

export const LLM_LAYERS: LayerSpec[] = Array.from({ length: 52 }, (_, index) => {
  const isGlobal = index % 4 === 3;
  const tapSlot = DFLASH_TARGET_LAYER_IDS.indexOf(
    index as (typeof DFLASH_TARGET_LAYER_IDS)[number]
  );
  return {
    index,
    label: `L${String(index + 1).padStart(2, '0')}`,
    quartetIndex: Math.floor(index / 4),
    positionInQuartet: index % 4,
    attentionType: isGlobal ? 'full_attention' : 'sliding_attention',
    ropeTheta: isGlobal ? 0 : 500000,
    slidingWindow: isGlobal ? null : 2048,
    isDFlashTap: tapSlot !== -1,
    dflashTapSlot: tapSlot !== -1 ? tapSlot : null,
    kvPrecisionNVFP4: isGlobal ? 'NVFP4 (1×16)' : 'BF16',
    kvPrecisionINT4: isGlobal ? 'INT4 (g32)' : 'BF16 / FP16',
  };
});

export const VISION_LAYERS: VisionLayerSpec[] = Array.from({ length: 50 }, (_, index) => {
  const isFull = (index < 48 && index % 4 === 3) || index === 49;
  return {
    index,
    label: `V${String(index + 1).padStart(2, '0')}`,
    attentionType: isFull ? 'full_attention' : 'window_attention',
  };
});

export function getLayerTensors(layerIndex: number): TensorMatrixSpec[] {
  const p = `model.language_model.layers.${layerIndex}`;
  return [
    {
      id: 'embed_tokens',
      name: 'model.language_model.embed_tokens.weight',
      shortLabel: 'Token embedding',
      shape: [202048, 6656],
      params: 202048 * 6656,
      dtype: 'BF16',
      role: 'Looks up one row per token ID before the first decoder layer.',
      group: 'embed',
      formula: 'x = E[token_id]',
    },
    {
      id: 'lm_head',
      name: 'lm_head.weight',
      shortLabel: 'Output head',
      shape: [202048, 6656],
      params: 202048 * 6656,
      dtype: 'BF16',
      role: 'Scores every vocabulary item using weights separate from the input embedding.',
      group: 'embed',
      formula: 'z = 0.1961 · h W_headᵀ',
    },
    {
      id: 'input_layernorm',
      name: `${p}.input_layernorm.weight`,
      shortLabel: 'Pre-Attn RMSNorm',
      shape: [6656, 1],
      params: 6656,
      dtype: 'BF16',
      role: 'Normalizes residual stream (ε = 1e-5) before Gated GQA projections.',
      group: 'norm',
      formula: 'x_norm = x / sqrt(mean(x²) + 1e-5) · γ',
    },
    {
      id: 'q_proj',
      name: `${p}.self_attn.q_proj.weight`,
      shortLabel: 'Q Projection (32h)',
      shape: [4096, 6656],
      params: 4096 * 6656,
      dtype: 'BF16',
      role: 'Projects 6,656-dim residual into 32 query heads × 128 dims.',
      group: 'attention',
      formula: 'Q = x_norm W_Qᵀ ∈ ℝ^{32×128}',
    },
    {
      id: 'k_proj',
      name: `${p}.self_attn.k_proj.weight`,
      shortLabel: 'K Projection (2 KV)',
      shape: [256, 6656],
      params: 256 * 6656,
      dtype: 'BF16',
      role: '16:1 GQA compression: only 2 KV heads × 128 dims shared across 32 Q heads.',
      group: 'attention',
      formula: 'K = x_norm W_Kᵀ ∈ ℝ^{2×128}',
    },
    {
      id: 'v_proj',
      name: `${p}.self_attn.v_proj.weight`,
      shortLabel: 'V Projection (2 KV)',
      shape: [256, 6656],
      params: 256 * 6656,
      dtype: 'BF16',
      role: '2 shared value heads dramatically shrink 1M-context KV cache footprint.',
      group: 'attention',
      formula: 'V = x_norm W_Vᵀ ∈ ℝ^{2×128}',
    },
    {
      id: 'attn_gate_proj',
      name: `${p}.self_attn.gate_proj.weight`,
      shortLabel: 'Attention Gate',
      shape: [4096, 6656],
      params: 4096 * 6656,
      dtype: 'BF16',
      role: 'Muse Glimmer signature: multiplicative output gate modulates attention before o_proj.',
      group: 'attention',
      formula: 'y = σ(x_norm W_Gᵀ) ⊙ Attn(Q, K, V; s=3.87)',
    },
    {
      id: 'o_proj',
      name: `${p}.self_attn.o_proj.weight`,
      shortLabel: 'Output Projection',
      shape: [6656, 4096],
      params: 6656 * 4096,
      dtype: 'BF16',
      role: 'Projects gated 4,096-dim multi-head output back into the 6,656-dim residual highway.',
      group: 'attention',
      formula: 'h_attn = y W_Oᵀ ∈ ℝ^{6656}',
    },
    {
      id: 'post_attention_layernorm',
      name: `${p}.post_attention_layernorm.weight`,
      shortLabel: 'Post-Attn RMSNorm',
      shape: [6656, 1],
      params: 6656,
      dtype: 'BF16',
      role: 'Sandwich post-norm (ε = 1e-8) stabilizes deep 52-layer residual magnitude.',
      group: 'norm',
      formula: 'x ← x + RMSNorm(h_attn; ε=1e-8)',
    },
    {
      id: 'mlp_gate_proj',
      name: `${p}.mlp.gate_proj.weight`,
      shortLabel: 'SwiGLU Gate (3×)',
      shape: [19968, 6656],
      params: 19968 * 6656,
      dtype: 'BF16 / NVFP4',
      role: 'Expands 6,656 → 19,968 and passes through SiLU activation.',
      group: 'mlp',
      formula: 'g = SiLU(x_ffn W_gateᵀ)',
    },
    {
      id: 'mlp_up_proj',
      name: `${p}.mlp.up_proj.weight`,
      shortLabel: 'SwiGLU Up (3×)',
      shape: [19968, 6656],
      params: 19968 * 6656,
      dtype: 'BF16 / NVFP4',
      role: 'Parallel 3× expansion multiplied elementwise with SiLU gate.',
      group: 'mlp',
      formula: 'u = x_ffn W_upᵀ',
    },
    {
      id: 'mlp_down_proj',
      name: `${p}.mlp.down_proj.weight`,
      shortLabel: 'SwiGLU Down',
      shape: [6656, 19968],
      params: 6656 * 19968,
      dtype: 'BF16 / NVFP4',
      role: 'Contracts 19,968 → 6,656 followed by post_feedforward_layernorm (ε=1e-8).',
      group: 'mlp',
      formula: 'h_ffn = (g ⊙ u) W_downᵀ',
    },
  ];
}

export const DFLASH_TENSORS: TensorMatrixSpec[] = [
  {
    id: 'fc',
    name: 'fc.weight',
    shortLabel: '5-Layer Tap Fusion',
    shape: [6656, 33280],
    params: 6656 * 33280,
    dtype: 'BF16 / W4A16',
    role: 'Concatenates hidden states from Muse layers [1, 13, 25, 37, 49] (5 × 6,656) into 6,656.',
    group: 'dflash',
    formula: 'c = RMSNorm(W_fc [h₁; h₁₃; h₂₅; h₃₇; h₄₉])',
  },
  {
    id: 'attention_conv',
    name: 'layers.0.attention_conv.kernel_projection.weight',
    shortLabel: 'Dynamic Grouped Conv (k=2)',
    shape: [1664, 6656],
    params: 1664 * 6656 + 2 * 2 * 6656,
    dtype: 'BF16',
    role: 'Input-dependent causal 2-tap grouped conv (group=16) exchanges local syntax across the 16 parallel draft slots.',
    group: 'dflash',
    formula: 'K_dyn = base_kernel + reshape(x W_kprojᵀ, [2, 2, 416])',
  },
  {
    id: 'dflash_attn',
    name: 'layers.0.self_attn.q_proj.weight',
    shortLabel: 'Bidirectional GQA (32Q / 8KV)',
    shape: [4096, 6656],
    params: (4096 + 1024 + 1024 + 4096) * 6656 + 256,
    dtype: 'BF16 / W4A16',
    role: 'Non-causal (is_causal=false) attention with QK-Norm jointly over target context + 16 parallel draft tokens.',
    group: 'dflash',
    formula: 'Attn_bidir(Norm(Q_block), Norm([K_ctx; K_block]), [V_ctx; V_block])',
  },
  {
    id: 'candidate_selector',
    name: 'candidate_selector.predecessor_codebook',
    shortLabel: 'Low-Rank Candidate Selector',
    shape: [202048, 256],
    params: 256 * 6656 + 2 * 202048 * 256,
    dtype: 'BF16',
    role: 'Rank-256 predecessor/successor transition codebooks select top-16 candidates per slot & decode a cohesive path.',
    group: 'dflash',
    formula: 'score(u→v | h_t) = logit_t(v) + (P[u] + h_t W_selᵀ) · S[v]ᵀ',
  },
];

export const VISION_TENSORS: TensorMatrixSpec[] = [
  {
    id: 'patch_embed',
    name: 'model.vision_tower.patch_embedder.patch_embedding.weight',
    shortLabel: 'Tubelet Patch Embed (14×14×2)',
    shape: [1536, 1176],
    params: 1536 * 1176,
    dtype: 'BF16',
    role: 'Slices RGB images / 2-frame video tubelets (3×14×14×2 = 1,176) into 1,536-dim patch tokens.',
    group: 'vision',
    formula: 'p = Conv3D_{14×14×2}(I) + Pos_IJ + RoPE2D(θ=10k)',
  },
  {
    id: 'vit_attn',
    name: 'model.vision_tower.layers.3.attn.q_proj.weight',
    shortLabel: 'ViT-G/14 Attention (16h × 96)',
    shape: [1536, 1536],
    params: 4 * (1536 * 1536 + 1536),
    dtype: 'BF16',
    role: '50-layer Perception Encoder alternating 3:1 window & full attention across image patches.',
    group: 'vision',
    formula: 'MHSA_{16h}(LN(p)) + MLP_{8960, GELU}(LN(p))',
  },
  {
    id: 'vision_adapter',
    name: 'model.vision_adapter.fc1.weight',
    shortLabel: '2×2 Merge + GELU Adapter',
    shape: [4096, 6144],
    params: 4096 * 6144 + 4096 * 4096,
    dtype: 'BF16',
    role: '2×2 spatial pixel-shuffle merges 4×1,536 → 6,144 dims, compressed via 2-layer GELU MLP to 4,096.',
    group: 'vision',
    formula: 'a = W_fc2 · GELU(W_fc1 · PixelShuffle_{2×2}(v))',
  },
  {
    id: 'vision_projection',
    name: 'model.vision_projection.weight',
    shortLabel: 'LLM Space Projection',
    shape: [6656, 4096],
    params: 6656 * 4096,
    dtype: 'BF16',
    role: 'Projects visual tokens directly into Muse Glimmer 1.5’s 6,656-dim residual embedding space.',
    group: 'vision',
    formula: 'e_vis = a W_projᵀ ∈ ℝ^{6656}  (inserted at ID 200092)',
  },
];

// Calculate exact KV cache memory in GB for a given context length and quantization scheme
export function computeKVCacheGB(
  contextTokens: number,
  scheme: 'bf16' | 'nvfp4' | 'int4'
): {
  localGB: number;
  globalGB: number;
  totalGB: number;
  naiveDenseBF16GB: number;
  compressionRatio: number;
} {
  const { numLocalLayers, numGlobalLayers, numKVHeads, headDim, slidingWindow, numAttentionHeads } =
    MUSE_GLIMMER_CONFIG.text;
  const q = MUSE_GLIMMER_CONFIG.quantization[scheme];

  const effectiveLocalTokens = Math.min(contextTokens, slidingWindow);
  // 2 for K and V
  const localBytes =
    numLocalLayers * 2 * numKVHeads * headDim * effectiveLocalTokens * q.localKVBytesPerElem;
  const globalBytes =
    numGlobalLayers * 2 * numKVHeads * headDim * contextTokens * q.globalKVBytesPerElem;

  // Compare against naive standard 52-layer MHA (32 KV heads, full attention, BF16)
  const naiveBytes = 52 * 2 * numAttentionHeads * headDim * contextTokens * 2.0;

  const toGB = (b: number) => b / 1e9;
  const localGB = toGB(localBytes);
  const globalGB = toGB(globalBytes);
  const totalGB = localGB + globalGB;
  const naiveDenseBF16GB = toGB(naiveBytes);

  return {
    localGB,
    globalGB,
    totalGB,
    naiveDenseBF16GB,
    compressionRatio: totalGB > 0 ? naiveDenseBF16GB / totalGB : 1,
  };
}

export function formatParams(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return String(n);
}
