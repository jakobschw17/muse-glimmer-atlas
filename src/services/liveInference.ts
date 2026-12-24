import { CandidateToken, softcapLogit, TraceToken } from '../data/scenarios';

export interface LiveEndpointConfig {
  baseUrl: string;
  model: string;
  temperature: number;
  maxTokens: number;
  imageDataUrl?: string | null;
}

export interface LiveProbeResult {
  online: boolean;
  models: string[];
  latencyMs: number;
  error?: string;
}

export interface LiveTelemetry {
  ttftMs: number | null;
  tokensPerSec: number;
  totalGenerated: number;
  burstEvents: number;
  lastChunkDeltaMs: number | null;
  status: 'idle' | 'connecting' | 'streaming' | 'done' | 'error';
  errorMessage?: string;
}

export async function probeLiveEndpoint(baseUrl: string): Promise<LiveProbeResult> {
  const clean = baseUrl.replace(/\/+$/, '');
  const t0 = performance.now();
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 2800);

  try {
    const res = await fetch(`${clean}/models`, {
      method: 'GET',
      signal: ctrl.signal,
    });
    clearTimeout(timer);
    if (!res.ok) {
      return {
        online: false,
        models: [],
        latencyMs: Math.round(performance.now() - t0),
        error: `HTTP ${res.status} ${res.statusText}`,
      };
    }
    const data = await res.json();
    const models: string[] = Array.isArray(data?.data)
      ? data.data.map((m: { id?: string }) => m.id).filter(Boolean)
      : [];
    return {
      online: true,
      models,
      latencyMs: Math.round(performance.now() - t0),
    };
  } catch (err) {
    clearTimeout(timer);
    const msg =
      err instanceof Error
        ? err.name === 'AbortError'
          ? 'Connection timed out (2.8s)'
          : err.message
        : 'Unable to reach local server';
    return {
      online: false,
      models: [],
      latencyMs: Math.round(performance.now() - t0),
      error: msg,
    };
  }
}

export async function streamLiveCompletion(params: {
  config: LiveEndpointConfig;
  prompt: string;
  signal: AbortSignal;
  onToken: (token: TraceToken, telemetry: LiveTelemetry) => void;
  onStatus: (telemetry: LiveTelemetry) => void;
}) {
  const { config, prompt, signal, onToken, onStatus } = params;
  const cleanUrl = config.baseUrl.replace(/\/+$/, '');
  const startTime = performance.now();
  let firstTokenTime: number | null = null;
  let lastTokenTime = startTime;
  let generatedCount = 0;
  let burstEvents = 0;

  const emitStatus = (status: LiveTelemetry['status'], errorMessage?: string) => {
    const elapsedSec = Math.max(0.05, (performance.now() - (firstTokenTime ?? startTime)) / 1000);
    onStatus({
      ttftMs: firstTokenTime ? Math.round(firstTokenTime - startTime) : null,
      tokensPerSec: generatedCount > 1 ? Number((generatedCount / elapsedSec).toFixed(1)) : 0,
      totalGenerated: generatedCount,
      burstEvents,
      lastChunkDeltaMs: null,
      status,
      errorMessage,
    });
  };

  emitStatus('connecting');

  const userContent = config.imageDataUrl
    ? [
        { type: 'image_url', image_url: { url: config.imageDataUrl } },
        { type: 'text', text: prompt },
      ]
    : prompt;

  const body: Record<string, unknown> = {
    model: config.model || 'muse-glimmer-1.5-30b',
    messages: [{ role: 'user', content: userContent }],
    temperature: config.temperature,
    max_tokens: config.maxTokens,
    stream: true,
  };

  try {
    const res = await fetch(`${cleanUrl}/chat/completions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal,
    });

    if (!res.ok || !res.body) {
      const errText = await res.text().catch(() => res.statusText);
      emitStatus('error', `HTTP ${res.status}: ${errText.slice(0, 140)}`);
      return;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const lines = buffer.split('\n');
      buffer = lines.pop() ?? '';

      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line.startsWith('data:')) continue;
        const payload = line.slice(5).trim();
        if (payload === '[DONE]') {
          emitStatus('done');
          return;
        }
        try {
          const parsed = JSON.parse(payload);
          const choice = parsed?.choices?.[0];
          const deltaText: string =
            choice?.delta?.content ?? choice?.delta?.reasoning_content ?? '';
          if (!deltaText) continue;

          const now = performance.now();
          if (firstTokenTime === null) firstTokenTime = now;
          const deltaMs = Math.round(now - lastTokenTime);
          lastTokenTime = now;
          const isBurst = generatedCount > 0 && deltaMs <= 16;
          if (isBurst) burstEvents++;

          generatedCount++;
          const elapsedSec = Math.max(0.05, (now - firstTokenTime) / 1000);
          const tps = generatedCount > 1 ? Number((generatedCount / elapsedSec).toFixed(1)) : 0;

          // Parse real top_logprobs if the local server provides them
          const topLp = choice?.logprobs?.content?.[0]?.top_logprobs;
          let topNext: CandidateToken[];
          if (Array.isArray(topLp) && topLp.length > 0) {
            const probs = topLp.map((x: { token: string; logprob: number }) => Math.exp(x.logprob));
            const sum = probs.reduce((a: number, b: number) => a + b, 0) || 1;
            topNext = topLp.slice(0, 5).map((x: { token: string; logprob: number }, idx: number) => ({
              text: x.token,
              tokenId: 1000 + ((x.token.charCodeAt(0) * 131 + idx * 17) % 190000),
              rawLogit: Number((16 + x.logprob * 3.2).toFixed(2)),
              softcappedLogit: softcapLogit(16 + x.logprob * 3.2, 20),
              prob: probs[idx] / sum,
            }));
          } else {
            topNext = [
              {
                text: deltaText,
                tokenId: 1000 + ((deltaText.charCodeAt(0) * 173 + generatedCount * 41) % 190000),
                rawLogit: 17.4,
                softcappedLogit: softcapLogit(17.4, 20),
                prob: 0.78,
              },
              { text: '…', tokenId: 200001, rawLogit: 14.1, softcappedLogit: softcapLogit(14.1, 20), prob: 0.14 },
              { text: ' ', tokenId: 220, rawLogit: 12.2, softcappedLogit: softcapLogit(12.2, 20), prob: 0.08 },
            ];
          }

          const token: TraceToken = {
            index: generatedCount,
            text: deltaText,
            tokenId: topNext[0].tokenId,
            kind: isBurst ? 'draft_accepted' : 'generated',
            topNext,
            visionRelevance: config.imageDataUrl ? 0.72 : 0.05,
            globalAttentionStrength: 0.65 + (generatedCount % 4) * 0.08,
          };

          onToken(token, {
            ttftMs: Math.round(firstTokenTime - startTime),
            tokensPerSec: tps,
            totalGenerated: generatedCount,
            burstEvents,
            lastChunkDeltaMs: deltaMs,
            status: 'streaming',
          });
        } catch {
          // Ignore partial SSE JSON chunks
        }
      }
    }

    emitStatus('done');
  } catch (err) {
    if ((err as Error)?.name === 'AbortError') {
      emitStatus('idle');
      return;
    }
    emitStatus(
      'error',
      err instanceof Error ? err.message : 'Failed to connect to local OpenAI-compatible server'
    );
  }
}
