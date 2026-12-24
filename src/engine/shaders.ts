import * as THREE from 'three';

// Printed matrix on a translucent sheet with a fine ink outline.
export function createCellularSheetMaterial(options: {
  color: string;
  secondaryColor?: string;
  cols?: number;
  rows?: number;
  seed?: number;
  opacity?: number;
  bodyFill?: number;
  isGlobal?: boolean;
  isTap?: boolean;
  isRuledLouver?: boolean;
}): THREE.ShaderMaterial {
  const c1 = new THREE.Color(options.color);
  const c2 = new THREE.Color(options.secondaryColor ?? options.color);
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.NormalBlending,
    uniforms: {
      uTime: { value: 0 },
      uColorA: { value: c1 },
      uColorB: { value: c2 },
      uCols: { value: options.cols ?? 14 },
      uRows: { value: options.rows ?? 22 },
      uSeed: { value: options.seed ?? 1.0 },
      uOpacity: { value: options.opacity ?? 0.84 },
      uBodyFill: { value: options.bodyFill ?? 0.42 },
      uActive: { value: 0.0 },
      uHover: { value: 0.0 },
      uPulse: { value: 0.0 },
      uDim: { value: 1.0 },
      uIsGlobal: { value: options.isGlobal ? 1.0 : 0.0 },
      uIsTap: { value: options.isTap ? 1.0 : 0.0 },
      uIsLouver: { value: options.isRuledLouver ? 1.0 : 0.0 },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec3 uColorA;
      uniform vec3 uColorB;
      uniform float uCols;
      uniform float uRows;
      uniform float uSeed;
      uniform float uOpacity;
      uniform float uBodyFill;
      uniform float uActive;
      uniform float uHover;
      uniform float uPulse;
      uniform float uDim;
      uniform float uIsGlobal;
      uniform float uIsTap;
      uniform float uIsLouver;

      varying vec2 vUv;

      float hash21(vec2 p) {
        p = fract(p * vec2(234.34, 435.345));
        p += dot(p, p + 34.23);
        return fract(p.x * p.y);
      }

      void main() {
        vec2 grid = vec2(uCols, uRows);
        vec2 tile = vUv * grid;
        vec2 cell = floor(tile);
        vec2 d = abs(fract(tile) - .5);
        float h = hash21(cell + uSeed * 7.31);
        float wave = .5 + .5 * sin(uTime * 2. + uSeed + cell.y * .38);
        float pixel = 1. - smoothstep(.19,.35,max(d.x,d.y));
        if(uIsLouver > .5) pixel = 1. - smoothstep(.1,.24,d.y);
        float light = clamp(.7*uPulse + .42*uActive + uHover,0.,1.);
        vec3 hue = mix(sqrt(uColorA), sqrt(uColorB), vUv.y);
        vec2 dist = min(vUv,1.-vUv);
        vec2 px = dist / max(fwidth(vUv),vec2(.0001));
        float rim = 1. - smoothstep(.1,1.3,min(px.x,px.y));
        float ink = pixel * (.1 + .68*smoothstep(.33,1.,h*.78+wave*.32));
        float hatch = 1.-smoothstep(.0,.13,abs(fract(tile.y+tile.x*.24)-.5));
        vec3 paper = vec3(.996,.981,.936);
        float wash = .19 + .18*(1.-vUv.y) + .22*uIsGlobal + .38*light;
        vec3 col = mix(paper, hue, min(1.,wash + ink*.62 + hatch*.09));
        col = mix(col, hue * (.83-.26*uHover), rim);
        float alpha = uDim*uOpacity*clamp(.19 + .55*uBodyFill + ink*.61 + rim*.88 + light*.2,0.,1.);
        gl_FragColor = vec4(col, alpha);
      }
    `,
  });
}

// Calligraphic technical-ink Bezier filament shader with crisp pen-weight & gliding ink beads
export function createFiberMaterial(options: {
  color: string;
  pulseColor?: string;
  opacity?: number;
  speed?: number;
  pulseDensity?: number;
}): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.NormalBlending,
    uniforms: {
      uTime: { value: 0 },
      uColor: { value: new THREE.Color(options.color) },
      uPulseColor: { value: new THREE.Color(options.pulseColor ?? '#28251f') },
      uOpacity: { value: options.opacity ?? 0.42 },
      uSpeed: { value: options.speed ?? 0.45 },
      uPulseDensity: { value: options.pulseDensity ?? 1.7 },
      uActivity: { value: 1.0 },
      uEmphasis: { value: 1.0 },
    },
    vertexShader: /* glsl */ `
      attribute float aProgress;
      attribute float aOffset;
      varying float vProgress;
      varying float vOffset;
      void main() {
        vProgress = aProgress;
        vOffset = aOffset;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec3 uColor;
      uniform vec3 uPulseColor;
      uniform float uOpacity;
      uniform float uSpeed;
      uniform float uPulseDensity;
      uniform float uActivity;
      uniform float uEmphasis;
      varying float vProgress;
      varying float vOffset;

      void main() {
        float phase = fract(vProgress * uPulseDensity - uTime * uSpeed + vOffset);
        float bead = smoothstep(0.84, 0.97, phase) * smoothstep(1.0, 0.96, phase);
        float trail = smoothstep(0.55, 0.96, phase) * 0.28;
        float endFade = smoothstep(0.0, 0.06, vProgress) * smoothstep(1.0, 0.94, vProgress);

        vec3 col = mix(sqrt(uColor), sqrt(uPulseColor)*.65, bead);
        float alpha = uEmphasis * uOpacity * endFade * (0.91 + (bead * 2.5 + trail) * uActivity);
        gl_FragColor = vec4(col, clamp(alpha, 0.0, 0.95));
      }
    `,
  });
}

// Editorial research-paper multimodal input plates for the ViT-G/14 Perception Encoder
export function createVisionMosaicTexture(
  preset: 'code_ui' | 'blueprint' | 'video_robot'
): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 512;
  const ctx = canvas.getContext('2d')!;

  ctx.fillStyle = '#fffdf6';
  ctx.fillRect(0, 0, 512, 512);

  if (preset === 'code_ui') {
    ctx.fillStyle = '#eee7d9';
    ctx.fillRect(0, 0, 512, 42);
    ctx.strokeStyle = '#d9cdb9';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(0, 42);
    ctx.lineTo(512, 42);
    ctx.stroke();

    ['#ae4323', '#b57b28', '#306a55'].forEach((c, i) => {
      ctx.fillStyle = c;
      ctx.beginPath();
      ctx.arc(22 + i * 16, 21, 4.5, 0, Math.PI * 2);
      ctx.fill();
    });
    ctx.fillStyle = '#28251f';
    ctx.font = '600 13px monospace';
    ctx.fillText('FIG. 4A · muse_kernel_trace.prof [NVFP4]', 80, 25);

    const codeLines = [
      ['#315f75', 'def fused_swiglu_nvfp4(x, w_gate, w_up, w_down):'],
      ['#706757', '  # 1x16 block scale reduction (FP8 E4M3)'],
      ['#306a55', '  g = silu(fp4_gemm(x, w_gate)) * fp4_gemm(x, w_up)'],
      ['#ae4323', '  out = fp4_gemm(g, w_down)   # 64.2% step time'],
      ['#675182', '  return rms_norm(out, eps=1e-8)'],
    ];
    codeLines.forEach(([col, txt], idx) => {
      ctx.fillStyle = col;
      ctx.font = '500 12.5px monospace';
      ctx.fillText(txt, 20, 78 + idx * 27);
    });

    ctx.fillStyle = '#f3ede1';
    ctx.fillRect(18, 224, 476, 260);
    ctx.strokeStyle = '#d9cdb9';
    ctx.strokeRect(18, 224, 476, 260);

    const bars: [number, number, number, number, string, string][] = [
      [26, 434, 460, 36, '#315f75', 'MuseGlimmer.forward (52 layers · 7.4 ms)'],
      [26, 390, 310, 36, '#ae4323', 'gemm_nvfp4 · SwiGLU FFN (64.2%)'],
      [342, 390, 144, 36, '#306a55', 'Gated GQA (19.8%)'],
      [26, 346, 185, 36, '#873e57', 'down_proj [6656×19968]'],
      [216, 346, 120, 36, '#b57b28', 'gate + up_proj'],
      [342, 346, 94, 36, '#315f75', 'SWA-2048'],
      [440, 346, 46, 36, '#675182', 'NoPE'],
      [26, 302, 240, 34, '#873e57', 'DFlash-2 Block-16 Draft (0.48 ms)'],
      [272, 302, 160, 34, '#306a55', 'candidate_selector (r=256)'],
    ];
    bars.forEach(([x, y, w, h, c, label]) => {
      ctx.fillStyle = c;
      ctx.fillRect(x, y, w, h);
      ctx.strokeStyle = '#fffdf6';
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x, y, w, h);
      ctx.fillStyle = '#fffdf6';
      ctx.font = '600 11.5px monospace';
      ctx.fillText(label, x + 8, y + 22);
    });
  } else if (preset === 'blueprint') {
    ctx.strokeStyle = 'rgba(70,50,24, 0.08)';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 512; i += 32) {
      ctx.beginPath();
      ctx.moveTo(i, 0);
      ctx.lineTo(i, 512);
      ctx.moveTo(0, i);
      ctx.lineTo(512, i);
      ctx.stroke();
    }
    ctx.strokeStyle = '#28251f';
    ctx.lineWidth = 2.5;
    ctx.strokeRect(64, 84, 384, 344);
    for (let i = 0; i < 11; i++) {
      ctx.fillStyle = i % 2 === 0 ? 'rgba(48,106,85, 0.24)' : 'rgba(49,95,117, 0.22)';
      ctx.fillRect(88 + i * 31, 118, 16, 276);
      ctx.strokeStyle = '#315f75';
      ctx.lineWidth = 1.25;
      ctx.strokeRect(88 + i * 31, 118, 16, 276);
    }
    [130, 90, 52].forEach((r, idx) => {
      ctx.strokeStyle = ['#ae4323', '#873e57', '#28251f'][idx];
      ctx.lineWidth = 2;
      ctx.setLineDash(idx === 1 ? [6, 4] : []);
      ctx.beginPath();
      ctx.arc(256, 256, r, 0, Math.PI * 2);
      ctx.stroke();
    });
    ctx.setLineDash([]);
    ctx.fillStyle = '#28251f';
    ctx.font = '600 15px monospace';
    ctx.fillText('FIG. 4B · PIN-FIN COLDPLATE (ΔT = 14.2K)', 64, 56);
    ctx.fillStyle = '#504a40';
    ctx.font = '500 13px monospace';
    ctx.fillText('ViT-G/14 · 2×2 MERGE · 2,048 VISUAL TOKENS', 74, 468);
  } else {
    ctx.strokeStyle = 'rgba(70,50,24, 0.16)';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(20, 20, 472, 472);

    ctx.strokeStyle = 'rgba(49,95,117, 0.45)';
    ctx.lineWidth = 7;
    ctx.setLineDash([10, 6]);
    ctx.beginPath();
    ctx.moveTo(90, 420);
    ctx.lineTo(190, 250);
    ctx.lineTo(310, 200);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.strokeStyle = '#306a55';
    ctx.lineWidth = 9;
    ctx.beginPath();
    ctx.moveTo(90, 420);
    ctx.lineTo(215, 240);
    ctx.lineTo(345, 225);
    ctx.stroke();

    [
      [90, 420],
      [215, 240],
      [345, 225],
    ].forEach(([jx, jy]) => {
      ctx.fillStyle = '#fffdf6';
      ctx.strokeStyle = '#28251f';
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(jx, jy, 7, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    });

    ctx.strokeStyle = '#28251f';
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(345, 200);
    ctx.lineTo(395, 205);
    ctx.moveTo(345, 250);
    ctx.lineTo(395, 245);
    ctx.stroke();

    ctx.fillStyle = 'rgba(176,67,34, 0.25)';
    ctx.fillRect(386, 208, 42, 34);
    ctx.strokeStyle = '#ae4323';
    ctx.lineWidth = 2;
    ctx.strokeRect(386, 208, 42, 34);

    ctx.fillStyle = '#28251f';
    ctx.font = '600 14px monospace';
    ctx.fillText('FIG. 4C · TUBELET [t, t+1] · patch_temporal=2', 36, 54);
    ctx.fillStyle = '#ae4323';
    ctx.fillText('PRE-GRASP CONTACT → -18% TORQUE', 36, 474);
  }

  ctx.strokeStyle = 'rgba(48,106,85, 0.2)';
  ctx.lineWidth = 1;
  for (let i = 0; i <= 512; i += 32) {
    ctx.beginPath();
    ctx.moveTo(i, 0);
    ctx.lineTo(i, 512);
    ctx.moveTo(0, i);
    ctx.lineTo(512, i);
    ctx.stroke();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}
