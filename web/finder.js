(() => {
  const MAX_WORK_DIM = 768;
  const PATCH_DIM = 12;

  const CLASS_COLORS = [
    '#f5f5f7', '#d4d4d8', '#93c5fd', '#a1a1aa', '#e4e4e7',
    '#c4b5fd', '#7dd3fc', '#cbd5e1', '#e2e8f0', '#a5b4fc',
  ];

  const COLOR_PROFILES = {
    red: { hues: [[0, 18], [340, 360]], minS: 0.35, minV: 0.22, maxV: 1 },
    orange: { hues: [[14, 42]], minS: 0.35, minV: 0.25, maxV: 1 },
    yellow: { hues: [[38, 68]], minS: 0.35, minV: 0.35, maxV: 1 },
    green: { hues: [[72, 165]], minS: 0.26, minV: 0.16, maxV: 1 },
    teal: { hues: [[160, 200]], minS: 0.24, minV: 0.18, maxV: 1 },
    cyan: { hues: [[165, 205]], minS: 0.25, minV: 0.22, maxV: 1 },
    blue: { hues: [[195, 258]], minS: 0.32, minV: 0.18, maxV: 1 },
    purple: { hues: [[255, 305]], minS: 0.25, minV: 0.16, maxV: 1 },
    pink: { hues: [[300, 345]], minS: 0.25, minV: 0.28, maxV: 1 },
    brown: { hues: [[12, 36]], minS: 0.35, minV: 0.14, maxV: 0.65 },
    wood: { hues: [[16, 42]], minS: 0.3, minV: 0.18, maxV: 0.78 },
    wooden: { hues: [[16, 42]], minS: 0.3, minV: 0.18, maxV: 0.78 },
    oak: { hues: [[20, 46]], minS: 0.25, minV: 0.25, maxV: 0.85 },
    white: { hues: [], maxS: 0.2, minV: 0.78, maxV: 1 },
    gray: { hues: [], maxS: 0.2, minV: 0.3, maxV: 0.76 },
    grey: { hues: [], maxS: 0.2, minV: 0.3, maxV: 0.76 },
    black: { hues: [], maxS: 1, minV: 0, maxV: 0.22 },
    dark: { hues: [], maxS: 1, minV: 0, maxV: 0.28 },
  };

  const OBJECT_HINTS = {
    plant: 'green', tree: 'green', leaf: 'green', fern: 'green',
    sofa: 'brown', couch: 'brown', table: 'wood', desk: 'wood',
    bookshelf: 'brown', shelf: 'brown', lamp: 'yellow', light: 'yellow',
    tv: 'blue', screen: 'blue', monitor: 'blue', bed: 'white',
    fridge: 'gray', refrigerator: 'gray', armchair: 'red', chair: 'red',
    window: 'cyan',
  };

  const CV_AUTO_SIGNATURES = [
    { label: 'green plant / foliage', profile: COLOR_PROFILES.green, minArea: 0.012 },
    { label: 'brown sofa / wood', profile: COLOR_PROFILES.brown, minArea: 0.02 },
    { label: 'yellow lamp / light', profile: COLOR_PROFILES.yellow, minArea: 0.007 },
    { label: 'blue screen / monitor', profile: COLOR_PROFILES.blue, minArea: 0.015 },
    { label: 'red chair / accent', profile: COLOR_PROFILES.red, minArea: 0.012 },
    { label: 'wooden table / decor', profile: COLOR_PROFILES.orange, minArea: 0.012 },
    { label: 'window / bright glass', profile: COLOR_PROFILES.cyan, minArea: 0.015 },
  ];

  // Clean up overly verbose ImageNet-1K synonym labels -> concise primary name
  function cleanImageNetLabel(raw) {
    if (!raw) return 'object';
    const first = String(raw).split(',')[0].trim().toLowerCase();
    return first.slice(0, 34);
  }

  function escapeHtml(str) {
    return String(str ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  // Lazy-loaded neural models
  let tfReady = false;
  let cocoModel = null;
  let cocoLoadPromise = null;
  let mobileNetModel = null;
  let mobileNetPromise = null;
  let owlDetector = null;
  let owlPromise = null;

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      if (document.querySelector(`script[src="${src}"]`)) return resolve();
      const s = document.createElement('script');
      s.src = src;
      s.async = true;
      s.crossOrigin = 'anonymous';
      s.onload = resolve;
      s.onerror = () => reject(new Error(`Failed to load ${src}`));
      document.head.appendChild(s);
    });
  }

  async function ensureTf() {
    if (tfReady && window.tf) return true;
    await loadScript('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.20.0/dist/tf.min.js');
    if (!window.tf) throw new Error('TensorFlow.js global missing');
    try { await window.tf.ready(); } catch {}
    tfReady = true;
    return true;
  }

  async function ensureCocoModel(badgeEl) {
    if (cocoModel) return cocoModel;
    if (cocoLoadPromise) return cocoLoadPromise;
    cocoLoadPromise = (async () => {
      if (badgeEl) badgeEl.textContent = 'Engine: Loading COCO-SSD MobileNetV2…';
      try {
        await ensureTf();
        await loadScript('https://cdn.jsdelivr.net/npm/@tensorflow-models/coco-ssd@2.2.3/dist/coco-ssd.min.js');
        if (!window.cocoSsd) throw new Error('cocoSsd global missing');
        cocoModel = await window.cocoSsd.load({ base: 'mobilenet_v2' });
        if (badgeEl) {
          badgeEl.textContent = 'Engine: COCO-SSD MobileNetV2 Active';
          badgeEl.classList.add('lime');
        }
        return cocoModel;
      } catch (err) {
        console.warn('COCO-SSD MobileNetV2 unavailable:', err);
        cocoLoadPromise = null;
        if (badgeEl) {
          badgeEl.textContent = 'Engine: Local CV Fallback (offline)';
          badgeEl.classList.remove('lime');
        }
        return null;
      }
    })();
    return cocoLoadPromise;
  }

  async function ensureMobileNetModel(badgeEl) {
    if (mobileNetModel) return mobileNetModel;
    if (mobileNetPromise) return mobileNetPromise;
    mobileNetPromise = (async () => {
      if (badgeEl) badgeEl.textContent = 'Engine: Loading ImageNet-1K MobileNetV2…';
      try {
        await ensureTf();
        await loadScript('https://cdn.jsdelivr.net/npm/@tensorflow-models/mobilenet@2.1.1/dist/mobilenet.min.js');
        if (!window.mobilenet) throw new Error('mobilenet global missing');
        mobileNetModel = await window.mobilenet.load({ version: 2, alpha: 1.0 });
        if (badgeEl) {
          badgeEl.textContent = 'Engine: Hybrid (COCO-SSD + MobileNet-1K)';
          badgeEl.classList.add('lime');
        }
        return mobileNetModel;
      } catch (err) {
        console.warn('MobileNet-1K unavailable:', err);
        mobileNetPromise = null;
        return null;
      }
    })();
    return mobileNetPromise;
  }

  async function ensureOwlVit(badgeEl, onProgress) {
    if (owlDetector) return owlDetector;
    if (owlPromise) return owlPromise;
    owlPromise = (async () => {
      if (badgeEl) badgeEl.textContent = 'Engine: Loading OWL-ViT Open-Vocab AI…';
      try {
        const mod = await import('https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2');
        mod.env.allowLocalModels = false;
        owlDetector = await mod.pipeline(
          'zero-shot-object-detection',
          'Xenova/owlvit-base-patch32',
          {
            progress_callback: (info) => {
              if (onProgress && info && typeof info.progress === 'number') {
                onProgress(`Downloading OWL-ViT (${Math.round(info.progress)}%)…`, info.progress);
              }
            },
          }
        );
        if (badgeEl) {
          badgeEl.textContent = 'Engine: OWL-ViT Open-Vocab AI Active';
          badgeEl.classList.add('lime');
        }
        return owlDetector;
      } catch (err) {
        console.warn('OWL-ViT failed to load:', err);
        owlPromise = null;
        if (badgeEl) {
          badgeEl.textContent = 'Engine: OWL-ViT unavailable — using Hybrid';
          badgeEl.classList.remove('lime');
        }
        return null;
      }
    })();
    return owlPromise;
  }

  function colorForLabel(label) {
    let hash = 0;
    const str = String(label || 'obj');
    for (let i = 0; i < str.length; i++) hash = (hash * 31 + str.charCodeAt(i)) | 0;
    return CLASS_COLORS[Math.abs(hash) % CLASS_COLORS.length];
  }

  function sourceBadgeLabel(src) {
    if (src === 'coco-ssd') return 'COCO-SSD';
    if (src === 'coco-ssd-tile') return 'COCO-Tile';
    if (src === 'mobilenet-1k') return 'MobileNet-1K';
    if (src === 'owl-vit') return 'OWL-ViT';
    if (src === 'local-cv') return 'Local CV';
    if (src === 'template-match') return 'Ref Match';
    if (src === 'text-color-cue') return 'Color Cue';
    return src || 'AI';
  }

  function describePosition(box, imgW, imgH) {
    const cx = (box.x + box.w / 2) / Math.max(1, imgW);
    const cy = (box.y + box.h / 2) / Math.max(1, imgH);
    const horiz = cx < 0.34 ? 'Left' : cx > 0.66 ? 'Right' : 'Center';
    const vert = cy < 0.35 ? 'Top' : cy > 0.68 ? 'Bottom' : 'Mid';
    const zone = horiz === 'Center' && vert === 'Mid' ? 'Center' : `${vert}-${horiz}`;
    return {
      zone,
      cxPct: Math.round(cx * 100),
      cyPct: Math.round(cy * 100),
      wPct: Math.round((box.w / Math.max(1, imgW)) * 100),
      hPct: Math.round((box.h / Math.max(1, imgH)) * 100),
    };
  }

  function rgbToHsv(r, g, b) {
    const rn = r / 255, gn = g / 255, bn = b / 255;
    const max = Math.max(rn, gn, bn), min = Math.min(rn, gn, bn);
    const d = max - min;
    let h = 0;
    if (d !== 0) {
      if (max === rn) h = ((gn - bn) / d) % 6;
      else if (max === gn) h = (bn - rn) / d + 2;
      else h = (rn - gn) / d + 4;
      h *= 60;
      if (h < 0) h += 360;
    }
    return [h, max === 0 ? 0 : d / max, max];
  }

  function matchesColorProfile(hue, sat, val, profile) {
    if (val < profile.minV || val > profile.maxV) return false;
    if (profile.maxS !== undefined && sat > profile.maxS) return false;
    if (profile.minS !== undefined && sat < profile.minS) return false;
    if (profile.hues.length === 0) return true;
    return profile.hues.some(([lo, hi]) => hue >= lo && hue <= hi);
  }

  function extractFeatures(imgData, rx, ry, rw, rh, needTemplate = true) {
    const { data, width, height } = imgData;
    const x0 = Math.max(0, Math.floor(rx));
    const y0 = Math.max(0, Math.floor(ry));
    const x1 = Math.min(width, Math.floor(rx + rw));
    const y1 = Math.min(height, Math.floor(ry + rh));
    const w = Math.max(1, x1 - x0);
    const h = Math.max(1, y1 - y0);

    const hsvHist = new Float32Array(40);
    const edgeHist = new Float32Array(8);
    const stride = Math.max(1, Math.floor(Math.min(w, h) / 28));
    let samples = 0, edgeSum = 0;

    for (let y = y0; y < y1; y += stride) {
      for (let x = x0; x < x1; x += stride) {
        const idx = (y * width + x) * 4;
        const [hue, sat, val] = rgbToHsv(data[idx], data[idx + 1], data[idx + 2]);
        if (sat < 0.16) hsvHist[36 + Math.min(3, Math.floor(val * 4))] += 1;
        else hsvHist[Math.min(11, Math.floor(hue / 30)) * 3 + Math.min(2, Math.floor(sat * 3))] += 1;
        samples++;
        if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
          const lum = (px, py) => {
            const p = (py * width + px) * 4;
            return 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
          };
          const gx = lum(x + 1, y) - lum(x - 1, y);
          const gy = lum(x, y + 1) - lum(x, y - 1);
          const mag = Math.hypot(gx, gy);
          if (mag > 14) {
            edgeHist[Math.min(7, Math.floor(((Math.atan2(gy, gx) + Math.PI) / (Math.PI * 2)) * 8))] += mag;
            edgeSum += mag;
          }
        }
      }
    }
    if (samples > 0) for (let i = 0; i < hsvHist.length; i++) hsvHist[i] /= samples;
    if (edgeSum > 0) for (let i = 0; i < edgeHist.length; i++) edgeHist[i] /= edgeSum;

    let template = null;
    if (needTemplate) {
      template = new Float32Array(PATCH_DIM * PATCH_DIM * 3);
      for (let py = 0; py < PATCH_DIM; py++) {
        for (let px = 0; px < PATCH_DIM; px++) {
          const sx = Math.min(width - 1, x0 + Math.floor(((px + 0.5) / PATCH_DIM) * w));
          const sy = Math.min(height - 1, y0 + Math.floor(((py + 0.5) / PATCH_DIM) * h));
          const idx = (sy * width + sx) * 4;
          const out = (py * PATCH_DIM + px) * 3;
          template[out] = data[idx] / 255;
          template[out + 1] = data[idx + 1] / 255;
          template[out + 2] = data[idx + 2] / 255;
        }
      }
    }
    return { hsvHist, edgeHist, template };
  }

  function histIntersection(a, b) {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += Math.min(a[i], b[i]);
    return s;
  }

  function cosineSim(a, b) {
    let d = 0, na = 0, nb = 0;
    for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    return na && nb ? d / Math.sqrt(na * nb) : 0;
  }

  function nccSim(a, b) {
    const n = a.length;
    let ma = 0, mb = 0;
    for (let i = 0; i < n; i++) { ma += a[i]; mb += b[i]; }
    ma /= n; mb /= n;
    let num = 0, da = 0, db = 0;
    for (let i = 0; i < n; i++) {
      const xa = a[i] - ma, xb = b[i] - mb;
      num += xa * xb; da += xa * xa; db += xb * xb;
    }
    return da > 1e-6 && db > 1e-6 ? Math.max(0, Math.min(1, (num / Math.sqrt(da * db) + 1) / 2)) : 0.5;
  }

  function iou(a, b) {
    const x1 = Math.max(a.x, b.x), y1 = Math.max(a.y, b.y);
    const x2 = Math.min(a.x + a.w, b.x + b.w), y2 = Math.min(a.y + a.h, b.y + b.h);
    const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    const union = a.w * a.h + b.w * b.h - inter;
    return union > 0 ? inter / union : 0;
  }

  function classAwareNms(boxes, topK = 30, iouThresh = 0.42) {
    const sorted = [...boxes].sort((a, b) => b.score - a.score);
    const kept = [];
    for (const box of sorted) {
      const dup = kept.some((k) => {
        const overlap = iou(k, box);
        // Same label: stricter dedup; different labels: allow partial overlap (e.g. cup on table, pillow on sofa)
        if (k.label.toLowerCase() === box.label.toLowerCase()) return overlap > iouThresh;
        return overlap > 0.78;
      });
      if (!dup) {
        kept.push(box);
        if (kept.length >= topK) break;
      }
    }
    return kept;
  }

  function buildHeatmap(detections, width, height) {
    const gridCols = 24, gridRows = 18;
    const heatmap = new Float32Array(gridCols * gridRows);
    for (const d of detections) {
      const gx0 = Math.max(0, Math.floor((d.x / width) * gridCols));
      const gy0 = Math.max(0, Math.floor((d.y / height) * gridRows));
      const gx1 = Math.min(gridCols - 1, Math.floor(((d.x + d.w) / width) * gridCols));
      const gy1 = Math.min(gridRows - 1, Math.floor(((d.y + d.h) / height) * gridRows));
      for (let gy = gy0; gy <= gy1; gy++) {
        for (let gx = gx0; gx <= gx1; gx++) {
          heatmap[gy * gridCols + gx] = Math.max(heatmap[gy * gridCols + gx], d.score);
        }
      }
    }
    return { heatmap, gridCols, gridRows };
  }

  // Generate high-edge-density salient candidate boxes for unclaimed areas of the image
  function proposeUnclaimedRegions(imgData, existingBoxes, maxProposals = 10) {
    const { data, width, height } = imgData;
    const cols = 4, rows = 3;
    const cellW = width / cols;
    const cellH = height / rows;
    const regions = [];

    // Multi-scale overlapping regions (medium + small cells)
    const gridSpecs = [
      { cw: cellW * 1.15, ch: cellH * 1.15, stepX: cellW * 0.9, stepY: cellH * 0.9 },
      { cw: width * 0.34, ch: height * 0.38, stepX: width * 0.28, stepY: height * 0.3 },
    ];

    for (const spec of gridSpecs) {
      for (let y = 0; y <= height - spec.ch + 2; y += spec.stepY) {
        for (let x = 0; x <= width - spec.cw + 2; x += spec.stepX) {
          const box = {
            x: Math.max(0, Math.floor(x)),
            y: Math.max(0, Math.floor(y)),
            w: Math.min(width - Math.floor(x), Math.floor(spec.cw)),
            h: Math.min(height - Math.floor(y), Math.floor(spec.ch)),
          };
          if (box.w < 48 || box.h < 48) continue;

          // Skip regions heavily already covered by a strong COCO-SSD detection
          const maxOverlap = existingBoxes.reduce((m, e) => Math.max(m, iou(box, e)), 0);
          if (maxOverlap > 0.38) continue;

          // Measure visual edge energy & color variance so blank walls/floors are skipped
          let edgeEnergy = 0, samples = 0;
          let sumL = 0, sumL2 = 0;
          const stride = 6;
          for (let py = box.y + 4; py < box.y + box.h - 4; py += stride) {
            for (let px = box.x + 4; px < box.x + box.w - 4; px += stride) {
              const p = (py * width + px) * 4;
              const pR = (py * width + Math.min(width - 1, px + 3)) * 4;
              const pD = (Math.min(height - 1, py + 3) * width + px) * 4;
              const l = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
              const lR = 0.299 * data[pR] + 0.587 * data[pR + 1] + 0.114 * data[pR + 2];
              const lD = 0.299 * data[pD] + 0.587 * data[pD + 1] + 0.114 * data[pD + 2];
              edgeEnergy += Math.abs(l - lR) + Math.abs(l - lD);
              sumL += l;
              sumL2 += l * l;
              samples++;
            }
          }
          if (samples < 10) continue;
          const meanEdge = edgeEnergy / samples;
          const meanL = sumL / samples;
          const stdL = Math.sqrt(Math.max(0, sumL2 / samples - meanL * meanL));
          const saliency = meanEdge * 0.7 + stdL * 0.3;
          if (saliency < 16) continue; // blank wall or flat ceiling
          regions.push({ ...box, saliency });
        }
      }
    }

    regions.sort((a, b) => b.saliency - a.saliency);
    const chosen = [];
    for (const r of regions) {
      if (chosen.every((c) => iou(c, r) < 0.4)) {
        chosen.push(r);
        if (chosen.length >= maxProposals) break;
      }
    }
    return chosen;
  }

  // Stage A: COCO-SSD MobileNetV2 with optional 2x2 overlapping tiles + center crop
  async function runCocoTiled(canvas, model, threshold, useTiling) {
    const W = canvas.width;
    const H = canvas.height;
    const raw = [];

    // Full-frame pass
    const fullPreds = await model.detect(canvas, 30, threshold);
    for (const p of fullPreds) {
      const [x, y, w, h] = p.bbox;
      raw.push({
        x: Math.max(0, x), y: Math.max(0, y),
        w: Math.min(W - Math.max(0, x), w),
        h: Math.min(H - Math.max(0, y), h),
        score: p.score,
        label: p.class,
        source: 'coco-ssd',
      });
    }

    if (useTiling && Math.max(W, H) >= 240) {
      const tw = Math.floor(W * 0.62);
      const th = Math.floor(H * 0.62);
      const tiles = [
        [0, 0, tw, th],
        [W - tw, 0, tw, th],
        [0, H - th, tw, th],
        [W - tw, H - th, tw, th],
        [Math.floor((W - tw) / 2), Math.floor((H - th) / 2), tw, th],
      ];
      const tileCanvas = document.createElement('canvas');
      const tileCtx = tileCanvas.getContext('2d');
      for (const [tx, ty, cw, ch] of tiles) {
        tileCanvas.width = cw;
        tileCanvas.height = ch;
        tileCtx.drawImage(canvas, tx, ty, cw, ch, 0, 0, cw, ch);
        const preds = await model.detect(tileCanvas, 20, Math.max(0.12, threshold));
        for (const p of preds) {
          const [bx, by, bw, bh] = p.bbox;
          const gx = Math.max(0, tx + bx);
          const gy = Math.max(0, ty + by);
          const gw = Math.min(W - gx, bw);
          const gh = Math.min(H - gy, bh);
          // Filter out clipped boxes that touch the tile interior edge too tightly with low score
          if (gw < 10 || gh < 10) continue;
          raw.push({
            x: gx, y: gy, w: gw, h: gh,
            score: p.score,
            label: p.class,
            source: 'coco-ssd-tile',
          });
        }
      }
    }

    return raw;
  }

  // Stage B: Classify unclaimed salient room regions with ImageNet-1K MobileNetV2
  async function runMobileNetRegions(canvas, imgData, existingBoxes, mobileNet, threshold) {
    const proposals = proposeUnclaimedRegions(imgData, existingBoxes, 10);
    if (!proposals.length) return [];

    const cropCanvas = document.createElement('canvas');
    cropCanvas.width = 224;
    cropCanvas.height = 224;
    const cropCtx = cropCanvas.getContext('2d');
    const found = [];

    for (const box of proposals) {
      cropCtx.drawImage(canvas, box.x, box.y, box.w, box.h, 0, 0, 224, 224);
      const preds = await mobileNet.classify(cropCanvas, 1);
      if (!preds || !preds.length) continue;
      const top = preds[0];
      const minProb = Math.max(0.18, threshold);
      if (top.probability < minProb) continue;
      found.push({
        x: box.x, y: box.y, w: box.w, h: box.h,
        score: top.probability,
        label: cleanImageNetLabel(top.className),
        source: 'mobilenet-1k',
      });
    }
    return found;
  }

  // Optional Stage C: OWL-ViT Zero-Shot Open-Vocabulary Detection over full taxonomy
  async function runOwlVitOnFrame(canvas, detector, labels, threshold, topK, onStatus) {
    const dataUrl = canvas.toDataURL('image/jpeg', 0.88);
    const width = canvas.width;
    const height = canvas.height;
    const chunkSize = 32;
    const raw = [];
    const totalChunks = Math.ceil(labels.length / chunkSize);

    for (let i = 0; i < totalChunks; i++) {
      const chunk = labels.slice(i * chunkSize, (i + 1) * chunkSize);
      if (onStatus) onStatus(`OWL-ViT batch ${i + 1}/${totalChunks} (${chunk.length} classes)…`);
      const out = await detector(dataUrl, chunk, { threshold: Math.max(0.08, threshold * 0.7) });
      for (const pred of out || []) {
        const b = pred.box || {};
        const x = Math.max(0, b.xmin ?? 0);
        const y = Math.max(0, b.ymin ?? 0);
        const w = Math.min(width - x, Math.max(4, (b.xmax ?? 0) - x));
        const h = Math.min(height - y, Math.max(4, (b.ymax ?? 0) - y));
        if (pred.score < threshold) continue;
        raw.push({
          x, y, w, h,
          score: pred.score,
          label: String(pred.label || '').replace(/^a photo of /i, '').trim().toLowerCase(),
          source: 'owl-vit',
        });
      }
    }

    const detections = classAwareNms(raw, topK, 0.42).map((d) => ({
      ...d,
      color: colorForLabel(d.label),
      pos: describePosition(d, width, height),
    }));
    const hm = buildHeatmap(detections, width, height);
    return { detections, bestScore: detections[0]?.score || 0, ...hm, engineUsed: 'owl-vit-open-vocab' };
  }

  // Offline / synthetic demo region proposal fallback
  function autoDetectLocalCV(imgData, topK, threshold) {
    const { data, width, height } = imgData;
    const cell = 8;
    const gw = Math.ceil(width / cell);
    const gh = Math.ceil(height / cell);
    const rawBoxes = [];

    for (const sig of CV_AUTO_SIGNATURES) {
      const mask = new Uint8Array(gw * gh);
      for (let gy = 0; gy < gh; gy++) {
        for (let gx = 0; gx < gw; gx++) {
          let hits = 0, count = 0;
          const x0 = gx * cell, y0 = gy * cell;
          for (let y = y0; y < Math.min(height, y0 + cell); y += 2) {
            for (let x = x0; x < Math.min(width, x0 + cell); x += 2) {
              const idx = (y * width + x) * 4;
              const [h, s, v] = rgbToHsv(data[idx], data[idx + 1], data[idx + 2]);
              if (matchesColorProfile(h, s, v, sig.profile)) hits++;
              count++;
            }
          }
          if (count > 0 && hits / count >= 0.42) mask[gy * gw + gx] = 1;
        }
      }

      const visited = new Uint8Array(gw * gh);
      for (let i = 0; i < gw * gh; i++) {
        if (!mask[i] || visited[i]) continue;
        const queue = [i];
        visited[i] = 1;
        let minX = gw, maxX = 0, minY = gh, maxY = 0, cells = 0;
        while (queue.length) {
          const cur = queue.pop();
          const cx = cur % gw, cy = Math.floor(cur / gw);
          cells++;
          if (cx < minX) minX = cx;
          if (cx > maxX) maxX = cx;
          if (cy < minY) minY = cy;
          if (cy > maxY) maxY = cy;
          const neighbors = [
            cx > 0 ? cur - 1 : -1,
            cx < gw - 1 ? cur + 1 : -1,
            cy > 0 ? cur - gw : -1,
            cy < gh - 1 ? cur + gw : -1,
          ];
          for (const n of neighbors) {
            if (n >= 0 && mask[n] && !visited[n]) { visited[n] = 1; queue.push(n); }
          }
        }
        const areaFrac = (cells * cell * cell) / (width * height);
        if (areaFrac < sig.minArea || areaFrac > 0.55) continue;
        const bx = minX * cell, by = minY * cell;
        const bw = Math.min(width - bx, (maxX - minX + 1) * cell);
        const bh = Math.min(height - by, (maxY - minY + 1) * cell);
        const fill = cells / ((maxX - minX + 1) * (maxY - minY + 1));
        const score = Math.min(0.92, Math.max(0.32, 0.4 + fill * 0.36 + Math.min(0.16, areaFrac * 1.6)));
        if (score >= threshold) {
          rawBoxes.push({ x: bx, y: by, w: bw, h: bh, score, label: sig.label, source: 'local-cv' });
        }
      }
    }

    const detections = classAwareNms(rawBoxes, topK, 0.38).map((d) => ({
      ...d,
      color: colorForLabel(d.label),
      pos: describePosition(d, width, height),
    }));
    const hm = buildHeatmap(detections, width, height);
    return { detections, bestScore: detections[0]?.score || 0, ...hm, engineUsed: 'local-cv-regions' };
  }

  function resolveTextProfiles(text) {
    const tokens = (text || '').toLowerCase().replace(/[^a-z0-9\s]/g, ' ').split(/\s+/).filter(Boolean);
    const matched = [];
    for (const t of tokens) {
      if (COLOR_PROFILES[t]) matched.push({ token: t, profile: COLOR_PROFILES[t] });
      else if (OBJECT_HINTS[t]) matched.push({ token: t, profile: COLOR_PROFILES[OBJECT_HINTS[t]] });
    }
    return matched.length ? matched : [{ token: 'blue', profile: COLOR_PROFILES.blue }];
  }

  function buildTextMask(imgData, text) {
    const { data, width, height } = imgData;
    const profiles = resolveTextProfiles(text);
    const integral = new Float32Array((width + 1) * (height + 1));
    for (let y = 0; y < height; y++) {
      let rowSum = 0;
      for (let x = 0; x < width; x++) {
        const idx = (y * width + x) * 4;
        const [h, s, v] = rgbToHsv(data[idx], data[idx + 1], data[idx + 2]);
        let hit = 0;
        for (const { profile } of profiles) {
          if (matchesColorProfile(h, s, v, profile)) { hit = 1; break; }
        }
        rowSum += hit;
        integral[(y + 1) * (width + 1) + (x + 1)] = integral[y * (width + 1) + (x + 1)] + rowSum;
      }
    }
    return { integral, width, height, profiles };
  }

  function queryIntegral(integral, strideW, x, y, w, h) {
    const x0 = Math.floor(x), y0 = Math.floor(y), x1 = Math.floor(x + w), y1 = Math.floor(y + h);
    return integral[y1 * strideW + x1] - integral[y0 * strideW + x1] - integral[y1 * strideW + x0] + integral[y0 * strideW + x0];
  }

  function searchTargetInFrame({ imgData, queryMode, refFeatures, refAspect, textQuery, topK, threshold }) {
    const { width, height } = imgData;
    const candidates = [];

    if (queryMode === 'image' && refFeatures) {
      for (const s of [0.18, 0.28, 0.42, 0.58]) {
        let winH = Math.max(24, Math.floor(Math.min(width, height) * s));
        let winW = Math.max(24, Math.floor(winH * refAspect));
        if (winW > width * 0.9) { winW = Math.floor(width * 0.9); winH = Math.max(20, Math.floor(winW / refAspect)); }
        if (winH > height * 0.9) continue;
        const stepX = Math.max(14, Math.floor(winW * 0.28));
        const stepY = Math.max(14, Math.floor(winH * 0.28));
        for (let y = 0; y <= height - winH; y += stepY) {
          for (let x = 0; x <= width - winW; x += stepX) {
            const f = extractFeatures(imgData, x, y, winW, winH, true);
            const score =
              0.45 * histIntersection(refFeatures.hsvHist, f.hsvHist) +
              0.25 * cosineSim(refFeatures.edgeHist, f.edgeHist) +
              0.30 * nccSim(refFeatures.template, f.template);
            if (score >= threshold) {
              candidates.push({ x, y, w: winW, h: winH, score, label: 'target match', source: 'template-match' });
            }
          }
        }
      }
    } else {
      const { integral, profiles } = buildTextMask(imgData, textQuery);
      const strideW = width + 1;
      for (const [sw, sh] of [[0.18, 0.18], [0.26, 0.22], [0.22, 0.30], [0.36, 0.28]]) {
        const winW = Math.max(24, Math.floor(width * sw));
        const winH = Math.max(24, Math.floor(height * sh));
        const stepX = Math.max(10, Math.floor(winW * 0.25));
        const stepY = Math.max(10, Math.floor(winH * 0.25));
        for (let y = 0; y <= height - winH; y += stepY) {
          for (let x = 0; x <= width - winW; x += stepX) {
            const ratio = queryIntegral(integral, strideW, x, y, winW, winH) / (winW * winH);
            if (ratio < 0.08) continue;
            const score = Math.min(0.98, ratio * 1.18 + (ratio > 0.55 ? 0.08 : 0));
            if (score >= threshold) {
              candidates.push({
                x, y, w: winW, h: winH, score,
                label: textQuery || profiles.map((p) => p.token).join(' '),
                source: 'text-color-cue',
              });
            }
          }
        }
      }
    }

    const detections = classAwareNms(candidates, Math.min(topK, 8), 0.35).map((d) => ({
      ...d,
      color: '#f5f5f7',
      pos: describePosition(d, width, height),
    }));
    const hm = buildHeatmap(detections, width, height);
    return {
      detections,
      bestScore: detections[0]?.score || 0,
      ...hm,
      engineUsed: queryMode === 'image' ? 'cv-hsv-edge-ncc' : 'cv-text-color-cue',
    };
  }

  function formatTime(sec) {
    const m = Math.floor(sec / 60);
    const s = sec % 60;
    return `${String(m).padStart(2, '0')}:${s.toFixed(1).padStart(4, '0')}`;
  }

  function drawDemoRoom(ctx, w, h, offsetX = 0) {
    const wallGrad = ctx.createLinearGradient(0, 0, 0, h * 0.68);
    wallGrad.addColorStop(0, '#2a3330');
    wallGrad.addColorStop(1, '#39433f');
    ctx.fillStyle = wallGrad;
    ctx.fillRect(0, 0, w, h * 0.68);

    const floorGrad = ctx.createLinearGradient(0, h * 0.68, 0, h);
    floorGrad.addColorStop(0, '#4d4137');
    floorGrad.addColorStop(1, '#332b24');
    ctx.fillStyle = floorGrad;
    ctx.fillRect(0, h * 0.68, w, h * 0.32);

    ctx.save();
    ctx.translate(-offsetX, 0);

    // Window
    ctx.fillStyle = '#7dd3fc';
    ctx.fillRect(36, 28, 92, 74);
    ctx.strokeStyle = '#cbd5e1';
    ctx.lineWidth = 4;
    ctx.strokeRect(36, 28, 92, 74);

    // Potted green plant
    ctx.fillStyle = '#92400e';
    ctx.fillRect(156, 152, 32, 34);
    ctx.fillStyle = '#16a34a';
    ctx.beginPath(); ctx.arc(172, 126, 28, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#22c55e';
    ctx.beginPath(); ctx.arc(158, 136, 18, 0, Math.PI * 2); ctx.arc(186, 136, 18, 0, Math.PI * 2); ctx.fill();

    // Brown leather sofa
    ctx.fillStyle = '#8b4513';
    ctx.fillRect(210, 138, 126, 48);
    ctx.fillStyle = '#a0522d';
    ctx.fillRect(218, 114, 110, 34);
    ctx.fillStyle = '#6f360e';
    ctx.fillRect(204, 130, 14, 56);
    ctx.fillRect(330, 130, 14, 56);

    // Yellow floor lamp
    ctx.fillStyle = '#cbd5e1';
    ctx.fillRect(368, 92, 5, 98);
    ctx.fillStyle = '#eab308';
    ctx.beginPath(); ctx.moveTo(348, 96); ctx.lineTo(392, 96); ctx.lineTo(382, 60); ctx.lineTo(358, 60); ctx.closePath(); ctx.fill();

    // Blue TV / Monitor
    ctx.fillStyle = '#1e293b';
    ctx.fillRect(428, 72, 112, 68);
    ctx.fillStyle = '#2563eb';
    ctx.fillRect(435, 79, 98, 54);
    ctx.fillStyle = '#475569';
    ctx.fillRect(472, 140, 24, 16);
    ctx.fillRect(436, 156, 96, 30);

    // Red accent armchair
    ctx.fillStyle = '#dc2626';
    ctx.fillRect(574, 124, 74, 62);
    ctx.fillStyle = '#b91c1c';
    ctx.fillRect(580, 102, 62, 30);

    // Wooden dining table
    ctx.fillStyle = '#d97706';
    ctx.fillRect(678, 132, 116, 18);
    ctx.fillStyle = '#b45309';
    ctx.fillRect(692, 150, 10, 42);
    ctx.fillRect(772, 150, 10, 42);

    ctx.restore();
  }

  function downloadFile(filename, content, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }

  function initFinder() {
    if (!document.getElementById('visual-finder')) return;

    const engineBadge = document.getElementById('vf-engine-badge');
    const engineSelect = document.getElementById('vf-engine-select');
    const frameCountSelect = document.getElementById('vf-frame-count');
    const sceneInput = document.getElementById('vf-scene-input');
    const sceneDrop = document.getElementById('vf-scene-drop');
    const refInput = document.getElementById('vf-ref-input');
    const refDrop = document.getElementById('vf-ref-drop');
    const refPreview = document.getElementById('vf-ref-preview');
    const textInput = document.getElementById('vf-text-input');
    const textChips = document.getElementById('vf-text-chips');
    const queryTabs = document.querySelectorAll('.vf-qtab');
    const btnDemoImage = document.getElementById('vf-demo-image');
    const btnDemoVideo = document.getElementById('vf-demo-video');
    const btnRun = document.getElementById('vf-btn-run');
    const btnCrop = document.getElementById('vf-btn-crop');
    const btnExport = document.getElementById('vf-btn-export');
    const btnSendSim = document.getElementById('vf-btn-send-sim');
    const btnExportCsv = document.getElementById('vf-export-csv');
    const btnExportJson = document.getElementById('vf-export-json');
    const btnClearLog = document.getElementById('vf-clear-log');
    const btnViewTable = document.getElementById('vf-view-table');
    const btnViewFrames = document.getElementById('vf-view-frames');
    const chkTiling = document.getElementById('vf-chk-tiling');
    const chkDeep = document.getElementById('vf-chk-deep');
    const chkHeatmap = document.getElementById('vf-chk-heatmap');
    const chkBoxes = document.getElementById('vf-chk-boxes');
    const chkLabels = document.getElementById('vf-chk-labels');
    const rngTopK = document.getElementById('vf-topk');
    const rngThresh = document.getElementById('vf-thresh');
    const lblTopK = document.getElementById('vf-topk-val');
    const lblThresh = document.getElementById('vf-thresh-val');

    const viewerCanvas = document.getElementById('vf-canvas');
    const viewerCtx = viewerCanvas.getContext('2d');
    const progressWrap = document.getElementById('vf-progress-wrap');
    const progressBar = document.getElementById('vf-progress-bar');
    const progressText = document.getElementById('vf-progress-text');
    const resultSummary = document.getElementById('vf-summary');
    const timelineWrap = document.getElementById('vf-timeline-wrap');
    const timelineBars = document.getElementById('vf-timeline-bars');
    const matchesStrip = document.getElementById('vf-matches-strip');
    const invTitle = document.getElementById('vf-inv-title');
    const invSub = document.getElementById('vf-inv-sub');
    const objectPills = document.getElementById('vf-object-pills');
    const filterInput = document.getElementById('vf-filter-input');
    const tableContainer = document.getElementById('vf-table-container');
    const framesContainer = document.getElementById('vf-frames-container');
    const tableBody = document.getElementById('vf-table-body');
    const historyList = document.getElementById('vf-history-list');

    const vocabCountEl = document.getElementById('vf-vocab-count');
    const vocabInlineEl = document.getElementById('vf-vocab-inline');
    const vocabSearchEl = document.getElementById('vf-vocab-search');
    const vocabNewItemEl = document.getElementById('vf-vocab-new-item');
    const vocabAddBtn = document.getElementById('vf-vocab-add-btn');
    const vocabCatsEl = document.getElementById('vf-vocab-cats');

    const state = {
      mediaType: 'image',
      mediaName: 'None loaded',
      isDemo: false,
      frames: [],
      activeFrameIdx: 0,
      highlightDetIdx: null,
      queryMode: 'auto',
      viewMode: 'table',
      refCanvas: null,
      refFeatures: null,
      refAspect: 1,
      cropMode: false,
      dragStart: null,
      dragCur: null,
      pillFilter: '',
      taxonomy: { totalItems: 0, categories: [], customItems: [] },
    };

    function getAllTaxonomyLabels() {
      const s = new Set();
      for (const cat of state.taxonomy.categories || []) {
        for (const item of cat.items || []) s.add(item);
      }
      return [...s];
    }

    function renderTaxonomy() {
      const { categories = [], totalItems = 0 } = state.taxonomy;
      const q = (vocabSearchEl.value || '').trim().toLowerCase();
      if (vocabCountEl) vocabCountEl.textContent = `${totalItems} object classes across ${categories.length} categories + COCO-80 + ImageNet-1K`;
      if (vocabInlineEl && totalItems > 0) vocabInlineEl.textContent = `${totalItems}-item`;
      const bentoKpiClasses = document.getElementById('bento-kpi-classes');
      const bentoOnlineKpi = document.getElementById('bento-online-kpi');
      const bentoClassesPill = document.getElementById('bento-classes-pill');
      if (bentoKpiClasses && totalItems > 0) bentoKpiClasses.textContent = String(totalItems);
      if (bentoOnlineKpi && totalItems > 0) bentoOnlineKpi.textContent = `${totalItems} Online`;
      if (bentoClassesPill && totalItems > 0) bentoClassesPill.textContent = `Classes: ${totalItems}`;

      const html = categories
        .map((cat) => {
          const items = (cat.items || []).filter((item) => !q || item.toLowerCase().includes(q));
          if (!items.length) return '';
          const isCustom = cat.id === 'custom';
          return `<div class="vf-vocab-cat">
            <div class="vf-vocab-cat-head"><strong>${escapeHtml(cat.name)}</strong><span>${items.length}</span></div>
            <div class="vf-vocab-chips">
              ${items
                .map((item) =>
                  isCustom
                    ? `<span class="vf-vocab-chip is-custom">${escapeHtml(item)} <button type="button" class="vf-vocab-del" data-del="${escapeHtml(item)}" title="Remove">×</button></span>`
                    : `<span class="vf-vocab-chip">${escapeHtml(item)}</span>`
                )
                .join('')}
            </div>
          </div>`;
        })
        .filter(Boolean)
        .join('');

      vocabCatsEl.innerHTML = html || '<div class="vf-hist-empty">No dataset items match your search.</div>';
    }

    async function loadTaxonomy() {
      try {
        const res = await fetch('/api/taxonomy');
        if (!res.ok) throw new Error('taxonomy fetch failed');
        state.taxonomy = await res.json();
      } catch {
        try {
          const res = await fetch('web/taxonomy.json');
          const base = await res.json();
          const allSet = new Set();
          (base.categories || []).forEach((c) => (c.items || []).forEach((i) => allSet.add(i)));
          state.taxonomy = { ...base, totalItems: allSet.size, customItems: [] };
        } catch {
          state.taxonomy = { totalItems: 0, categories: [], customItems: [] };
        }
      }
      renderTaxonomy();
    }

    function setRefFromCanvas(canvas, label = 'Custom crop') {
      state.refCanvas = canvas;
      state.refAspect = Math.max(0.4, Math.min(2.5, canvas.width / Math.max(1, canvas.height)));
      const data = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height);
      state.refFeatures = extractFeatures(data, 0, 0, canvas.width, canvas.height, true);
      refPreview.src = canvas.toDataURL('image/png');
      refPreview.hidden = false;
      refPreview.title = label;
    }

    function loadRefImageFromUrl(url, label = 'Reference image') {
      return new Promise((resolve) => {
        const img = new Image();
        img.onload = () => {
          const c = document.createElement('canvas');
          const scale = Math.min(1, 160 / Math.max(img.width, img.height));
          c.width = Math.max(16, Math.round(img.width * scale));
          c.height = Math.max(16, Math.round(img.height * scale));
          c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
          setRefFromCanvas(c, label);
          resolve();
        };
        img.src = url;
      });
    }

    function scaleToWorkCanvas(source, sw, sh) {
      const scale = Math.min(1, MAX_WORK_DIM / Math.max(sw, sh));
      const c = document.createElement('canvas');
      c.width = Math.max(32, Math.round(sw * scale));
      c.height = Math.max(32, Math.round(sh * scale));
      const ctx = c.getContext('2d');
      ctx.drawImage(source, 0, 0, c.width, c.height);
      return { canvas: c, imgData: ctx.getImageData(0, 0, c.width, c.height) };
    }

    function renderActiveFrame() {
      const frame = state.frames[state.activeFrameIdx];
      if (!frame) {
        viewerCanvas.width = 640;
        viewerCanvas.height = 320;
        viewerCtx.fillStyle = '#090f0e';
        viewerCtx.fillRect(0, 0, 640, 320);
        viewerCtx.fillStyle = '#7e8c81';
        viewerCtx.font = '14px Consolas, monospace';
        viewerCtx.textAlign = 'center';
        viewerCtx.fillText('Upload a room image/video or click Demo Room Image / Video', 320, 160);
        viewerCtx.textAlign = 'left';
        return;
      }

      const { canvas: src, result, timestampSec } = frame;
      viewerCanvas.width = src.width;
      viewerCanvas.height = src.height;
      viewerCtx.drawImage(src, 0, 0);

      if (result && chkHeatmap.checked && result.heatmap) {
        const cw = src.width / result.gridCols;
        const ch = src.height / result.gridRows;
        for (let gy = 0; gy < result.gridRows; gy++) {
          for (let gx = 0; gx < result.gridCols; gx++) {
            const v = result.heatmap[gy * result.gridCols + gx];
            if (v < 0.18) continue;
            const alpha = Math.min(0.38, (v - 0.15) * 0.55);
            viewerCtx.fillStyle = v > 0.55 ? `rgba(255, 255, 255, ${alpha})` : `rgba(212, 212, 216, ${alpha * 0.7})`;
            viewerCtx.fillRect(gx * cw, gy * ch, cw + 0.5, ch + 0.5);
          }
        }
      }

      if (result && chkBoxes.checked && result.detections.length > 0) {
        result.detections.forEach((d, idx) => {
          const isHighlighted = state.highlightDetIdx === idx;
          const stroke = isHighlighted ? '#ffffff' : d.color || '#e4e4e7';
          if (state.highlightDetIdx !== null && !isHighlighted) viewerCtx.globalAlpha = 0.32;
          viewerCtx.strokeStyle = stroke;
          viewerCtx.lineWidth = isHighlighted ? 3.5 : 2;
          viewerCtx.strokeRect(d.x, d.y, d.w, d.h);

          if (chkLabels.checked || isHighlighted) {
            const label = `${d.label} ${Math.round(d.score * 100)}%`;
            viewerCtx.font = 'bold 11px Consolas, monospace';
            const tw = viewerCtx.measureText(label).width + 10;
            const ly = Math.max(0, d.y - 18);
            viewerCtx.fillStyle = stroke;
            viewerCtx.fillRect(d.x, ly, tw, 17);
            viewerCtx.fillStyle = '#09090b';
            viewerCtx.fillText(label, d.x + 5, ly + 12);
          }
          viewerCtx.globalAlpha = 1;
        });
      }

      if (state.mediaType === 'video') {
        viewerCtx.fillStyle = 'rgba(11, 16, 15, 0.82)';
        viewerCtx.fillRect(8, 8, 174, 22);
        viewerCtx.fillStyle = '#f5f5f7';
        viewerCtx.font = 'bold 11px Consolas, monospace';
        viewerCtx.fillText(`FRAME ${state.activeFrameIdx + 1}/${state.frames.length} · ${formatTime(timestampSec)}`, 14, 23);
      }

      if (state.cropMode && state.dragStart && state.dragCur) {
        const rx = Math.min(state.dragStart.x, state.dragCur.x);
        const ry = Math.min(state.dragStart.y, state.dragCur.y);
        const rw = Math.abs(state.dragCur.x - state.dragStart.x);
        const rh = Math.abs(state.dragCur.y - state.dragStart.y);
        viewerCtx.strokeStyle = '#fbbf77';
        viewerCtx.lineWidth = 2;
        viewerCtx.setLineDash([5, 3]);
        viewerCtx.strokeRect(rx, ry, rw, rh);
        viewerCtx.setLineDash([]);
      }
    }

    function collectAllRows() {
      const rows = [];
      state.frames.forEach((f, frameIdx) => {
        if (!f.result || !f.result.detections.length) return;
        f.result.detections.forEach((d, detIdx) => {
          rows.push({
            frameIdx,
            frameNum: frameIdx + 1,
            timestampSec: f.timestampSec,
            timestamp: formatTime(f.timestampSec),
            detIdx,
            label: d.label,
            confidence: Math.round(d.score * 100),
            zone: d.pos.zone,
            cxPct: d.pos.cxPct,
            cyPct: d.pos.cyPct,
            wPct: d.pos.wPct,
            hPct: d.pos.hPct,
            color: d.color || '#f5f5f7',
            source: d.source || f.result.engineUsed || 'unknown',
          });
        });
      });
      return rows;
    }

    function renderInventoryTable() {
      const allRows = collectAllRows();
      const hasAny = allRows.length > 0;
      btnExportCsv.disabled = !hasAny;
      btnExportJson.disabled = !hasAny;

      tableContainer.hidden = state.viewMode !== 'table';
      framesContainer.hidden = state.viewMode !== 'frames';
      btnViewTable.classList.toggle('active', state.viewMode === 'table');
      btnViewFrames.classList.toggle('active', state.viewMode === 'frames');

      if (!hasAny) {
        invSub.textContent = 'No objects detected yet';
        objectPills.innerHTML = '';
        tableBody.innerHTML = '<tr><td colspan="7" class="vf-table-empty">No detections found. Upload a room image/video or lower Min Confidence.</td></tr>';
        framesContainer.innerHTML = '<div class="vf-table-empty">No frame detections yet.</div>';
        return;
      }

      const counts = new Map();
      for (const r of allRows) counts.set(r.label, (counts.get(r.label) || 0) + 1);
      const uniqueSorted = [...counts.entries()].sort((a, b) => b[1] - a[1]);

      invTitle.textContent = state.mediaType === 'video'
        ? 'Frame-by-Frame Room Objects & Positions'
        : 'All Detected Room Objects & Positions';
      invSub.textContent = `${allRows.length} total detection${allRows.length === 1 ? '' : 's'} · ${uniqueSorted.length} unique object type${uniqueSorted.length === 1 ? '' : 's'}`;

      objectPills.innerHTML = [
        `<button type="button" class="vf-obj-pill ${!state.pillFilter ? 'active' : ''}" data-label="">All (${allRows.length})</button>`,
        ...uniqueSorted.map(
          ([label, count]) =>
            `<button type="button" class="vf-obj-pill ${state.pillFilter === label ? 'active' : ''}" data-label="${escapeHtml(label)}">
              <i style="background:${colorForLabel(label)}"></i>${escapeHtml(label)} <b>×${count}</b>
            </button>`
        ),
      ].join('');

      const q = (filterInput.value || '').trim().toLowerCase();
      const filtered = allRows.filter((r) => {
        if (state.pillFilter && r.label !== state.pillFilter) return false;
        if (!q) return true;
        return (
          r.label.toLowerCase().includes(q) ||
          r.zone.toLowerCase().includes(q) ||
          sourceBadgeLabel(r.source).toLowerCase().includes(q) ||
          `frame ${r.frameNum}`.includes(q) ||
          String(r.frameNum) === q ||
          r.timestamp.includes(q)
        );
      });

      if (!filtered.length) {
        tableBody.innerHTML = '<tr><td colspan="7" class="vf-table-empty">No rows match the current filter.</td></tr>';
        framesContainer.innerHTML = '<div class="vf-table-empty">No frame entries match the current filter.</div>';
        return;
      }

      // Flat Table View
      tableBody.innerHTML = filtered
        .map((r) => {
          const isSelected = r.frameIdx === state.activeFrameIdx && r.detIdx === state.highlightDetIdx;
          const frameLabel = state.mediaType === 'video' ? `F${r.frameNum} · ${r.timestamp}` : 'Image';
          return `<tr class="vf-row ${isSelected ? 'active' : ''}" data-frame="${r.frameIdx}" data-det="${r.detIdx}">
            <td class="vf-td-mono">${frameLabel}</td>
            <td><span class="vf-dot" style="background:${r.color}"></span><strong>${escapeHtml(r.label)}</strong></td>
            <td><span class="vf-zone-badge">${escapeHtml(r.zone)}</span></td>
            <td class="vf-td-mono">(${r.cxPct}%, ${r.cyPct}%)</td>
            <td class="vf-td-mono">${r.wPct}%×${r.hPct}%</td>
            <td><span class="vf-src-badge">${escapeHtml(sourceBadgeLabel(r.source))}</span></td>
            <td class="vf-td-conf">${r.confidence}%</td>
          </tr>`;
        })
        .join('');

      // Grouped By-Frame Summary Cards View
      const byFrame = new Map();
      for (const r of filtered) {
        if (!byFrame.has(r.frameIdx)) byFrame.set(r.frameIdx, []);
        byFrame.get(r.frameIdx).push(r);
      }
      framesContainer.innerHTML = [...byFrame.entries()]
        .sort((a, b) => a[0] - b[0])
        .map(([frameIdx, items]) => {
          const f = state.frames[frameIdx];
          const heading = state.mediaType === 'video'
            ? `Frame ${frameIdx + 1} · ${formatTime(f.timestampSec)}`
            : `Uploaded Room Image`;
          const isActiveFrame = frameIdx === state.activeFrameIdx;
          return `<div class="vf-frame-card ${isActiveFrame ? 'active' : ''}">
            <div class="vf-frame-card-head">
              <strong>${heading}</strong>
              <span>${items.length} object${items.length === 1 ? '' : 's'} detected</span>
            </div>
            <div class="vf-frame-items">
              ${items
                .map(
                  (r) => `<button type="button" class="vf-frame-item" data-frame="${r.frameIdx}" data-det="${r.detIdx}">
                    <i style="background:${r.color}"></i>
                    <b>${escapeHtml(r.label)}</b>
                    <span class="vf-zone-badge">${escapeHtml(r.zone)}</span>
                    <small>${r.confidence}%</small>
                  </button>`
                )
                .join('')}
            </div>
          </div>`;
        })
        .join('');
    }

    function renderResultsPanel() {
      const hasResults = state.frames.some((f) => f.result);
      if (!hasResults) {
        resultSummary.innerHTML = `Loaded <strong>${escapeHtml(state.mediaName)}</strong> (${state.frames.length} frame${state.frames.length === 1 ? '' : 's'}). Click <strong>Scan &amp; Detect All Objects</strong>.`;
        timelineWrap.hidden = true;
        matchesStrip.innerHTML = '';
        renderInventoryTable();
        return;
      }

      const activeRes = state.frames[state.activeFrameIdx]?.result;
      const totalDets = state.frames.reduce((sum, f) => sum + (f.result?.detections?.length || 0), 0);
      const uniqueNames = [...new Set(state.frames.flatMap((f) => (f.result?.detections || []).map((d) => d.label)))];
      const engineLabel = activeRes?.engineUsed || 'detector';

      resultSummary.innerHTML = totalDets > 0
        ? `<strong>${totalDets} detection${totalDets === 1 ? '' : 's'}</strong> (${uniqueNames.length} unique) across ${state.frames.length} frame${state.frames.length === 1 ? '' : 's'} · <b>${escapeHtml(uniqueNames.slice(0, 8).join(', '))}${uniqueNames.length > 8 ? '…' : ''}</b> · <code>${escapeHtml(engineLabel)}</code>`
        : `No objects detected above ${rngThresh.value}% confidence. Try lowering Min Confidence or switching Model Engine.`;

      if (state.mediaType === 'video' && state.frames.length > 1) {
        timelineWrap.hidden = false;
        const maxCount = Math.max(1, ...state.frames.map((f) => f.result?.detections?.length || 0));
        timelineBars.innerHTML = state.frames
          .map((f, idx) => {
            const count = f.result?.detections?.length || 0;
            const pct = state.queryMode === 'auto'
              ? Math.round((count / maxCount) * 100)
              : Math.round((f.result?.bestScore || 0) * 100);
            const label = state.queryMode === 'auto' ? `${count} obj` : `${pct}%`;
            return `<button type="button" class="vf-tbar ${idx === state.activeFrameIdx ? 'active' : ''}" data-idx="${idx}" title="Frame ${idx + 1} (${formatTime(f.timestampSec)}) — ${label}">
              <span class="vf-tbar-fill" style="height:${Math.max(8, pct)}%"></span>
              <small>${label}</small>
            </button>`;
          })
          .join('');
      } else {
        timelineWrap.hidden = true;
      }

      if (state.mediaType === 'video') {
        const topFrames = state.frames
          .map((f, idx) => ({ idx, count: f.result?.detections?.length || 0, score: f.result?.bestScore || 0, ts: f.timestampSec }))
          .slice(0, Math.min(8, state.frames.length));
        matchesStrip.innerHTML = topFrames
          .map((item) => {
            const thumbUrl = state.frames[item.idx].canvas.toDataURL('image/jpeg', 0.65);
            const tag = state.queryMode === 'auto' ? `<b>${item.count} obj</b>` : `<b>${Math.round(item.score * 100)}%</b>`;
            return `<button type="button" class="vf-match-card ${item.idx === state.activeFrameIdx ? 'active' : ''}" data-idx="${item.idx}">
              <img src="${thumbUrl}" alt="Frame ${item.idx + 1}">
              <span>F${item.idx + 1} · ${formatTime(item.ts)} · ${tag}</span>
            </button>`;
          })
          .join('');
      } else {
        matchesStrip.innerHTML = '';
      }

      renderInventoryTable();
    }

    function sampleDominantHex(imgData, bx, by, bw, bh) {
      const { data, width, height } = imgData;
      const x0 = Math.max(0, Math.floor(bx));
      const y0 = Math.max(0, Math.floor(by));
      const x1 = Math.min(width, Math.floor(bx + bw));
      const y1 = Math.min(height, Math.floor(by + bh));
      let rSum = 0, gSum = 0, bSum = 0, count = 0;
      const step = Math.max(2, Math.floor(Math.min(x1 - x0, y1 - y0) / 14));
      for (let y = y0; y < y1; y += step) {
        for (let x = x0; x < x1; x += step) {
          const idx = (y * width + x) * 4;
          rSum += data[idx];
          gSum += data[idx + 1];
          bSum += data[idx + 2];
          count++;
        }
      }
      if (!count) return '#a1a1aa';
      const toHex = (v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0');
      return `#${toHex(rSum / count)}${toHex(gSum / count)}${toHex(bSum / count)}`;
    }

    function cropThumbnail(srcCanvas, bx, by, bw, bh) {
      const c = document.createElement('canvas');
      c.width = 96;
      c.height = 64;
      const ctx = c.getContext('2d');
      ctx.fillStyle = '#09090b';
      ctx.fillRect(0, 0, c.width, c.height);
      const sx = Math.max(0, bx), sy = Math.max(0, by);
      const sw = Math.max(4, Math.min(srcCanvas.width - sx, bw));
      const sh = Math.max(4, Math.min(srcCanvas.height - sy, bh));
      ctx.drawImage(srcCanvas, sx, sy, sw, sh, 0, 0, c.width, c.height);
      return c.toDataURL('image/jpeg', 0.78);
    }

    // Build a fully navigable 24x18 3D simulator environment directly from the uploaded image or video!
    function buildUploadedScenePayload() {
      const GRID_W = 24;
      const GRID_H = 18;
      const walls = [];
      const addWall = (x, y) => {
        if (x >= 0 && x < GRID_W && y >= 0 && y < GRID_H) walls.push([x, y]);
      };

      // Outer perimeter
      for (let x = 0; x < GRID_W; x++) { addWall(x, 0); addWall(x, GRID_H - 1); }
      for (let y = 0; y < GRID_H; y++) { addWall(0, y); addWall(GRID_W - 1, y); }

      const objects = [];
      let start = { x: 2.5, y: 9.0, angle: 0 };

      if (state.mediaType === 'video' && state.frames.length > 1) {
        // Multi-zone walkthrough corridor matching video frame progression (F1 -> FN)
        const framesWithDets = state.frames
          .map((f, idx) => ({ f, idx, dets: f.result?.detections || [] }))
          .filter((item) => item.dets.length > 0);

        const zoneCount = framesWithDets.length > 6 ? 3 : 2;
        if (zoneCount === 3) {
          for (let y = 1; y < GRID_H - 1; y++) {
            if (y < 7 || y > 10) addWall(8, y);
            if (y < 7 || y > 10) addWall(16, y);
          }
        } else {
          for (let y = 1; y < GRID_H - 1; y++) {
            if (y < 7 || y > 10) addWall(12, y);
          }
        }

        const wallSet = new Set(walls.map(([x, y]) => `${x},${y}`));
        const seenInZone = new Set();

        const pickFreeSpot = (tx, ty) => {
          let bx = Math.max(1.8, Math.min(GRID_W - 1.8, tx));
          let by = Math.max(1.8, Math.min(GRID_H - 1.8, ty));
          for (let r = 0; r <= 4; r += 0.7) {
            for (let a = 0; a < Math.PI * 2; a += Math.PI / 4) {
              const cx = bx + Math.cos(a) * r;
              const cy = by + Math.sin(a) * r;
              if (cx < 1.6 || cx > GRID_W - 1.6 || cy < 1.6 || cy > GRID_H - 1.6) continue;
              if (wallSet.has(`${Math.floor(cx)},${Math.floor(cy)}`)) continue;
              if (objects.every((o) => Math.hypot(o.x - cx, o.y - cy) >= 1.55)) {
                return { x: cx, y: cy };
              }
            }
          }
          return { x: bx, y: by };
        };

        const perFrameTotal = Math.max(1, state.frames.length - 1);
        framesWithDets.forEach(({ f, idx, dets }) => {
          const zIdx = Math.min(zoneCount - 1, Math.floor((idx / Math.max(1, perFrameTotal)) * zoneCount));
          const zoneW = (GRID_W - 2) / zoneCount;
          const zoneX0 = 1 + zIdx * zoneW;
          const topDets = [...dets].sort((a, b) => b.score - a.score).slice(0, 4);

          topDets.forEach((d, dIdx) => {
            if (objects.length >= 16) return;
            const normLabel = String(d.label || 'object').trim().toLowerCase();
            const key = `${zIdx}:${normLabel}`;
            if (seenInZone.has(key)) return;
            seenInZone.add(key);

            const cx = d.pos ? d.pos.cxPct / 100 : (d.x + d.w / 2) / f.canvas.width;
            const cy = d.pos ? d.pos.cyPct / 100 : (d.y + d.h / 2) / f.canvas.height;
            const rawX = zoneX0 + 1.1 + cx * Math.max(2.5, zoneW - 2.2);
            const rawY = 2.0 + cy * (GRID_H - 4.0);
            const spot = pickFreeSpot(rawX, rawY);
            const area = ((d.pos?.wPct || 16) * (d.pos?.hPct || 16)) / 10000;
            const r = Math.max(0.32, Math.min(0.75, 0.34 + Math.sqrt(area) * 0.9));
            const h = Math.max(0.45, Math.min(1.0, 0.48 + ((d.pos?.hPct || 25) / 100) * 0.65));
            const zoneLabel = d.pos?.zone || 'Center';
            const cleanTitle = normLabel.replace(/\b\w/g, (c) => c.toUpperCase());

            objects.push({
              id: `up-v-${idx}-${dIdx}`,
              category: normLabel,
              label: `${cleanTitle} (F${idx + 1})`,
              desc: `${normLabel} detected in frame ${idx + 1} at ${zoneLabel.toLowerCase()}`,
              color: sampleDominantHex(f.imgData, d.x, d.y, d.w, d.h),
              thumb: cropThumbnail(f.canvas, d.x, d.y, d.w, d.h),
              x: Number(spot.x.toFixed(2)),
              y: Number(spot.y.toFixed(2)),
              r: Number(r.toFixed(2)),
              h: Number(h.toFixed(2)),
              frameNum: idx + 1,
              timestamp: formatTime(f.timestampSec),
              confidence: Math.round(d.score * 100),
              zone: zoneLabel,
            });
          });
        });

        start = { x: 2.2, y: 9.0, angle: 0 };
      } else {
        // Single uploaded image -> preserve exact left/right and top/bottom spatial layout!
        const frame = state.frames[state.activeFrameIdx] || state.frames[0];
        if (!frame || !frame.result) return null;
        const dets = [...(frame.result.detections || [])].sort((a, b) => b.score - a.score).slice(0, 14);
        if (!dets.length) return null;

        // Add subtle side partitions that echo room framing without blocking sightlines
        addWall(1, 5); addWall(2, 5);
        addWall(GRID_W - 2, 5); addWall(GRID_W - 3, 5);

        const wallSet = new Set(walls.map(([x, y]) => `${x},${y}`));
        const pickFreeSpot = (tx, ty) => {
          let bx = Math.max(2.2, Math.min(GRID_W - 2.2, tx));
          let by = Math.max(2.0, Math.min(GRID_H - 3.8, ty));
          for (let r = 0; r <= 4.5; r += 0.7) {
            for (let a = 0; a < Math.PI * 2; a += Math.PI / 4) {
              const cx = bx + Math.cos(a) * r;
              const cy = by + Math.sin(a) * r;
              if (cx < 2.0 || cx > GRID_W - 2.0 || cy < 1.8 || cy > GRID_H - 3.5) continue;
              if (wallSet.has(`${Math.floor(cx)},${Math.floor(cy)}`)) continue;
              if (objects.every((o) => Math.hypot(o.x - cx, o.y - cy) >= 1.75)) {
                return { x: cx, y: cy };
              }
            }
          }
          return { x: bx, y: by };
        };

        dets.forEach((d, dIdx) => {
          const normLabel = String(d.label || 'object').trim().toLowerCase();
          const cx = d.pos ? d.pos.cxPct / 100 : (d.x + d.w / 2) / frame.canvas.width;
          const cy = d.pos ? d.pos.cyPct / 100 : (d.y + d.h / 2) / frame.canvas.height;
          // Top of image -> deeper into the room (smaller y); left/right -> x
          const rawX = 2.6 + cx * (GRID_W - 5.2);
          const rawY = 2.3 + cy * (GRID_H - 6.8);
          const spot = pickFreeSpot(rawX, rawY);
          const area = ((d.pos?.wPct || 16) * (d.pos?.hPct || 16)) / 10000;
          const r = Math.max(0.34, Math.min(0.8, 0.36 + Math.sqrt(area) * 0.95));
          const h = Math.max(0.45, Math.min(1.0, 0.48 + ((d.pos?.hPct || 25) / 100) * 0.65));
          const zoneLabel = d.pos?.zone || 'Center';
          const cleanTitle = normLabel.replace(/\b\w/g, (c) => c.toUpperCase());

          objects.push({
            id: `up-i-${dIdx}`,
            category: normLabel,
            label: cleanTitle,
            desc: `${normLabel} at ${zoneLabel.toLowerCase()} (${Math.round(cx * 100)}%, ${Math.round(cy * 100)}%)`,
            color: sampleDominantHex(frame.imgData, d.x, d.y, d.w, d.h),
            thumb: cropThumbnail(frame.canvas, d.x, d.y, d.w, d.h),
            x: Number(spot.x.toFixed(2)),
            y: Number(spot.y.toFixed(2)),
            r: Number(r.toFixed(2)),
            h: Number(h.toFixed(2)),
            frameNum: 1,
            timestamp: '00:00.0',
            confidence: Math.round(d.score * 100),
            zone: zoneLabel,
          });
        });

        start = { x: GRID_W / 2, y: GRID_H - 2.4, angle: -Math.PI / 2 };
      }

      if (!objects.length) return null;
      return {
        name: `Uploaded: ${state.mediaName}`,
        mediaName: state.mediaName,
        mediaType: state.mediaType,
        frameCount: state.frames.length,
        walls,
        start,
        objects,
      };
    }

    function syncSceneToSimulator(scrollToSim = false) {
      const payload = buildUploadedScenePayload();
      if (!payload) return;
      if (btnSendSim) btnSendSim.disabled = false;
      if (typeof window.MTU3D_SYNC_UPLOADED_SCENE === 'function') {
        window.MTU3D_SYNC_UPLOADED_SCENE(payload, scrollToSim);
      }
    }

    async function saveSearchLog(entry) {
      try {
        const res = await fetch('/api/search-log', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(entry),
        });
        const data = await res.json();
        renderHistory(data.items || []);
      } catch {}
    }

    async function loadHistory() {
      try {
        const res = await fetch('/api/search-log');
        const data = await res.json();
        renderHistory(data.items || []);
      } catch {
        historyList.innerHTML = '<div class="vf-hist-empty">Start Node server to persist scan history.</div>';
      }
    }

    function renderHistory(items) {
      const bentoScansCount = document.getElementById('bento-scans-count');
      if (bentoScansCount) bentoScansCount.textContent = String(items.length);
      if (!items.length) {
        historyList.innerHTML = '<div class="vf-hist-empty">No scans logged yet.</div>';
        return;
      }
      historyList.innerHTML = items
        .slice(0, 8)
        .map((i) => {
          const desc = i.queryType === 'auto-detect'
            ? (i.uniqueObjects?.length ? i.uniqueObjects.slice(0, 4).join(', ') : `${i.detectionsCount} detections`)
            : (i.queryType === 'text' ? `"${i.queryLabel}"` : 'Reference Image');
          return `<div class="vf-hist-row">
            <span class="vf-hist-tag">${escapeHtml(i.mediaType.toUpperCase())}</span>
            <strong>${escapeHtml(i.mediaName)}</strong>
            <span>${escapeHtml(desc)}</span>
            <b>${i.detectionsCount}</b>
            <small>${i.framesScanned}f · ${i.bestConfidence}%</small>
          </div>`;
        })
        .join('');
    }

    async function runScan() {
      if (!state.frames.length) {
        resultSummary.textContent = 'Please upload a room image or video, or click Demo Room Image / Video.';
        return;
      }
      if (state.queryMode === 'image' && !state.refFeatures) {
        resultSummary.textContent = 'Upload a target image or click "Draw Box on Scene" to crop a target first.';
        return;
      }

      const topK = Number(rngTopK.value);
      const threshold = Number(rngThresh.value) / 100;
      const enginePref = engineSelect.value;
      const useTiling = chkTiling.checked;
      const useDeep = chkDeep.checked;

      progressWrap.hidden = false;
      btnRun.disabled = true;
      state.highlightDetIdx = null;
      state.pillFilter = '';

      let coco = null;
      let mobileNet = null;
      let owl = null;

      if (state.queryMode === 'auto' && !state.isDemo) {
        if (enginePref === 'owlvit') {
          owl = await ensureOwlVit(engineBadge, (msg, pct) => {
            progressText.textContent = msg;
            progressBar.style.width = `${Math.max(5, Math.min(95, Math.round(pct)))}%`;
          });
          if (!owl) {
            coco = await ensureCocoModel(engineBadge);
            if (useDeep) mobileNet = await ensureMobileNetModel(engineBadge);
          }
        } else if (enginePref === 'hybrid' || enginePref === 'coco') {
          progressText.textContent = 'Loading COCO-SSD MobileNetV2…';
          progressBar.style.width = '8%';
          coco = await ensureCocoModel(engineBadge);
          if (enginePref === 'hybrid' && useDeep) {
            progressText.textContent = 'Loading ImageNet-1K MobileNetV2…';
            progressBar.style.width = '18%';
            mobileNet = await ensureMobileNetModel(engineBadge);
          }
        }
      }

      const owlLabels = getAllTaxonomyLabels();
      let bestIdx = 0;
      let bestMetric = -1;

      for (let i = 0; i < state.frames.length; i++) {
        const frame = state.frames[i];
        progressText.textContent = `Scanning frame ${i + 1} / ${state.frames.length}…`;
        progressBar.style.width = `${Math.round(((i + 1) / state.frames.length) * 100)}%`;
        await new Promise((r) => setTimeout(r, 0));

        let res;
        if (state.queryMode === 'auto') {
          if (owl && !state.isDemo) {
            res = await runOwlVitOnFrame(
              frame.canvas,
              owl,
              owlLabels,
              threshold,
              topK,
              (msg) => { progressText.textContent = `Frame ${i + 1}/${state.frames.length} · ${msg}`; }
            );
          } else if (coco && !state.isDemo) {
            let combined = await runCocoTiled(frame.canvas, coco, threshold, useTiling);
            const dedupedCoco = classAwareNms(combined, topK, 0.42);
            let engineUsed = useTiling ? 'coco-ssd-mobilenet_v2-tiled' : 'coco-ssd-mobilenet_v2';

            if (mobileNet && enginePref === 'hybrid' && useDeep) {
              progressText.textContent = `Frame ${i + 1}/${state.frames.length} · Classifying uncovered regions (MobileNet-1K)…`;
              const deepBoxes = await runMobileNetRegions(frame.canvas, frame.imgData, dedupedCoco, mobileNet, Math.max(0.2, threshold));
              if (deepBoxes.length) {
                combined = [...dedupedCoco, ...deepBoxes];
                engineUsed = 'hybrid:coco-ssd+mobilenet-1k';
              }
            }

            let finalDets = classAwareNms(combined, topK, 0.42).map((d) => ({
              ...d,
              color: colorForLabel(d.label),
              pos: describePosition(d, frame.canvas.width, frame.canvas.height),
            }));
            if (!finalDets.length && enginePref !== 'coco') {
              res = autoDetectLocalCV(frame.imgData, topK, threshold);
            } else {
              const hm = buildHeatmap(finalDets, frame.canvas.width, frame.canvas.height);
              res = { detections: finalDets, bestScore: finalDets[0]?.score || 0, ...hm, engineUsed };
            }
          } else {
            res = autoDetectLocalCV(frame.imgData, topK, threshold);
          }
        } else {
          res = searchTargetInFrame({
            imgData: frame.imgData,
            queryMode: state.queryMode,
            refFeatures: state.refFeatures,
            refAspect: state.refAspect,
            textQuery: textInput.value,
            topK,
            threshold,
          });
        }

        frame.result = res;
        const metric = state.queryMode === 'auto' ? res.detections.length + res.bestScore : res.bestScore;
        if (metric > bestMetric) { bestMetric = metric; bestIdx = i; }
      }

      state.activeFrameIdx = bestIdx;
      progressWrap.hidden = true;
      btnRun.disabled = false;
      renderActiveFrame();
      renderResultsPanel();
      syncSceneToSimulator(false);

      const allRows = collectAllRows();
      const uniqueObjects = [...new Set(allRows.map((r) => r.label))];
      const bestFrame = state.frames[bestIdx];
      await saveSearchLog({
        mediaName: state.mediaName,
        mediaType: state.mediaType,
        queryType: state.queryMode === 'auto' ? 'auto-detect' : state.queryMode === 'text' ? 'text' : 'reference-image',
        queryLabel: state.queryMode === 'text' ? textInput.value : state.queryMode === 'auto' ? 'All room objects' : 'Target crop',
        framesScanned: state.frames.length,
        bestConfidence: Math.round((bestFrame.result?.bestScore || 0) * 100),
        bestTimestampSec: state.mediaType === 'video' ? bestFrame.timestampSec : null,
        detectionsCount: allRows.length,
        uniqueObjects,
        engine: bestFrame.result?.engineUsed || 'hybrid',
      });
    }

    async function loadSceneFile(file) {
      if (!file) return;
      state.mediaName = file.name;
      state.isDemo = false;
      state.frames = [];
      state.activeFrameIdx = 0;
      state.highlightDetIdx = null;

      if (file.type.startsWith('video/')) {
        state.mediaType = 'video';
        progressWrap.hidden = false;
        progressText.textContent = 'Decoding video frames…';
        progressBar.style.width = '10%';

        const url = URL.createObjectURL(file);
        const video = document.createElement('video');
        video.src = url;
        video.muted = true;
        video.playsInline = true;

        try {
          await new Promise((resolve, reject) => {
            video.onloadedmetadata = resolve;
            video.onerror = () => reject(new Error('Unsupported video codec in this browser'));
          });
        } catch (err) {
          URL.revokeObjectURL(url);
          progressWrap.hidden = true;
          resultSummary.textContent = `Could not decode video: ${err.message}. Try MP4 (H.264) or WEBM.`;
          return;
        }

        if (!video.duration || !isFinite(video.duration)) {
          URL.revokeObjectURL(url);
          progressWrap.hidden = true;
          return;
        }

        const desired = Number(frameCountSelect.value) || 12;
        const count = Math.min(desired, Math.max(4, Math.ceil(video.duration * 2)));
        for (let i = 0; i < count; i++) {
          const t = Math.min(video.duration - 0.05, ((i + 0.5) / count) * video.duration);
          await new Promise((resolve) => {
            const onSeek = () => { video.removeEventListener('seeked', onSeek); resolve(); };
            video.addEventListener('seeked', onSeek);
            video.currentTime = Math.max(0, t);
            setTimeout(resolve, 1200);
          });
          const scaled = scaleToWorkCanvas(video, video.videoWidth || 640, video.videoHeight || 360);
          state.frames.push({ ...scaled, timestampSec: t, result: null });
          progressText.textContent = `Extracted frame ${i + 1} / ${count} (${formatTime(t)})`;
          progressBar.style.width = `${Math.round(((i + 1) / count) * 100)}%`;
        }
        URL.revokeObjectURL(url);
        progressWrap.hidden = true;
      } else {
        state.mediaType = 'image';
        const url = URL.createObjectURL(file);
        const img = new Image();
        await new Promise((resolve) => { img.onload = resolve; img.src = url; });
        const scaled = scaleToWorkCanvas(img, img.width, img.height);
        state.frames = [{ ...scaled, timestampSec: 0, result: null }];
        URL.revokeObjectURL(url);
      }

      renderActiveFrame();
      renderResultsPanel();
      if (state.queryMode === 'auto' || state.queryMode === 'text' || (state.queryMode === 'image' && state.refFeatures)) {
        runScan();
      }
    }

    function loadDemoImage() {
      const c = document.createElement('canvas');
      c.width = 480;
      c.height = 240;
      drawDemoRoom(c.getContext('2d'), 480, 240, 0);
      state.mediaType = 'image';
      state.mediaName = 'Demo Living Room.png';
      state.isDemo = true;
      state.frames = [{ canvas: c, imgData: c.getContext('2d').getImageData(0, 0, c.width, c.height), timestampSec: 0, result: null }];
      state.activeFrameIdx = 0;

      const ref = document.createElement('canvas');
      ref.width = 56; ref.height = 68;
      ref.getContext('2d').drawImage(c, 144, 98, 56, 86, 0, 0, 56, 68);
      setRefFromCanvas(ref, 'Demo potted plant crop');

      renderActiveFrame();
      runScan();
    }

    function loadDemoVideo() {
      state.mediaType = 'video';
      state.mediaName = 'Demo Room Walkthrough.mp4 (12 frames)';
      state.isDemo = true;
      state.frames = [];
      const total = 12;
      for (let i = 0; i < total; i++) {
        const c = document.createElement('canvas');
        c.width = 420;
        c.height = 240;
        drawDemoRoom(c.getContext('2d'), 420, 240, (i / (total - 1)) * 410);
        state.frames.push({
          canvas: c,
          imgData: c.getContext('2d').getImageData(0, 0, c.width, c.height),
          timestampSec: i * 0.8,
          result: null,
        });
      }
      state.activeFrameIdx = 0;

      const ref = document.createElement('canvas');
      ref.width = 64; ref.height = 64;
      ref.getContext('2d').drawImage(state.frames[9].canvas, 224, 98, 78, 86, 0, 0, 64, 64);
      setRefFromCanvas(ref, 'Demo red armchair crop');

      renderActiveFrame();
      runScan();
    }

    // Event bindings
    queryTabs.forEach((tab) => {
      tab.addEventListener('click', () => {
        queryTabs.forEach((t) => t.classList.remove('active'));
        tab.classList.add('active');
        state.queryMode = tab.dataset.qmode;
        document.getElementById('vf-q-auto').hidden = state.queryMode !== 'auto';
        document.getElementById('vf-q-image').hidden = state.queryMode !== 'image';
        document.getElementById('vf-q-text').hidden = state.queryMode !== 'text';
        btnRun.textContent = state.queryMode === 'auto' ? '⌕ Scan & Detect Objects' : '⌕ Find Target in Media';
      });
    });

    btnViewTable.addEventListener('click', () => { state.viewMode = 'table'; renderInventoryTable(); });
    btnViewFrames.addEventListener('click', () => { state.viewMode = 'frames'; renderInventoryTable(); });

    textChips.addEventListener('click', (e) => {
      const chip = e.target.closest('.chip');
      if (!chip) return;
      textInput.value = chip.dataset.query;
      if (state.frames.length) runScan();
    });

    sceneDrop.addEventListener('click', () => sceneInput.click());
    sceneInput.addEventListener('change', (e) => loadSceneFile(e.target.files?.[0]));
    sceneDrop.addEventListener('dragover', (e) => { e.preventDefault(); sceneDrop.classList.add('drag'); });
    sceneDrop.addEventListener('dragleave', () => sceneDrop.classList.remove('drag'));
    sceneDrop.addEventListener('drop', (e) => {
      e.preventDefault();
      sceneDrop.classList.remove('drag');
      loadSceneFile(e.dataTransfer.files?.[0]);
    });

    refDrop.addEventListener('click', () => refInput.click());
    refInput.addEventListener('change', async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      const url = URL.createObjectURL(file);
      await loadRefImageFromUrl(url, file.name);
      URL.revokeObjectURL(url);
      if (state.frames.length) runScan();
    });

    btnDemoImage.addEventListener('click', loadDemoImage);
    btnDemoVideo.addEventListener('click', loadDemoVideo);
    btnRun.addEventListener('click', runScan);
    chkHeatmap.addEventListener('change', renderActiveFrame);
    chkBoxes.addEventListener('change', renderActiveFrame);
    chkLabels.addEventListener('change', renderActiveFrame);
    rngTopK.addEventListener('input', () => (lblTopK.textContent = rngTopK.value));
    rngThresh.addEventListener('input', () => (lblThresh.textContent = `${rngThresh.value}%`));
    filterInput.addEventListener('input', renderInventoryTable);

    objectPills.addEventListener('click', (e) => {
      const pill = e.target.closest('.vf-obj-pill');
      if (!pill) return;
      state.pillFilter = pill.dataset.label || '';
      renderInventoryTable();
    });

    function onPickDetection(e) {
      const el = e.target.closest('[data-frame][data-det]');
      if (!el) return;
      state.activeFrameIdx = Number(el.dataset.frame);
      state.highlightDetIdx = Number(el.dataset.det);
      renderActiveFrame();
      renderResultsPanel();
    }
    tableBody.addEventListener('click', onPickDetection);
    framesContainer.addEventListener('click', onPickDetection);

    // Taxonomy explorer events
    vocabSearchEl.addEventListener('input', renderTaxonomy);
    async function addCustomItem() {
      const item = (vocabNewItemEl.value || '').trim().toLowerCase();
      if (item.length < 2) return;
      vocabNewItemEl.value = '';
      try {
        const res = await fetch('/api/taxonomy/custom', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ item }),
        });
        if (res.ok) state.taxonomy = await res.json();
      } catch {
        const custom = state.taxonomy.categories.find((c) => c.id === 'custom');
        if (custom) {
          if (!custom.items.includes(item)) custom.items.push(item);
        } else {
          state.taxonomy.categories.push({ id: 'custom', name: 'Custom User Items', items: [item] });
        }
        state.taxonomy.totalItems = getAllTaxonomyLabels().length;
      }
      renderTaxonomy();
    }
    vocabAddBtn.addEventListener('click', addCustomItem);
    vocabNewItemEl.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') { e.preventDefault(); addCustomItem(); }
    });
    vocabCatsEl.addEventListener('click', async (e) => {
      const btn = e.target.closest('[data-del]');
      if (!btn) return;
      const item = btn.dataset.del;
      try {
        const res = await fetch(`/api/taxonomy/custom?item=${encodeURIComponent(item)}`, { method: 'DELETE' });
        if (res.ok) state.taxonomy = await res.json();
      } catch {}
      renderTaxonomy();
    });

    btnCrop.addEventListener('click', () => {
      if (!state.frames.length) return;
      state.cropMode = !state.cropMode;
      btnCrop.classList.toggle('primary', state.cropMode);
      btnCrop.textContent = state.cropMode ? '✂ Drag on frame to crop…' : '✂ Draw Box on Scene';
      viewerCanvas.style.cursor = state.cropMode ? 'crosshair' : 'default';
    });

    function canvasPos(e) {
      const rect = viewerCanvas.getBoundingClientRect();
      return {
        x: ((e.clientX - rect.left) / rect.width) * viewerCanvas.width,
        y: ((e.clientY - rect.top) / rect.height) * viewerCanvas.height,
      };
    }

    viewerCanvas.addEventListener('mousedown', (e) => {
      if (!state.cropMode || !state.frames.length) return;
      state.dragStart = canvasPos(e);
      state.dragCur = state.dragStart;
    });
    viewerCanvas.addEventListener('mousemove', (e) => {
      if (!state.cropMode || !state.dragStart) return;
      state.dragCur = canvasPos(e);
      renderActiveFrame();
    });
    window.addEventListener('mouseup', () => {
      if (!state.cropMode || !state.dragStart || !state.dragCur) return;
      const rx = Math.min(state.dragStart.x, state.dragCur.x);
      const ry = Math.min(state.dragStart.y, state.dragCur.y);
      const rw = Math.abs(state.dragCur.x - state.dragStart.x);
      const rh = Math.abs(state.dragCur.y - state.dragStart.y);
      state.dragStart = null; state.dragCur = null;
      state.cropMode = false;
      btnCrop.classList.remove('primary');
      btnCrop.textContent = '✂ Draw Box on Scene';
      viewerCanvas.style.cursor = 'default';

      if (rw >= 14 && rh >= 14) {
        const src = state.frames[state.activeFrameIdx].canvas;
        const c = document.createElement('canvas');
        c.width = Math.round(rw); c.height = Math.round(rh);
        c.getContext('2d').drawImage(src, rx, ry, rw, rh, 0, 0, c.width, c.height);
        setRefFromCanvas(c, 'Cropped from scene');
        state.queryMode = 'image';
        queryTabs.forEach((t) => t.classList.toggle('active', t.dataset.qmode === 'image'));
        document.getElementById('vf-q-auto').hidden = true;
        document.getElementById('vf-q-image').hidden = false;
        document.getElementById('vf-q-text').hidden = true;
        btnRun.textContent = '⌕ Find Target in Media';
        runScan();
      } else {
        renderActiveFrame();
      }
    });

    timelineBars.addEventListener('click', (e) => {
      const btn = e.target.closest('.vf-tbar');
      if (!btn) return;
      state.activeFrameIdx = Number(btn.dataset.idx);
      state.highlightDetIdx = null;
      renderActiveFrame();
      renderResultsPanel();
    });

    matchesStrip.addEventListener('click', (e) => {
      const btn = e.target.closest('.vf-match-card');
      if (!btn) return;
      state.activeFrameIdx = Number(btn.dataset.idx);
      state.highlightDetIdx = null;
      renderActiveFrame();
      renderResultsPanel();
    });

    btnExport.addEventListener('click', () => {
      if (!state.frames.length) return;
      renderActiveFrame();
      const a = document.createElement('a');
      a.download = `mtu3d-detected-frame-${state.activeFrameIdx + 1}.png`;
      a.href = viewerCanvas.toDataURL('image/png');
      a.click();
    });

    if (btnSendSim) {
      btnSendSim.addEventListener('click', () => syncSceneToSimulator(true));
    }

    btnExportCsv.addEventListener('click', () => {
      const rows = collectAllRows();
      if (!rows.length) return;
      const header = 'Frame,Timestamp,Object,PositionZone,CenterX%,CenterY%,Width%,Height%,Model,Confidence%\n';
      const body = rows
        .map((r) => `${r.frameNum},${r.timestamp},"${r.label.replace(/"/g, '""')}","${r.zone}",${r.cxPct},${r.cyPct},${r.wPct},${r.hPct},"${sourceBadgeLabel(r.source)}",${r.confidence}`)
        .join('\n');
      downloadFile('mtu3d-room-detections.csv', header + body, 'text/csv;charset=utf-8');
    });

    btnExportJson.addEventListener('click', () => {
      const rows = collectAllRows();
      if (!rows.length) return;
      downloadFile(
        'mtu3d-room-detections.json',
        JSON.stringify({ mediaName: state.mediaName, mediaType: state.mediaType, framesScanned: state.frames.length, detections: rows }, null, 2),
        'application/json'
      );
    });

    btnClearLog.addEventListener('click', async () => {
      try { await fetch('/api/search-log', { method: 'DELETE' }); } catch {}
      renderHistory([]);
    });

    loadTaxonomy();
    renderActiveFrame();
    loadHistory();
  }

  document.addEventListener('DOMContentLoaded', initFinder);
})();
