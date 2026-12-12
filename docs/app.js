/* NeuroRacer GitHub Pages — Interactive Web Demo + Benchmark Charts + Screenshot Gallery */

(() => {
  // ==================== 1. SCREENSHOT GALLERY ====================
  const GALLERY = {
    lobby: {
      src: 'screenshots/lobby.png',
      title: '主選單大廳（Mode Launcher）',
      desc: '開啟即呈現三大介面卡片與 4 條遞進難度賽道選擇，隨時可自由切換或按 Esc 返回。',
    },
    solo: {
      src: 'screenshots/solo.png',
      title: '頁面一 · 單人試玩模式（Solo Play）',
      desc: '3-2-1 倒數起跑、25%/50%/75% 進度提醒、右側 AI 同款 7 方向雷射距離條與個人最佳紀錄（PB）。',
    },
    evolve: {
      src: 'screenshots/evolve.png',
      title: '頁面二 · AI 神經演化實驗室（AI Evolution）',
      desc: '60 台賽車同步演化，即時呈現神經網路連線遮罩拓撲、適應度曲線、首度完賽慶祝橫幅與 23 欄 CSV 匯出。',
    },
    race: {
      src: 'screenshots/race.png',
      title: '頁面三 · 人機同場競速（Human vs AI）',
      desc: '與最強演化 AI 冠軍同場起跑，賽中即時播報超車／出局、右側窺看 AI 大腦，撞車或完賽皆可直接點擊按鈕重賽。',
    },
  };

  document.querySelectorAll('[data-gallery]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const key = btn.dataset.gallery;
      const item = GALLERY[key];
      if (!item) return;
      document.querySelectorAll('[data-gallery]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById('gallery-img').src = item.src;
      document.getElementById('gallery-title').textContent = item.title;
      document.getElementById('gallery-desc').textContent = item.desc;
    });
  });

  // ==================== 2. COPY BUTTONS ====================
  document.querySelectorAll('.copy-btn').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const code = btn.parentElement.querySelector('pre').innerText;
      try {
        await navigator.clipboard.writeText(code);
        btn.textContent = '已複製!';
        setTimeout(() => (btn.textContent = '複製'), 1500);
      } catch {
        btn.textContent = '複製失敗';
      }
    });
  });

  // ==================== 3. BENCHMARK INTERACTIVE CHART ====================
  const bData = window.BENCHMARK_DATA;
  if (bData) {
    let activeMetric = 'best_fit';
    const METRIC_META = {
      best_fit: { label: '最佳適應度 (Best Fitness)', unit: '', maxMin: 4200 },
      best_prog: { label: '最高賽道進度 (%)', unit: '%', maxMin: 100 },
      win_rate: { label: '族群完賽率 (%)', unit: '%', maxMin: 20 },
      mut_rate: { label: '自適應突變率 (%)', unit: '%', maxMin: 25 },
    };

    const chartCanvas = document.getElementById('bench-chart');
    const cctx = chartCanvas.getContext('2d');
    const tooltip = document.getElementById('chart-tooltip');
    let hoverGenIdx = -1;

    function drawBenchmarkChart() {
      const W = chartCanvas.width;
      const H = chartCanvas.height;
      const pad = { l: 58, r: 24, t: 24, b: 36 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;

      cctx.clearRect(0, 0, W, H);
      cctx.fillStyle = '#0d121c';
      cctx.fillRect(0, 0, W, H);

      const meta = METRIC_META[activeMetric];
      let maxVal = meta.maxMin;
      for (const tr of bData.tracks) {
        for (const pt of tr.series) {
          if (pt[activeMetric] > maxVal) maxVal = pt[activeMetric] * 1.08;
        }
      }

      // Grid lines
      cctx.font = '11px ui-monospace, Menlo, monospace';
      cctx.textAlign = 'right';
      for (let i = 0; i <= 4; i++) {
        const frac = i / 4;
        const y = pad.t + ph * (1 - frac);
        cctx.strokeStyle = '#1d273b';
        cctx.lineWidth = 1;
        cctx.beginPath();
        cctx.moveTo(pad.l, y);
        cctx.lineTo(W - pad.r, y);
        cctx.stroke();
        cctx.fillStyle = '#8e9eb8';
        cctx.fillText(`${Math.round(maxVal * frac)}${meta.unit}`, pad.l - 8, y + 4);
      }

      const nGens = bData.tracks[0].series.length;
      cctx.textAlign = 'center';
      for (const gTick of [1, 10, 20, 30, 40, nGens]) {
        const x = pad.l + ((gTick - 1) / Math.max(1, nGens - 1)) * pw;
        cctx.fillStyle = '#8e9eb8';
        cctx.fillText(`G${gTick}`, x, H - 12);
      }

      // Track series
      for (const tr of bData.tracks) {
        // Optional min-max band for best_fit
        if (activeMetric === 'best_fit') {
          cctx.fillStyle = tr.color + '22';
          cctx.beginPath();
          tr.series.forEach((pt, idx) => {
            const x = pad.l + (idx / Math.max(1, nGens - 1)) * pw;
            const y = pad.t + ph * (1 - pt.best_fit_max / maxVal);
            if (idx === 0) cctx.moveTo(x, y);
            else cctx.lineTo(x, y);
          });
          for (let idx = nGens - 1; idx >= 0; idx--) {
            const pt = tr.series[idx];
            const x = pad.l + (idx / Math.max(1, nGens - 1)) * pw;
            const y = pad.t + ph * (1 - pt.best_fit_min / maxVal);
            cctx.lineTo(x, y);
          }
          cctx.closePath();
          cctx.fill();
        }

        cctx.strokeStyle = tr.color;
        cctx.lineWidth = 2.5;
        cctx.beginPath();
        tr.series.forEach((pt, idx) => {
          const x = pad.l + (idx / Math.max(1, nGens - 1)) * pw;
          const y = pad.t + ph * (1 - pt[activeMetric] / maxVal);
          if (idx === 0) cctx.moveTo(x, y);
          else cctx.lineTo(x, y);
        });
        cctx.stroke();
      }

      // Hover crosshair
      if (hoverGenIdx >= 0 && hoverGenIdx < nGens) {
        const hx = pad.l + (hoverGenIdx / Math.max(1, nGens - 1)) * pw;
        cctx.strokeStyle = '#64748b';
        cctx.setLineDash([4, 4]);
        cctx.beginPath();
        cctx.moveTo(hx, pad.t);
        cctx.lineTo(hx, pad.t + ph);
        cctx.stroke();
        cctx.setLineDash([]);

        for (const tr of bData.tracks) {
          const pt = tr.series[hoverGenIdx];
          const hy = pad.t + ph * (1 - pt[activeMetric] / maxVal);
          cctx.fillStyle = tr.color;
          cctx.beginPath();
          cctx.arc(hx, hy, 4.5, 0, Math.PI * 2);
          cctx.fill();
        }
      }
    }

    chartCanvas.addEventListener('mousemove', (e) => {
      const rect = chartCanvas.getBoundingClientRect();
      const sx = ((e.clientX - rect.left) / rect.width) * chartCanvas.width;
      const padL = 58;
      const pw = chartCanvas.width - 82;
      const nGens = bData.tracks[0].series.length;
      const idx = Math.round(((sx - padL) / pw) * (nGens - 1));
      if (idx >= 0 && idx < nGens) {
        hoverGenIdx = idx;
        const meta = METRIC_META[activeMetric];
        let html = `<strong>Generation ${idx + 1}</strong><br>`;
        for (const tr of bData.tracks) {
          const v = tr.series[idx][activeMetric];
          html += `<span style="color:${tr.color}">●</span> ${tr.name}: <strong>${v}${meta.unit}</strong><br>`;
        }
        tooltip.innerHTML = html;
        tooltip.style.display = 'block';
        tooltip.style.left = `${Math.min(rect.width - 240, Math.max(12, e.clientX - rect.left + 14))}px`;
        tooltip.style.top = '18px';
        drawBenchmarkChart();
      }
    });
    chartCanvas.addEventListener('mouseleave', () => {
      hoverGenIdx = -1;
      tooltip.style.display = 'none';
      drawBenchmarkChart();
    });

    document.querySelectorAll('[data-metric]').forEach((btn) => {
      btn.addEventListener('click', () => {
        activeMetric = btn.dataset.metric;
        document.querySelectorAll('[data-metric]').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        drawBenchmarkChart();
      });
    });

    // Populate summary table
    const tbody = document.getElementById('bench-tbody');
    if (tbody) {
      tbody.innerHTML = bData.runs
        .map((r) => {
          const bCls = r.difficulty === 'Medium' ? 'b-med' : r.difficulty === 'Hard' ? 'b-hard' : 'b-ext';
          return `<tr>
            <td><strong>${r.track_name}</strong></td>
            <td><span class="badge ${bCls}">${r.difficulty}</span></td>
            <td class="num">${r.half_width}px / ${r.obstacles}</td>
            <td class="num">${r.seed}</td>
            <td class="num">${r.first_win_gen ? 'G' + r.first_win_gen : '--'}</td>
            <td class="num">${r.best_progress_pct.toFixed(1)}%</td>
            <td class="num">${r.best_fitness.toFixed(1)}</td>
            <td class="num">${r.best_lap_sec ? r.best_lap_sec.toFixed(2) + 's' : '--'}</td>
            <td class="num">${r.final_win_rate_pct.toFixed(1)}%</td>
          </tr>`;
        })
        .join('');
    }
    drawBenchmarkChart();
  }

  // ==================== 4. LIVE HTML5 CANVAS WEB DEMO (3 MODES) ====================
  // Faithful lightweight JS implementation of the exact NeuroMario/NeuroRacer algorithm!
  class RNG {
    constructor(seed) { this.s = (seed >>> 0) || 1; }
    next() {
      this.s = (this.s + 0x6d2b79f5) >>> 0;
      let t = this.s;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }
    int(a, b) { return a + Math.floor(this.next() * (b - a + 1)); }
    gauss() {
      let u = 0;
      while (u === 0) u = this.next();
      return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * this.next());
    }
  }

  const LAYERS = [11, 10, 6, 4];
  const RAYS_RAD = [-90, -60, -30, 0, 30, 60, 90].map((d) => (d * Math.PI) / 180);

  class Genome {
    constructor(layers) {
      this.layers = layers.slice();
      this.w = []; this.b = []; this.m = [];
      for (let l = 1; l < layers.length; l++) {
        const i = layers[l - 1], o = layers[l];
        this.w.push(new Float32Array(i * o));
        this.b.push(new Float32Array(o));
        this.m.push(new Uint8Array(i * o));
      }
    }
    static random(layers, rng, density = 0.45) {
      const g = new Genome(layers);
      for (let l = 0; l < g.w.length; l++) {
        const std = 1.6 / Math.sqrt(layers[l] * density);
        for (let i = 0; i < g.w[l].length; i++) {
          g.w[l][i] = rng.gauss() * std;
          g.m[l][i] = rng.next() < density ? 1 : 0;
        }
        for (let i = 0; i < g.b[l].length; i++) g.b[l][i] = rng.gauss() * 0.2;
      }
      g.b[g.b.length - 1][2] += 0.6;
      g.b[g.b.length - 1][3] -= 0.35;
      return g;
    }
    clone() {
      const g = new Genome(this.layers);
      for (let l = 0; l < this.w.length; l++) {
        g.w[l].set(this.w[l]); g.b[l].set(this.b[l]); g.m[l].set(this.m[l]);
      }
      return g;
    }
    makeActs() { return this.layers.map((n) => new Float32Array(n)); }
    forward(inp, acts) {
      acts[0].set(inp);
      for (let l = 0; l < this.w.length; l++) {
        const w = this.w[l], m = this.m[l], b = this.b[l];
        const prev = acts[l], cur = acts[l + 1];
        const nIn = this.layers[l], nOut = this.layers[l + 1];
        for (let o = 0; o < nOut; o++) {
          let s = b[o];
          const base = o * nIn;
          for (let i = 0; i < nIn; i++) if (m[base + i]) s += w[base + i] * prev[i];
          cur[o] = Math.tanh(s);
        }
      }
      return acts[acts.length - 1];
    }
    static crossover(a, b, rng) {
      const g = new Genome(a.layers);
      for (let l = 0; l < a.w.length; l++) {
        const nIn = a.layers[l], nOut = a.layers[l + 1];
        for (let o = 0; o < nOut; o++) {
          const src = rng.next() < 0.5 ? a : b;
          const base = o * nIn;
          for (let i = 0; i < nIn; i++) {
            g.w[l][base + i] = src.w[l][base + i];
            g.m[l][base + i] = src.m[l][base + i];
          }
          g.b[l][o] = src.b[l][o];
        }
      }
      return g;
    }
    mutate(rng, rate, sigma, structRate) {
      for (let l = 0; l < this.w.length; l++) {
        const w = this.w[l], m = this.m[l], b = this.b[l];
        for (let i = 0; i < w.length; i++) {
          if (rng.next() < rate) {
            w[i] = rng.next() < 0.06 ? rng.gauss() : w[i] + rng.gauss() * sigma;
            if (w[i] > 4) w[i] = 4; else if (w[i] < -4) w[i] = -4;
          }
          if (rng.next() < structRate) m[i] ^= 1;
        }
        for (let i = 0; i < b.length; i++) {
          if (rng.next() < rate) {
            b[i] += rng.gauss() * sigma;
            if (b[i] > 3) b[i] = 3; else if (b[i] < -3) b[i] = -3;
          }
        }
      }
    }
  }

  // Track builder matching Python NeuroRacer
  const WW = 720, WH = 480;
  function catmullRom(ctrl, perSeg = 18) {
    const pts = [], n = ctrl.length;
    for (let i = 0; i < n; i++) {
      const p0 = ctrl[(i - 1 + n) % n], p1 = ctrl[i], p2 = ctrl[(i + 1) % n], p3 = ctrl[(i + 2) % n];
      for (let s = 0; s < perSeg; s++) {
        const t = s / perSeg, t2 = t * t, t3 = t2 * t;
        pts.push([
          0.5 * (2 * p1[0] + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3),
          0.5 * (2 * p1[1] + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3),
        ]);
      }
    }
    return pts;
  }

  function makeTrack(tid) {
    const defs = [
      {
        name: 'Track 1: Club Chicane', hw: 32,
        ctrl: [[160,90],[375,78],[590,96],[640,190],[550,255],[445,235],[395,305],[510,368],[435,418],[230,406],[105,358],[95,230]],
        obs: [[0.14, 0.42, 7.5], [0.76, -0.42, 7.5]],
      },
      {
        name: 'Track 2: Alpine Switchbacks', hw: 26,
        ctrl: [[135,82],[365,70],[605,88],[645,172],[518,205],[415,170],[320,220],[425,278],[606,302],[602,404],[398,420],[270,362],[148,410],[80,324],[144,234],[86,154]],
        obs: [[0.10, 0.44, 6.5], [0.37, -0.42, 6.5], [0.62, 0.44, 6.5], [0.84, -0.42, 6.5]],
      },
    ];
    const d = defs[tid % defs.length];
    const raw = catmullRom(d.ctrl, 16);
    // Uniform resample to 140 points
    const N = 140;
    const cum = [0];
    for (let i = 0; i < raw.length; i++) {
      const a = raw[i], b = raw[(i + 1) % raw.length];
      cum.push(cum[i] + Math.hypot(b[0] - a[0], b[1] - a[1]));
    }
    const total = cum[cum.length - 1];
    const center = [];
    for (let k = 0; k < N; k++) {
      const target = (k / N) * total;
      let j = 0;
      while (j < raw.length - 1 && cum[j + 1] < target) j++;
      const frac = (target - cum[j]) / Math.max(1e-6, cum[j + 1] - cum[j]);
      const a = raw[j], b = raw[(j + 1) % raw.length];
      center.push([a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac]);
    }
    const tan = [], norm = [], segLen = [], segAng = [];
    for (let i = 0; i < N; i++) {
      const a = center[i], b = center[(i + 1) % N];
      const dx = b[0] - a[0], dy = b[1] - a[1];
      const l = Math.hypot(dx, dy) || 1;
      segLen.push(l);
      tan.push([dx / l, dy / l]);
      norm.push([-dy / l, dx / l]);
      segAng.push(Math.atan2(dy, dx));
    }
    const obstacles = d.obs.map(([pf, lf, rad]) => {
      const idx = Math.floor(pf * N) % N;
      return [center[idx][0] + norm[idx][0] * lf * d.hw, center[idx][1] + norm[idx][1] * lf * d.hw, rad];
    });
    // 2px SDF grid
    const S = 2, gw = WW / S, gh = WH / S;
    const sdf = new Float32Array(gw * gh);
    for (let gy = 0; gy < gh; gy++) {
      const y = (gy + 0.5) * S;
      for (let gx = 0; gx < gw; gx++) {
        const x = (gx + 0.5) * S;
        let minD2 = 1e12;
        for (let i = 0; i < N; i++) {
          const a = center[i], t = tan[i], l = segLen[i];
          const apx = x - a[0], apy = y - a[1];
          const proj = Math.max(0, Math.min(l, apx * t[0] + apy * t[1]));
          const cx = a[0] + t[0] * proj, cy = a[1] + t[1] * proj;
          const d2 = (x - cx) ** 2 + (y - cy) ** 2;
          if (d2 < minD2) minD2 = d2;
        }
        let sd = d.hw - Math.sqrt(minD2);
        for (const [ox, oy, orad] of obstacles) {
          const od = Math.hypot(x - ox, y - oy) - orad;
          if (od < sd) sd = od;
        }
        sdf[gy * gw + gx] = sd;
      }
    }
    return { name: d.name, hw: d.hw, N, center, tan, norm, segLen, segAng, obstacles, sdf, gw, gh, S };
  }

  function wallDist(tr, x, y) {
    const gx = Math.floor(x / tr.S), gy = Math.floor(y / tr.S);
    if (gx < 0 || gx >= tr.gw || gy < 0 || gy >= tr.gh) return -10;
    return tr.sdf[gy * tr.gw + gx];
  }

  function castRay(tr, x, y, dx, dy, maxD = 180) {
    let t = 0;
    for (let step = 0; step < 26; step++) {
      const rx = x + dx * t, ry = y + dy * t;
      const d = wallDist(tr, rx, ry);
      if (d <= 1) return [t, rx, ry];
      t += d > 2.5 ? d * 0.9 : 2;
      if (t >= maxD) return [maxD, x + dx * maxD, y + dy * maxD];
    }
    return [maxD, x + dx * maxD, y + dy * maxD];
  }

  function wrapAng(a) { return ((a + Math.PI) % (Math.PI * 2) + Math.PI * 2) % (Math.PI * 2) - Math.PI; }

  class Car {
    constructor(tr) { this.tr = tr; this.rays = []; this.reset(); }
    reset() {
      this.x = this.tr.center[0][0]; this.y = this.tr.center[0][1];
      this.angle = this.tr.segAng[0]; this.speed = 0.6; this.angVel = 0;
      this.alive = true; this.won = false; this.frame = 0; this.idle = 0;
      this.cp = 0; this.cpFrac = 0; this.bestProg = 0; this.speedSum = 0;
      this.latOff = 0; this.hdgSin = 0;
      this.updateSensors();
    }
    updateSensors() {
      this.rays = RAYS_RAD.map((rel) => {
        const a = this.angle + rel;
        const [d, hx, hy] = castRay(this.tr, this.x, this.y, Math.cos(a), Math.sin(a), 180);
        return [d / 180, hx, hy];
      });
      const idx = this.cp % this.tr.N;
      const px = this.x - this.tr.center[idx][0], py = this.y - this.tr.center[idx][1];
      const lat = px * this.tr.norm[idx][0] + py * this.tr.norm[idx][1];
      this.latOff = Math.max(-1, Math.min(1, lat / this.tr.hw));
      this.hdgSin = Math.sin(wrapAng(this.angle - this.tr.segAng[idx]));
    }
    observe(out) {
      for (let i = 0; i < 7; i++) out[i] = this.rays[i][0];
      out[7] = this.speed / 4.8; out[8] = this.angVel / 0.068;
      out[9] = this.latOff; out[10] = this.hdgSin;
    }
    step(left, right, gas, brake) {
      if (!this.alive || this.won) return;
      this.frame++;
      if (gas) this.speed += 0.16;
      if (brake) this.speed -= 0.26;
      this.speed = Math.max(0, Math.min(4.8, this.speed * 0.985));
      const steer = (right ? 1 : 0) - (left ? 1 : 0);
      if (steer !== 0 && this.speed > 0.08) {
        const sc = Math.min(1, this.speed / 1.3) * (1.12 - 0.24 * (this.speed / 4.8));
        this.angVel = steer * 0.068 * sc;
        this.angle = wrapAng(this.angle + this.angVel);
        this.speed *= 0.994;
      } else this.angVel *= 0.6;
      this.x += Math.cos(this.angle) * this.speed;
      this.y += Math.sin(this.angle) * this.speed;
      this.speedSum += this.speed;
      if (wallDist(this.tr, this.x, this.y) <= 6) { this.alive = false; this.updateSensors(); return; }
      for (let k = 0; k < 4; k++) {
        const idx = this.cp % this.tr.N;
        const px = this.x - this.tr.center[idx][0], py = this.y - this.tr.center[idx][1];
        const lat = px * this.tr.norm[idx][0] + py * this.tr.norm[idx][1];
        if (Math.abs(lat) > this.tr.hw * 1.55) break;
        const along = (px * this.tr.tan[idx][0] + py * this.tr.tan[idx][1]) / this.tr.segLen[idx];
        if (along >= 1) { this.cp++; if (this.cp >= this.tr.N) break; }
        else { this.cpFrac = Math.max(0, Math.min(1, along)); break; }
      }
      const prog = Math.min(1, (this.cp + this.cpFrac) / this.tr.N);
      if (prog > this.bestProg + 0.0008) { this.bestProg = prog; this.idle = 0; } else this.idle++;
      if (this.cp >= this.tr.N) { this.won = true; this.bestProg = 1; this.finishFrame = this.frame; }
      else if (this.idle > 140 || this.frame > 1800) this.alive = false;
      this.updateSensors();
    }
    fitness() {
      const avgS = this.speedSum / Math.max(1, this.frame);
      return this.bestProg * 1000 + avgS * 16 * Math.min(1, this.bestProg * 2.5) + (this.won ? 900 + Math.max(0, (1800 - this.finishFrame) * 1.2) : 0);
    }
  }

  const demoCanvas = document.getElementById('demo-canvas');
  const brainCanvas = document.getElementById('brain-canvas');
  if (!demoCanvas || !brainCanvas) return;
  const ctx = demoCanvas.getContext('2d');
  const bctx = brainCanvas.getContext('2d');
  const noticeEl = document.getElementById('demo-notice');

  let demoMode = 'evolve'; // 'solo' | 'evolve' | 'race'
  let demoTrackId = 0;
  let demoSpeed = 1;
  let track = makeTrack(0);
  const POP = 40;
  let rng = new RNG(42);
  let gen = 1, bestEver = 0, winsEver = 0, stag = 0, champion = null, champGen = 0;
  let pop = [], acts = [], cars = [], hues = [];
  const obs = new Float32Array(11);
  let humanCar = new Car(track);
  let ghostCar = new Car(track);
  let ghostActs = [];
  const keys = {};
  let noticeTimer = 0;

  function showNotice(msg, color = '#38bdf8') {
    noticeEl.textContent = msg;
    noticeEl.style.borderColor = color;
    noticeEl.classList.remove('hidden');
    noticeTimer = 170;
  }

  function initEvo(tid) {
    track = makeTrack(tid);
    rng = new RNG(42 + tid * 99);
    gen = 1; bestEver = 0; winsEver = 0; stag = 0; champion = null; champGen = 0;
    pop = Array.from({ length: POP }, () => Genome.random(LAYERS, rng));
    acts = pop.map((g) => g.makeActs());
    cars = pop.map(() => new Car(track));
    hues = Array.from({ length: POP }, (_, i) => (i * 137.5) % 360);
    humanCar = new Car(track);
    ghostCar = new Car(track);
    ghostActs = pop[0].makeActs();
  }

  function nextGen() {
    const fits = cars.map((c) => c.fitness());
    const order = fits.map((_, i) => i).sort((a, b) => fits[b] - fits[a]);
    const best = fits[order[0]];
    const wins = cars.filter((c) => c.won).length;
    if (wins > 0 && winsEver === 0) {
      showNotice(`首度完賽突破！（第 ${gen} 代）— 可切換「人機競速」挑戰 AI！`, '#34d399');
    }
    winsEver += wins;
    if (best > bestEver) { bestEver = best; champion = pop[order[0]].clone(); champGen = gen; stag = 0; }
    else stag++;

    const next = [];
    const elites = 3;
    for (let e = 0; e < elites; e++) next.push(pop[order[e]].clone());
    const pool = order.slice(0, Math.round(POP * 0.4));
    const tourney = () => {
      let b = pool[rng.int(0, pool.length - 1)];
      for (let k = 0; k < 2; k++) { const c = pool[rng.int(0, pool.length - 1)]; if (fits[c] > fits[b]) b = c; }
      return pop[b];
    };
    const rate = 0.08 * (1 + Math.min(2, stag * 0.2));
    while (next.length < POP - 2) {
      const a = tourney();
      const child = rng.next() < 0.6 ? Genome.crossover(a, tourney(), rng) : a.clone();
      child.mutate(rng, rate, 0.35, rate * 0.12);
      next.push(child);
    }
    while (next.length < POP) next.push(Genome.random(LAYERS, rng));
    pop = next;
    acts = pop.map((g) => g.makeActs());
    cars.forEach((c) => c.reset());
    gen++;
  }

  function stepEvoTick() {
    let active = 0;
    for (let i = 0; i < POP; i++) {
      const c = cars[i];
      if (!c.alive || c.won) continue;
      c.observe(obs);
      const o = pop[i].forward(obs, acts[i]);
      c.step(o[0] > 0, o[1] > 0, o[2] > 0, o[3] > 0);
      if (c.alive && !c.won) active++;
    }
    if (active === 0) nextGen();
  }

  function drawCar(c, color, alpha = 1, rays = false) {
    if (rays && c.alive) {
      for (const [nd, hx, hy] of c.rays) {
        ctx.strokeStyle = nd < 0.25 ? '#f87171' : nd < 0.55 ? '#fb923c' : '#34d399';
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(c.x, c.y); ctx.lineTo(hx, hy); ctx.stroke();
      }
    }
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.translate(c.x, c.y);
    ctx.rotate(c.angle);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(11, 0); ctx.lineTo(-9, 5); ctx.lineTo(-9, -5); ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function drawTrack() {
    ctx.fillStyle = '#11191a';
    ctx.fillRect(0, 0, WW, WH);
    // Kerb + Asphalt
    ctx.lineJoin = 'round'; ctx.lineCap = 'round';
    ctx.beginPath();
    track.center.forEach((p, i) => (i === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1])));
    ctx.closePath();
    ctx.strokeStyle = '#dc3e3e'; ctx.lineWidth = track.hw * 2 + 7; ctx.stroke();
    ctx.strokeStyle = '#282d38'; ctx.lineWidth = track.hw * 2; ctx.stroke();
    ctx.strokeStyle = '#475569'; ctx.lineWidth = 1; ctx.setLineDash([6, 6]); ctx.stroke(); ctx.setLineDash([]);
    // Start line
    const c0 = track.center[0], n0 = track.norm[0];
    ctx.strokeStyle = '#f8fafc'; ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(c0[0] - n0[0] * track.hw, c0[1] - n0[1] * track.hw);
    ctx.lineTo(c0[0] + n0[0] * track.hw, c0[1] + n0[1] * track.hw);
    ctx.stroke();
    // Obstacles
    for (const [ox, oy, rad] of track.obstacles) {
      ctx.fillStyle = '#ee5c2a'; ctx.beginPath(); ctx.arc(ox, oy, rad, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = '#f8fafc'; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(ox, oy, rad * 0.6, 0, Math.PI * 2); ctx.stroke();
    }
  }

  function drawBrain(genome, gActs) {
    const W = brainCanvas.width, H = brainCanvas.height;
    bctx.clearRect(0, 0, W, H);
    bctx.fillStyle = '#0d121c'; bctx.fillRect(0, 0, W, H);
    const pos = [];
    for (let l = 0; l < genome.layers.length; l++) {
      const cnt = genome.layers[l];
      const lx = 34 + (l / (genome.layers.length - 1)) * (W - 68);
      const pts = [];
      for (let i = 0; i < cnt; i++) {
        pts.push([lx, 24 + (i / Math.max(1, cnt - 1)) * (H - 48)]);
      }
      pos.push(pts);
    }
    for (let l = 0; l < genome.w.length; l++) {
      const nIn = genome.layers[l], nOut = genome.layers[l + 1];
      for (let o = 0; o < nOut; o++) {
        for (let i = 0; i < nIn; i++) {
          const idx = o * nIn + i;
          if (!genome.m[l][idx]) continue;
          const w = genome.w[l][idx];
          bctx.strokeStyle = w > 0 ? 'rgba(251,146,60,0.42)' : 'rgba(56,189,248,0.42)';
          bctx.lineWidth = Math.min(2, Math.abs(w) * 0.8);
          bctx.beginPath();
          bctx.moveTo(pos[l][i][0], pos[l][i][1]);
          bctx.lineTo(pos[l + 1][o][0], pos[l + 1][o][1]);
          bctx.stroke();
        }
      }
    }
    for (let l = 0; l < pos.length; l++) {
      for (let i = 0; i < pos[l].length; i++) {
        const v = gActs[l][i];
        bctx.fillStyle = v > 0.2 ? '#fb923c' : v < -0.2 ? '#38bdf8' : '#263147';
        bctx.beginPath(); bctx.arc(pos[l][i][0], pos[l][i][1], 5, 0, Math.PI * 2); bctx.fill();
        bctx.strokeStyle = '#cbd5e1'; bctx.lineWidth = 1; bctx.stroke();
      }
    }
  }

  function setDemoMode(mode) {
    demoMode = mode;
    document.querySelectorAll('[data-dmode]').forEach((b) => {
      b.classList.remove('active', 'active-green', 'active-gold');
      if (b.dataset.dmode === mode) {
        b.classList.add(mode === 'evolve' ? 'active-green' : mode === 'race' ? 'active-gold' : 'active');
      }
    });
    if (mode === 'solo') {
      humanCar.reset();
      showNotice('【單人試玩】請用 WASD / 方向鍵駕駛，Space 煞車，R 重來', '#38bdf8');
    } else if (mode === 'evolve') {
      showNotice(`【AI 演化模式】第 ${gen} 代 40 台車同步演化中`, '#34d399');
    } else {
      humanCar.reset(); ghostCar.reset();
      if (!champion) {
        // Quick 10-gen warm start so opponent moves nicely!
        for (let k = 0; k < 10; k++) {
          while (cars.some((c) => c.alive && !c.won)) stepEvoTick();
          nextGen();
        }
      }
      ghostActs = (champion || pop[0]).makeActs();
      showNotice(`【人機競速】對手為第 ${champGen || gen} 代 AI 冠軍！用 WASD / 方向鍵開跑`, '#facc15');
    }
  }

  document.querySelectorAll('[data-dmode]').forEach((b) => b.addEventListener('click', () => setDemoMode(b.dataset.dmode)));
  document.querySelectorAll('[data-dtrack]').forEach((b) =>
    b.addEventListener('click', () => {
      demoTrackId = Number(b.dataset.dtrack);
      document.querySelectorAll('[data-dtrack]').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      initEvo(demoTrackId);
      setDemoMode(demoMode);
    })
  );
  document.querySelectorAll('[data-dspeed]').forEach((b) =>
    b.addEventListener('click', () => {
      demoSpeed = Number(b.dataset.dspeed);
      document.querySelectorAll('[data-dspeed]').forEach((x) => x.classList.remove('active-green'));
      b.classList.add('active-green');
    })
  );
  document.getElementById('demo-reset').addEventListener('click', () => {
    if (demoMode === 'evolve') initEvo(demoTrackId);
    setDemoMode(demoMode);
  });

  window.addEventListener('keydown', (e) => {
    if (['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Space'].includes(e.code) && demoMode !== 'evolve') {
      e.preventDefault();
    }
    keys[e.code] = true;
    if (e.code === 'KeyR' && demoMode !== 'evolve') setDemoMode(demoMode);
  });
  window.addEventListener('keyup', (e) => (keys[e.code] = false));

  initEvo(0);
  showNotice('【網頁試玩版】60 Hz 即時神經演化 — 也可點擊上方切換單人試玩 / 人機競速', '#34d399');

  function loop() {
    if (noticeTimer > 0) {
      noticeTimer--;
      if (noticeTimer === 0) noticeEl.classList.add('hidden');
    }
    const left = keys.ArrowLeft || keys.KeyA;
    const right = keys.ArrowRight || keys.KeyD;
    const gas = keys.ArrowUp || keys.KeyW;
    const brake = keys.ArrowDown || keys.KeyS || keys.Space;

    drawTrack();

    if (demoMode === 'solo') {
      humanCar.step(left, right, gas, brake);
      drawCar(humanCar, '#38bdf8', 1, true);
      if (!humanCar.alive) showNotice(`撞車！進度 ${(humanCar.bestProg * 100).toFixed(1)}% — 按 R 重新開始`, '#f87171');
      if (humanCar.won) showNotice(`完賽！圈速 ${(humanCar.finishFrame / 60).toFixed(2)}s — 按 R 再試一次`, '#34d399');
      document.getElementById('st-gen').textContent = 'SOLO';
      document.getElementById('st-prog').textContent = `${(humanCar.bestProg * 100).toFixed(1)}%`;
      document.getElementById('st-best').textContent = `${(humanCar.speed * 42).toFixed(0)} km/h`;
      drawBrain(champion || pop[0], ghostActs);
    } else if (demoMode === 'race') {
      humanCar.step(left, right, gas, brake);
      const g = champion || pop[0];
      if (ghostCar.alive && !ghostCar.won) {
        ghostCar.observe(obs);
        const o = g.forward(obs, ghostActs);
        ghostCar.step(o[0] > 0, o[1] > 0, o[2] > 0, o[3] > 0);
      }
      drawCar(ghostCar, '#facc15', 0.85, true);
      drawCar(humanCar, '#38bdf8', 1, false);
      if (humanCar.won) showNotice(`你贏了！圈速 ${(humanCar.finishFrame / 60).toFixed(2)}s（按 R 再比）`, '#34d399');
      else if (ghostCar.won && !humanCar.won) showNotice(`AI 冠軍衝線（${(ghostCar.finishFrame / 60).toFixed(2)}s）— 按 R 再比`, '#facc15');
      document.getElementById('st-gen').textContent = `G${champGen || gen}`;
      document.getElementById('st-prog').textContent = `${(humanCar.bestProg * 100).toFixed(0)}% vs ${(ghostCar.bestProg * 100).toFixed(0)}%`;
      document.getElementById('st-best').textContent = `${bestEver.toFixed(0)}`;
      drawBrain(g, ghostActs);
    } else {
      if (demoSpeed === 0) {
        while (cars.some((c) => c.alive && !c.won)) stepEvoTick();
        nextGen();
        for (let k = 0; k < 15; k++) stepEvoTick();
      } else {
        for (let k = 0; k < demoSpeed; k++) stepEvoTick();
      }
      let leader = 0, bestS = -1;
      for (let i = 0; i < POP; i++) {
        const s = cars[i].fitness() + (cars[i].alive ? 50 : 0);
        if (s > bestS) { bestS = s; leader = i; }
      }
      for (let i = 0; i < POP; i++) {
        if (i !== leader && cars[i].alive) drawCar(cars[i], `hsl(${hues[i]},78%,58%)`, 0.45, false);
      }
      drawCar(cars[leader], '#facc15', 1, true);
      document.getElementById('st-gen').textContent = `G${gen}`;
      document.getElementById('st-prog').textContent = `${(cars[leader].bestProg * 100).toFixed(1)}%`;
      document.getElementById('st-best').textContent = `${bestEver.toFixed(0)}`;
      drawBrain(pop[leader], acts[leader]);
    }
    requestAnimationFrame(loop);
  }
  requestAnimationFrame(loop);
})();
