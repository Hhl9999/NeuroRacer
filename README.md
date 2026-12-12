# NeuroRacer — 2D 自駕賽車神經演化實驗室

[![Release v0.1](https://img.shields.io/badge/release-v0.1-38bdf8?style=flat-square)](https://github.com/Hhl9999/NeuroRacer/releases/tag/v0.1)
[![Live Demo](https://img.shields.io/badge/GitHub%20Pages-Live%20Demo-34d399?style=flat-square)](https://hhl9999.github.io/NeuroRacer/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-facc15?style=flat-square)](https://www.python.org/)
[![uv](https://img.shields.io/badge/package%20manager-uv-a78bfa?style=flat-square)](https://docs.astral.sh/uv/)

以 `uv` Python + `NumPy` + `pygame-ce` 打造的 **2D 自駕賽車神經演化（Neuroevolution）實驗室**。完整移植 [NeuroMario](https://github.com/vahmoh/NeuroMario) 的神經演化演算法架構（含**逐連線開關遮罩的權重＋拓撲共同演化**），並結合三大獨立互動介面、全程繁體中文即時狀態提醒、高難度路障賽道與 23 欄實驗數據自動匯出。

> **線上互動展示頁（含瀏覽器即時試玩 Demo ＋ 實驗數據互動圖表）**：  
> 👉 **https://hhl9999.github.io/NeuroRacer/**

---

## 三大互動介面與實機截圖

開啟程式即進入**主選單大廳**，可自由選擇 4 條遞進難度賽道並隨時於頂部分頁切換三個模式，每個關鍵動作皆有即時中文狀態提醒與可點擊結算按鈕：

![主選單大廳](docs/screenshots/lobby.png)

| 頁面 | 實機畫面 | 核心體驗與即時提醒 |
|---|---|---|
| **1. 單人試玩**<br>(`Solo Play`) | ![單人試玩](docs/screenshots/solo.png) | • `WASD`／方向鍵駕駛，`Space` 煞車<br>• `3→2→1→GO!` 起跑倒數與 `25% / 50% / 75%` 進度提醒<br>• 右側顯示 AI 同款 7 方向雷射距離條與個人最佳圈速（PB）<br>• 撞車或完賽皆跳出結算卡與「重新開始 / 回到大廳」按鈕 |
| **2. AI 演化實驗室**<br>(`AI Evolution`) | ![AI 演化](docs/screenshots/evolve.png) | • 60 台賽車同步演化，即時呈現神經網路拓撲與適應度曲線<br>• 換代、停滯突變加速、首度完賽與刷新圈速皆跳出提醒並自動存檔冠軍<br>• 支援 `1x`–`MAX` 倍速、點擊族群柱狀圖鎖定檢視個體大腦、一鍵匯出 CSV |
| **3. 人機同場競速**<br>(`Human vs AI`) | ![人機競速](docs/screenshots/race.png) | • 與最強演化 AI 冠軍同場起跑，右側同步窺看 AI 大腦決策<br>• 內建「快速訓練 AI（+20 代）」按鈕立即產出強勁對手<br>• 賽中即時播報超車／落後／出局，撞車或賽後可直接點擊按鈕重賽或回大廳 |

### 操作方式與快捷鍵

**主選單大廳**

| 操作 | 功能 |
|---|---|
| `1` / `2` / `3` 或點擊卡片 | 進入 單人試玩 / AI 演化實驗室 / 人機同場競速 |
| 點擊賽道按鈕 | 選擇賽道（已選 Track 4 時再點一次會生成新的隨機賽道） |
| `Esc` | 關閉程式 |

**所有模式頁面共通**

| 操作 | 功能 |
|---|---|
| 頂部分頁 `大廳`、`1.單人試玩`、`2.AI演化`、`3.人機競速` | 隨時切換頁面（點擊左上角標誌也可回大廳） |
| `1` / `2` / `3` / `4` 或頂部賽道按鈕 | 切換賽道（在 Track 4 再按 `4` 會生成新的隨機賽道） |
| `R` | 單人試玩：重新起跑 ｜ AI 演化：以新種子重置族群 ｜ 人機競速：重新比賽 |
| `V` | 開關雷射感測線顯示 |
| `Esc` | 回到大廳 |

**單人試玩／人機同場競速（駕駛）**

| 操作 | 功能 |
|---|---|
| `W` / `↑` | 油門 |
| `S` / `↓` / `Space` | 煞車 |
| `A` / `←`、`D` / `→` | 左轉、右轉 |
| 結算卡按鈕 | 單人試玩：`重新開始 (R)`、`回到大廳 (Esc)` ｜ 人機競速：`再比一場 (R)` 或 `立即重賽 (R)`、`回到大廳 (Esc)` |
| `快速訓練AI(+20代)` 按鈕（僅人機競速） | 背景快速演化 20 代，產生更強的 AI 對手 |

**AI 演化實驗室**

| 操作 | 功能 |
|---|---|
| `Space` 或 `暫停／繼續` 按鈕 | 暫停 / 繼續演化 |
| `N` 或 `下一代` 按鈕 | 直接跑完這一代並進入下一代 |
| `[` / `-`、`]` / `=` 或倍速按鈕 | 切換模擬倍速（`1x`、`5x`、`20x`、`MAX`） |
| 點擊底部族群柱狀圖 | 鎖定觀察任一台賽車的神經網路與感測狀態（滑鼠移到神經元上可看即時數值） |
| 右鍵 或 `F` | 取消鎖定，回到自動追蹤領先者 |
| `E` 或 `匯出CSV` 按鈕 | 匯出目前演化紀錄至 `data/track{賽道}_seed{種子}_g{代數}.csv`（另附 `_summary.json`） |
| `S` / `L` 或 `存檔` / `載入` 按鈕 | 儲存 / 載入目前賽道的冠軍模型（`champions/track_{賽道}_champion.json`） |

---

## 演算法架構

| 演算法元件 | 實作內容 | 程式位置 |
|---|---|---|
| 隨機數引擎 | 固定種子 Mulberry32 + Box-Muller 高斯分佈（同種子重跑結果完全相同） | [`core.py: RNG`](src/neuroracer/core.py) |
| 基因組結構 | 前饋網路 `11-12-8-4`（共 260 條連線）+ **逐連線開關遮罩 `m`**，初始約 45% 連線開啟 | `core.py: Genome` |
| 活化函數 | `tanh` | `Genome.forward` |
| 交配機制 | **神經元級交配**（每個神經元繼承整排輸入權重、遮罩與偏置） | `Genome.crossover` |
| 突變機制 | 權重高斯微調（σ = 0.35，6% 機率整個重設）+ 偏置微調 + **連線開關翻轉**（機率為突變率 × 0.12） | `Genome.mutate` |
| 族群篩選 | 同步評估整個族群（預設 60 隻）→ 排名 → 保留前 8% 菁英 | [`evolution.py: Evolution`](src/neuroracer/evolution.py) |
| 繁殖與多樣性 | 前 40% 錦標賽選擇 ($k=3$)、60% 交配 / 40% 複製、4% 隨機新移民 | `Evolution.next_generation` |
| 自適應突變 | 每停滯一代突變率提高 20%，最高為基礎值的 3 倍（基礎突變率預設 0.08） | `Evolution.mutation_rate` |

### 感測器、控制與適應度設計

1. **遊戲 → 神經網路（11 個輸入）**：
   - **7 道雷射測距感測器**：相對於車頭 `-90°、-60°、-30°、0°、+30°、+60°、+90°` 的距離（透過 2D 距離場 SDF 球體追蹤，可同時偵測賽道護欄與路面路障）。
   - **4 個車輛本體輸入**：目前速度（`SPD`）、轉向角速度（`ANG`）、賽道中心線偏移量（`OFF`）、車頭與賽道切線夾角（`HDG`）。
2. **神經網路 → 遊戲（4 個輸出）**：
   - `LEFT`、`RIGHT`、`GAS`、`BRK` 對應虛擬手把按鍵（神經元輸出 $> 0$ 觸發）。
3. **適應度函數（Fitness）**：
   - 依序通過賽道檢查點的連續進度（滿圈 1000 分）＋ 推進速度獎勵 ＋ **完賽圈速加成**（越快跑完一圈得分越高）。

---

## 四條遞進難度賽道與 50 代基準數據

透過 `uv run neuroracer --benchmark --tracks 1,2,3 --seeds 1,2,3 --gens 50` 實測（共 450 代、27,000 次車輛評估），完整數據收錄於 [`data/benchmark/all_runs.csv`](data/benchmark/all_runs.csv)：

| 賽道 | 難度 | 路寬（半寬） | 路面路障數 | 50 代實測表現（3 組種子） |
|---|---|---:|---:|---|
| `Track 1: Club Chicane` | Medium | `35 px` | 2 | 第 **15–19 代**首度完賽（最快圈速 `7.43–9.12s`，最終完賽率 `8.3–11.7%`） |
| `Track 2: Alpine Switchbacks` | Hard | `29 px` | 4 | 演化至 **`83.4–83.6%`** 出現典型停滯平台，適合研究長期突變突破 |
| `Track 3: Monaco Gauntlet` | Extreme | `25 px` | 6 | 50 代推進至 **`23.6–43.3%`**，種子間分佈差異顯著，適合超參數比較實驗 |
| `Track 4: Hard Procedural` | Hard | `28 px` | 5 | 依種子隨機生成多彎窄道與 5 座錯位路障，適合泛化能力測試 |

---

## 快速安裝與使用（uv Python）

請先安裝 [uv](https://docs.astral.sh/uv/)，接著執行：

```bash
git clone https://github.com/Hhl9999/NeuroRacer.git
cd NeuroRacer

# 1. 啟動三介面桌面版（預設進入主選單大廳）
uv run neuroracer

# 可直接指定開啟特定頁面或先預訓練 N 代
uv run neuroracer --mode evolve --track 1 --warmup 15
uv run neuroracer --mode solo --track 2
uv run neuroracer --mode race --track 1

# 2. 純終端機高速訓練並匯出 23 欄 CSV + JSON 實驗數據
uv run neuroracer --headless --track 2 --gens 80 --seed 42 \
  --export data/track2_seed42.csv \
  --save champions/track_2_champion.json

# 3. 多賽道 × 多種子批次基準實驗（自動產出總表 all_runs.csv 與 summary.json）
uv run neuroracer --benchmark --tracks 1,2,3 --seeds 1,2,3 --gens 60 --out data/exp1

# 4. 多圈耐久模式（例如需連續跑完 2 圈）
uv run neuroracer --headless --track 1 --laps 2 --gens 60 --export data/track1_2laps.csv
```

### 匯出數據欄位（23 欄 CSV）

每次點擊介面 **`匯出CSV`**（或按 `E`）或透過 CLI `--export` / `--benchmark`，皆會產出標準 CSV 欄位，可直接以 Excel、pandas 或 matplotlib 繪圖分析：

```text
gen, best_fitness, median_fitness, avg_fitness, std_fitness, min_fitness,
best_progress_pct, avg_progress_pct, wins, win_rate_pct, best_lap_sec, avg_lap_sec,
best_avg_speed, pop_avg_speed, avg_survival_frames, max_survival_frames,
mutation_rate, stagnation, best_active_synapses, avg_active_synapses,
synapse_density_pct, best_origin, elapsed_sec
```

---

## 專案結構

```text
NeuroRacer/
├── pyproject.toml               # uv 專案設定與 neuroracer CLI 入口
├── README.md                    # 完整專案文件
├── src/neuroracer/
│   ├── core.py                  # Mulberry32 RNG + 連線遮罩前饋網路 Genome
│   ├── evolution.py             # NeuroMario 族群演化迴圈 + 23 欄 CSV/JSON 匯出
│   ├── track.py                 # 4 條賽道（Catmull-Rom 樣條 + 2D 距離場 SDF 與路障）
│   ├── game.py                  # 2D 賽車物理、7 道雷射感測器、檢查點與適應度
│   ├── ui.py                    # Pygame 三介面儀表板、中文狀態提醒與結算卡
│   └── main.py                  # CLI 入口（GUI / Headless / Benchmark）
├── docs/                        # GitHub Pages 展示官網（互動圖表 + HTML5 試玩 Demo）
│   ├── index.html
│   ├── style.css
│   ├── app.js
│   ├── benchmark_data.js
│   ├── data/all_runs.csv
│   └── screenshots/             # 四大介面實機截圖
├── data/benchmark/              # 3 賽道 × 3 種子 × 50 代基準數據集
└── tests/
    └── test_neuroevolution.py   # 核心演算法、匯出與三介面渲染自動化測試
```

## 執行自動化測試

```bash
uv run python tests/test_neuroevolution.py
```

---

## 致謝

本專案之神經演化核心演算法架構（含逐連線開關遮罩、神經元級交配與停滯自適應突變）致敬並移植自 [vahmoh/NeuroMario](https://github.com/vahmoh/NeuroMario)。
