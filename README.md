# 空間分析專案：降雨空間預測對決 (Prediction Shootout)

## 專案概述 

本專案對應「Week 6: 空間預測對決」作業，是一個專業的空間分析工作環境。專案的核心概念是從中央氣象署的雨量資料中抽取不同特徵的降雨事件（以 2024年登陸強颱「凱米」以及 2025年外圍環流「薇帕」為例），建立 1000m 的網格，探討並比較多種測值網格化（空間內插）的方法與變異數模型，藉此探討何種演算法在面對降雨極端值與平緩值的表現最佳。本專案採用標準化的目錄結構，確保資料管理、腳本開發和 GeoTIFF 重製輸出的組織性。

## 核心空間分析方法

本專案主要使用了以下空間資訊與地質統計的分析技巧：
1. **座標轉換與前處理**：以 `geopandas` 將地理座標 WGS84 (EPSG:4326) 轉換至 TWD97 (EPSG:3826) 二度分帶平面座標，以利精確的距離與半變異運算。
2. **變異數分析 (Variogram)**：對各事件測試 Spherical (球型) 與 Exponential (指數型) 空間半變異模型，透過最小誤差平方和 (SSQ) 自動決定適用該降雨特性的最佳理論模型。
3. **基礎內插法**：
   - **Nearest Neighbor (最近鄰)**：運用 Voronoi 分配，將網格雨量預測為距離最近測站的值。
   - **Inverse Distance Weighting, IDW (反距離權重)**：將周邊測站雨勢按距離平方的倒數作為權重進行預測。
4. **進階預測演算法**：
   - **Ordinary Kriging (普通克利金)**：奠基於 Variogram 的統計平滑地質演算法，是能同時產出 **Sigma Map (不確定性/空間變異圖)** 衡量預測信心的地質統計方法。
   - **Random Forest (隨機森林)**：運用機器學習方法直接以座標 (X, Y) 為特徵預測雨量分佈，並與 Kriging 產生差異圖 (`Diff Map`) 比較彼此演算邏輯的歧異區塊。

---

## AI 診斷日誌 (Debugging & Collaboration Log)

這份日誌記錄了開發過程中，使用者（提問與概念除錯）與 AI 之間的互動排除歷程：

**【除錯實錄 1：釐清指引圖表產出目的】**
- **User 提問概念**：針對 AI 提議的預期產出，對於 `compare` 及 `diff` 兩種圖有何不同？是否符合專案指引？
- **AI 的解法與解釋**：
  - `compare` 圖表對應指引 A2.2：產出一張 `2x2` 的四種內插結果（NN、IDW、Kriging、RF）併排圖，用來巨觀四個模型預測的邊界與平滑特性。
  - `diff` 圖表對應指引 A2.3：是一張數值相減熱度圖 (`Kriging - RF` 使用 `RdBu_r` colormap)，幫助肉眼鎖定地質統計與機器學習因演算法特性，在缺乏測站區所造成的預測兩極化區域。

**【除錯實錄 2：執行環境的相依性】**
- **User 提問概念**：直接要求 AI 下載套件測試執行失敗。並指派：「整個專案需在 `geospatial` 這個環境上執行」。
- **AI 的解法**：放棄系統預設執行的 Python 指令，將指令修改為 `conda run -n geospatial python run_partA.py`，順利在該環境中執行腳本並透過 `pykrige` 和 `rasterio` 生成圖表。

**【除錯實錄 3：Jupyter Notebook 相對路徑報錯】**
- **User 提問概念**：抓出 AI 在搬移產出檔案（將轉化後的 `Week6_Shootout.ipynb` 統整放進 `script` 資料夾）時的盲點—忘記同步修改 Notebook 內的相對路徑，會導致 Notebook 讀取不到 `data` 資料夾。
- **AI 的解法**：不直接破壞檔案，而是寫了一個極短的 Python 腳本即時讀取 Notebook (JSON結構)，利用字串替換將 `"data/"` 改為 `"../data/"` 且將 `"outputs/"` 改為 `"../outputs/"`，快速將執行路徑修復完畢，排除了未來操作者的報錯風險。

---

## 專案架構

```text
6_HW/
├── data/           # 原始資料存放目錄
├── outputs/        # 分析圖表與 GeoTIFF 輸出目錄
├── script/         # 分析腳本 (包含 run_partA.py 與 Week6_Shootout.ipynb)
├── .env           # API 金鑰配置檔案
├── .gitignore     # Git 忽略檔案配置
└── README.md      # 專案說明文件
```

### 目錄說明

#### `/data` - 原始資料目錄
- 存放所有原始歷史雨量空間資料檔案 (.csv)
- 注意：`.tif` 等生成檔案已被設定為不上傳至 Git

#### `/outputs` - 分析結果目錄
- 存放所有內插分析的對照圖、差異圖以及 Sigma 圖
- Kriging 與 RF 計算出來的結果將輸出為 GeoTIFF
- 所有圖表檔案都會上傳至 Git 進行版本控制

#### `/script` - 腳本目錄
- **`run_partA.py`**: 所有演算法與轉檔出圖的純 Python 封裝腳本。
- **`Week6_Shootout.ipynb`**: 包含專章邏輯解讀、Markdown 教學以及 Variogram/不確定性深入探討考題的 Jupyter Notebook 本體。

## 環境設定

### Conda 環境
本專案依賴 `pykrige`, `rasterio`, `geopandas` 等套件，必須在 `geospatial` 環境中執行：

```bash
# 啟動 geospatial 環境
conda activate geospatial

# 開啟腳本進行測試
cd script
python run_partA.py
```

## 套件依賴

### 核心空間分析套件
- `geopandas`: 座標轉換與空間濾除處理
- `rasterio`: GeoTIFF 柵格資料封裝與輸出
- `pykrige`: Kriging 空間內插模型與 Variogram 繪製分析
- `scikit-learn`: Random Forest 隨機森林建立

### 視覺化套件
- `matplotlib`: 大量依賴以進行網格成像 (imshow)、散佈圖 (scatter) 以及對照子圖。

---
## 版本控制與授權

本專案使用 Git 進行版本控制，主要排除 `.env` 檔案以及大型 `.tif`。
本專案僅供學術研究使用，請遵守相關資料使用授權條款。
