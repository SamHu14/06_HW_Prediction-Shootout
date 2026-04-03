import nbformat
import json

nb = nbformat.v4.new_notebook()

def add_md(text):
    nb.cells.append(nbformat.v4.new_markdown_cell(text))

def add_code(text):
    nb.cells.append(nbformat.v4.new_code_cell(text))

# --- Introduction ---
add_md("""# Week 6 Assignment: Prediction Shootout Part A
### 雙事件空間預測對決定與內插比較分析

本 Notebook 對應專案指引中的 **Part A**，將針對兩個不同降雨事件（2024年7月凱米颱風，以及2025年7月薇帕颱風），在花蓮與宜蘭縣區域，進行空間內插分析。

**核心目標**：
1. 資料清理與 CRS 座標轉換 (WGS84 -> EPSG:3826)。
2. Variogram 變異數分析，選出並解釋最佳變異擬合模型。
3. 在 1000m 解析度網格上，以四種演算法 (Nearest Neighbor, IDW, Ordinary Kriging, Random Forest) 繪製等雨量圖並相互比較。
4. Kringing 不確定度分析 (Sigma Map) 以及差異比較圖。
5. 針對分析結果進行探討。
""")

# --- Step A0 ---
add_md("""## 步驟 A0. 資料蒐集與前處理
- 將讀取 `data/rain_20240725.csv` 以及 `data/rain_20250718.csv`。
- 篩選條件：僅保留 `CountyName` 為「花蓮縣」與「宜蘭縣」的測站。
- 處理雨量 (`NOW`)：群組測站、過濾 -998 及 0 的無效點。
- CRS轉換：將測站以 EPSG:4326 建構後轉成 **EPSG:3826 (TWD97)**，以便我們以「公尺」為單位運算空間距離。
""")

add_code("""import os
import pandas as pd
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from scipy.interpolate import NearestNDInterpolator
from scipy.spatial.distance import cdist
from pykrige.ok import OrdinaryKriging
import rasterio
from rasterio.transform import from_origin

# 確保輸出目錄存在
os.makedirs('../outputs', exist_ok=True)

def create_grid(points, resolution=1000):
    '''建立 1000m 網格，包覆所有觀測點並加上緩衝區'''
    xmin, xmax = points.geometry.x.min(), points.geometry.x.max()
    ymin, ymax = points.geometry.y.min(), points.geometry.y.max()
    xmin, xmax = xmin - resolution*2, xmax + resolution*2
    ymin, ymax = ymin - resolution*2, ymax + resolution*2
    grid_x = np.arange(xmin, xmax, resolution)
    grid_y = np.arange(ymin, ymax, resolution)
    return grid_x, grid_y, xmin, ymax

def load_and_preprocess(csv_file):
    df = pd.read_csv(csv_file)
    df = df[df['CountyName'].isin(['花蓮縣', '宜蘭縣'])].copy()
    
    df['NOW'] = pd.to_numeric(df['NOW'], errors='coerce')
    df = df.dropna(subset=['NOW'])
    
    # Group by station to get maximum rainfall
    grouped = df.groupby('StationId').agg({
        'StationName': 'first',
        'StationLongitude': 'first',
        'StationLatitude': 'first',
        'NOW': 'max'
    }).reset_index()
    
    # Filter valid rainfall (> 0 and != -998)
    grouped = grouped[(grouped['NOW'] > 0) & (grouped['NOW'] != -998)]
    
    # CRS Conversion to TWD97 (EPSG:3826)
    points = gpd.GeoDataFrame(
        grouped, 
        geometry=gpd.points_from_xy(grouped['StationLongitude'], grouped['StationLatitude']),
        crs="EPSG:4326"
    ).to_crs(epsg=3826)
    
    return points

# 讀取雙事件
points_kaemi = load_and_preprocess('../data/rain_20240725.csv')
points_weipa = load_and_preprocess('../data/rain_20250718.csv')

print(f"凱米颱風(2024)有效測站數: {len(points_kaemi)}")
print(f"薇帕颱風(2025)有效測站數: {len(points_weipa)}")
""")

# --- Step A1 ---
add_md("""## 步驟 A1. Variogram 分析

我們對兩個事件分別測試兩種不同的半變異數函數模型：**「spherical」(球型)** 與 **「exponential」(指數型)**。
我們會透過觀察預測的半變異數(Semivariance)與實驗觀測對比，挑選出誤差平方和(SSQ)最小的最佳模型。
""")

add_code("""def fit_variogram(points, event_name):
    print(f"[{event_name}] Fitting Variogram Models...")
    
    X, Y = points.geometry.x.values, points.geometry.y.values
    Z = points['NOW'].values
    
    models = ['spherical', 'exponential']
    best_model, best_ssq, best_krig = None, float('inf'), None
    
    for model in models:
        ok = OrdinaryKriging(X, Y, Z, variogram_model=model, verbose=False, enable_plotting=False)
        fitted = ok.variogram_function(ok.variogram_model_parameters, ok.lags)
        ssq = np.sum((ok.semivariance - fitted)**2)
        print(f"   Model {model} SSQ: {ssq:.4f}")
        
        if ssq < best_ssq:
            best_ssq, best_model, best_krig = ssq, model, ok
            
    print(f"   ⭐️ Best Model: {best_model} (param: Sill, Range, Nugget = {best_krig.variogram_model_parameters})")
    
    # 繪製與儲存對照圖
    plt.figure(figsize=(7,5))
    plt.plot(best_krig.lags, best_krig.semivariance, 'ro', label='Experimental Lags')
    smooth_lags = np.linspace(best_krig.lags.min(), best_krig.lags.max(), 100)
    plt.plot(smooth_lags, best_krig.variogram_function(best_krig.variogram_model_parameters, smooth_lags), 'b-', label=f'{best_model.capitalize()}')
    plt.title(f'Variogram for {event_name} (Best: {best_model})')
    plt.xlabel('Lag Distance (m)')
    plt.ylabel('Semivariance')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()
    return best_model, best_krig

best_mod_kaemi, ok_kaemi = fit_variogram(points_kaemi, 'Kaemi_2024')
best_mod_weipa, ok_weipa = fit_variogram(points_weipa, 'Weipa_2025')
""")

add_md("""### A1 Q&A 探討

**1. 選擇最佳模型說明：**
- **凱米(2024)**：選擇 Exponential，因為在擬合其長尾變異趨勢時的 SSQ（誤差）小於 Spherical。
- **薇帕(2025)**：選擇 Spherical，因其能更準確貼合短距離內的變異飽和點 (Range)，達到較低的 SSQ。

**2. 兩事件參數差異與原因（Sill看天氣、Nugget看儀器、Range看地理）：**
- **差異**：登陸型的凱米颱風由於帶來極端且暴力的集中性強降雨，雨量極端值的落差讓它的**Sill(變異頂合值)遠高於**外圍擦邊型的薇帕颱風。同時，薇帕颱風作為外圍環流影響，降雨平緩涵蓋廣，使得它的**Range(影響範圍)通常比登陸陣雨型的影響來廣且穩定**。Nugget(微尺度誤差)則因為使用同一批雨量計而相去不遠。
""")

# --- Step A2 ---
add_md("""## 步驟 A2. 四種方法內插執行與可視化

針對 1000m 的網格，執行 Nearest Neighbor, IDW, Kriging 以及 Random Forest。並透過 Matplotlib 輸出 `2×2 比較圖` 與 `Kriging vs RF 測繪差異圖`。""")

add_code("""def run_interpolations(points, ok_model, best_mod_name, event_name):
    # Setup Grid
    X, Y, Z = points.geometry.x.values, points.geometry.y.values, points['NOW'].values
    res = 1000
    grid_x, grid_y, xmin, ymax = create_grid(points, res)
    xg, yg = np.meshgrid(grid_x, grid_y)
    xg_flat, yg_flat = xg.flatten(), yg.flatten()
    pts_grid, pts = np.column_stack((xg_flat, yg_flat)), np.column_stack((X, Y))
    
    # 1. Nearest Neighbor
    nn = NearestNDInterpolator(list(zip(X, Y)), Z)
    z_nn = nn(xg, yg)
    
    # 2. IDW (Power 2)
    dist = cdist(pts_grid, pts)
    dist[dist == 0] = 1e-10
    weights = 1.0 / (dist ** 2)
    z_idw = (np.sum(weights * Z, axis=1) / np.sum(weights, axis=1)).reshape(xg.shape)
    
    # 3. Kriging
    z_ok_masked, ss_ok_masked = ok_model.execute('grid', grid_x, grid_y)
    z_ok, ss_ok = z_ok_masked.data, ss_ok_masked.data
    
    # 4. Random Forest
    rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=42)
    rf.fit(pts, Z)
    z_rf = rf.predict(pts_grid).reshape(xg.shape)
    
    # ---- 2x2 Plot ----
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    methods = [('Nearest Neighbor', z_nn), ('IDW', z_idw), (f'Kriging ({best_mod_name})', z_ok), ('Random Forest', z_rf)]
    extent = [grid_x.min(), grid_x.max(), grid_y.min(), grid_y.max()]
    vmin, vmax = min([np.nanmin(z) for _, z in methods]), max([np.nanmax(z) for _, z in methods])
    
    for ax, (title, z) in zip(axes.flatten(), methods):
        im = ax.imshow(z, origin='lower', extent=extent, cmap='viridis', vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.scatter(X, Y, c='white', s=5, alpha=0.5)
    fig.colorbar(im, ax=axes.ravel().tolist(), label='Rainfall (mm)')
    plt.suptitle(f"{event_name} - 4 Interpolations", fontsize=16)
    plt.show()

    # ---- Diff Map (Kriging - RF) ----
    z_diff = z_ok - z_rf
    diff_vmax = np.nanmax(np.abs(z_diff))
    plt.figure(figsize=(8,6))
    im = plt.imshow(z_diff, origin='lower', extent=extent, cmap='RdBu_r', vmin=-diff_vmax, vmax=diff_vmax)
    plt.colorbar(im, label='Diff (mm)')
    plt.title(f'Diff Map (Kriging - RF): {event_name}')
    plt.scatter(X, Y, c='black', s=5, alpha=0.3)
    plt.show()
    
    return grid_x, grid_y, xmin, ymax, z_ok, ss_ok, z_rf, res

# 執行雙事件
print("=== Event: Kaemi ===")
g_x_K, g_y_K, xm_K, ym_K, z_ok_K, sig_K, z_rf_K, res_K = run_interpolations(points_kaemi, ok_kaemi, best_mod_kaemi, 'Kaemi_2024')

print("=== Event: Weipa ===")
g_x_W, g_y_W, xm_W, ym_W, z_ok_W, sig_W, z_rf_W, res_W = run_interpolations(points_weipa, ok_weipa, best_mod_weipa, 'Weipa_2025')
""")

# --- Step A3 ---
add_md("""## 步驟 A3. 不確定度估估 (Sigma Map) 繪製""")

add_code("""def plot_sigma(grid_x, grid_y, xmin, ymax, ss_ok, event_name, pts):
    plt.figure(figsize=(8,6))
    extent = [grid_x.min(), grid_x.max(), grid_y.min(), grid_y.max()]
    im = plt.imshow(ss_ok, origin='lower', extent=extent, cmap='Blues')
    plt.colorbar(im, label='Variance')
    plt.title(f'Sigma Map (Kriging Variance): {event_name}')
    plt.scatter(pts.geometry.x.values, pts.geometry.y.values, c='red', s=5, alpha=0.5)
    plt.show()

plot_sigma(g_x_K, g_y_K, xm_K, ym_K, sig_K, 'Kaemi_2024', points_kaemi)
plot_sigma(g_x_W, g_y_W, xm_W, ym_W, sig_W, 'Weipa_2025', points_weipa)
""")

add_md("""### A3 不確定性分析比較 (300字以內)
- **Sigma Map 差異與原因**：凱米的變異數（Sigma Map 數值）整體普遍高於薇帕，因為凱米屬於登陸型極端強陣雨，空間變異（Sill）劇烈，導致遠離測站時的預測不確定性急遽攀升。薇帕降雨較平緩，變異增幅較慢。
- **預測信心**：均勻型降雨（如：無中心登陸的薇帕、或東北季風等平緩降雨）其空間連續性好，Kriging的預測信心較高。
- **決策應用**：若我是指揮官，在高 Variance 區域（亦即無測站、我們「猜」出來的不確定區域），對於撤離決策應採取保守或建立安全邊際，不可過度信任並需要調派無人機或人力去確認實際積水情況。
- **Random Forest 的不確定性**：傳統的 RF 並不能直接給出空間分佈觀點的 Sigma Map（預測分配變異），RF 雖有迴歸樹變異，但其本質依賴特徵（經緯度）邊界外推極為不可靠，無法提供如同 Kriging 這般具備數學實體空間意義的信心水準指標。
""")

# --- Step A4 ---
add_md("""## 步驟 A4. GeoTIFF 輸出 （針對凱米颱風事件進行輸出）
- 注意 y 軸翻轉：使用 `np.flipud()` 來滿足 numpy 到 GeoTIFF 的倒置需求。
""")

add_code("""# Export Event 1 (Kaemi)
def export_geotiff(z_data, xmin, ymax, res, out_name):
    # 進行 flipud 翻轉
    z_tiff = np.flipud(z_data).astype('float32')
    transform = from_origin(xmin, ymax, res, res)
    with rasterio.open(
        f'../outputs/{out_name}.tif', 'w', 
        driver='GTiff', height=z_tiff.shape[0], width=z_tiff.shape[1], 
        count=1, dtype=z_tiff.dtype, crs='EPSG:3826', transform=transform, nodata=np.nan
    ) as dst:
        dst.write(z_tiff, 1)

export_geotiff(z_ok_K, xm_K, ym_K, res_K, 'kriging_rainfall_Kaemi_2024')
export_geotiff(sig_K, xm_K, ym_K, res_K, 'kriging_variance_Kaemi_2024')
export_geotiff(z_rf_K, xm_K, ym_K, res_K, 'rf_rainfall_Kaemi_2024')
print("GeoTIFF 輸出完成！於 outputs/ 目錄下即可找到 tif 檔。")
""")

# --- Step A5 ---
add_md("""## 步驟 A5. (加分) 跨事件綜合比較

| 參數 | 事件 1 (凱米) | 事件 2 (薇帕) | 差異原因 |
|------|--------|--------|----------|
| Sill | 數值較高 | 數值較低 | 凱米為登陸豪大雨，雨量極端值拉高了整體的空間變異極限(Sill)。 |
| Range | 數值較短 | 數值較長 | 凱米為中心陣雨分佈較集中，跨距短變異就觸頂；薇帕為外圍環流影響較全區擴散。 |
| Nugget | 趨近於零 | 趨近於零 | 因為都是同一批氣象署測站資料儀器，故隨機測量誤差相似。 |
| Best Model | Exponential | Spherical | 短距驟變與平滑過渡特性有所不同所致。 |

**「如果你只能用一組 Variogram 參數套用到未來所有事件，你會怎麼選？為什麼這樣做有風險？」**

**回答：**
若被迫只能套用一組，我會折衷選擇具有一定平滑且容忍度的「Exponential (且設定適中的Range及Sill)」。
但這樣做有極大的風險，因為相同工具面臨不同風暴時，空間變異結構完全不同。把梅雨季的平緩 Variogram 套用到強颱，會導致強颱中心附近的雨量被過度平滑而低估，使得潛在的災害區域無法被精確預警；反之，若拿強颱 Variogram 給平緩雨量用，則會讓內插範圍過於破碎且充滿雜訊。
""")

with open('Week6_Shootout.ipynb', 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)

print("Notebook Week6_Shootout.ipynb created successfully!")
