import os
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

def create_grid(points, resolution=1000):
    xmin, xmax = points.geometry.x.min(), points.geometry.x.max()
    ymin, ymax = points.geometry.y.min(), points.geometry.y.max()
    # Add minimal buffer
    xmin, xmax = xmin - resolution*2, xmax + resolution*2
    ymin, ymax = ymin - resolution*2, ymax + resolution*2
    grid_x = np.arange(xmin, xmax, resolution)
    grid_y = np.arange(ymin, ymax, resolution)
    return grid_x, grid_y, xmin, ymax

def process_event(csv_file, event_name, export_geotiff=False):
    print(f"\n[{event_name}] Processing Data...")
    
    # 1. Read Data and Preprocess
    df = pd.read_csv(csv_file)
    df = df[df['CountyName'].isin(['花蓮縣', '宜蘭縣'])].copy()
    
    df['NOW'] = pd.to_numeric(df['NOW'], errors='coerce')
    df = df.dropna(subset=['NOW'])
    
    # Group by station to get maximum rainfall (event total)
    grouped = df.groupby('StationId').agg({
        'StationName': 'first',
        'StationLongitude': 'first',
        'StationLatitude': 'first',
        'NOW': 'max'
    }).reset_index()
    
    # Filter valid rainfall
    grouped = grouped[(grouped['NOW'] > 0) & (grouped['NOW'] != -998)]
    
    print(f"[{event_name}] Valid stations count: {len(grouped)}")
    
    # CRS Conversion to TWD97 (EPSG:3826)
    points = gpd.GeoDataFrame(
        grouped, 
        geometry=gpd.points_from_xy(grouped['StationLongitude'], grouped['StationLatitude']),
        crs="EPSG:4326"
    ).to_crs(epsg=3826)
    
    X = points.geometry.x.values
    Y = points.geometry.y.values
    Z = points['NOW'].values
    
    # Create 1000m resolution grid
    res = 1000
    grid_x, grid_y, xmin, ymax = create_grid(points, res)
    xg, yg = np.meshgrid(grid_x, grid_y)
    xg_flat = xg.flatten()
    yg_flat = yg.flatten()
    
    # 2. Variogram Analysis
    print(f"[{event_name}] Fitting Variogram Models...")
    models = ['spherical', 'exponential']
    best_model = None
    best_ssq = float('inf')
    best_krig = None
    
    for model in models:
        try:
            ok = OrdinaryKriging(
                X, Y, Z,
                variogram_model=model,
                verbose=False,
                enable_plotting=False
            )
            # Calculate Sum of Squared Error (SSQ)
            fitted = ok.variogram_function(ok.variogram_model_parameters, ok.lags)
            ssq = np.sum((ok.semivariance - fitted)**2)
            print(f"[{event_name}] - {model} SSQ: {ssq:.4f}")
            
            if ssq < best_ssq:
                best_ssq = ssq
                best_model = model
                best_krig = ok
        except Exception as e:
            print(f"[{event_name}] Error with {model}: {e}")

    print(f"[{event_name}] Best Model Selected: {best_model}")
    
    # Plot Best Variogram
    fig, ax = plt.subplots(figsize=(8,6))
    ax.plot(best_krig.lags, best_krig.semivariance, 'ro', label='Experimental')
    
    # Generate smooth curve for fitted model
    smooth_lags = np.linspace(best_krig.lags.min(), best_krig.lags.max(), 100)
    smooth_fitted = best_krig.variogram_function(best_krig.variogram_model_parameters, smooth_lags)
    ax.plot(smooth_lags, smooth_fitted, 'b-', label=f'{best_model.capitalize()} Model')
    
    ax.set_title(f'Variogram for {event_name.replace("_", " ")}\n(Best: {best_model})')
    ax.set_xlabel('Lag Distance (m)')
    ax.set_ylabel('Semivariance')
    ax.legend(loc='upper left')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(f'../outputs/variogram_{event_name}.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 3. Spatial Interpolations
    print(f"[{event_name}] Executing 4 Interpolation Methods...")
    
    # (a) Nearest Neighbor
    nn_model = NearestNDInterpolator(list(zip(X, Y)), Z)
    z_nn = nn_model(xg, yg)
    
    # (b) IDW
    pts_grid = np.column_stack((xg_flat, yg_flat))
    pts = np.column_stack((X, Y))
    dist = cdist(pts_grid, pts)
    dist[dist == 0] = 1e-10
    weights = 1.0 / (dist ** 2)
    z_idw_flat = np.sum(weights * Z, axis=1) / np.sum(weights, axis=1)
    z_idw = z_idw_flat.reshape(xg.shape)
    
    # (c) Ordinary Kriging
    z_ok_masked, ss_ok_masked = best_krig.execute('grid', grid_x, grid_y)
    z_ok = z_ok_masked.data
    ss_ok = ss_ok_masked.data
    
    # (d) Random Forest
    rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=42)
    rf.fit(pts, Z)
    z_rf = rf.predict(pts_grid).reshape(xg.shape)
    
    # 4. Visualizations
    print(f"[{event_name}] Generating Visualizations...")
    
    extent = [grid_x.min(), grid_x.max(), grid_y.min(), grid_y.max()]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle(f"Interpolation Compare: {event_name.replace('_', ' ')}", fontsize=16)
    methods = [
        ('Nearest Neighbor', z_nn),
        ('IDW', z_idw),
        (f'Ordinary Kriging ({best_model})', z_ok),
        ('Random Forest', z_rf)
    ]
    
    vmin = min([np.nanmin(z) for _, z in methods])
    vmax = max([np.nanmax(z) for _, z in methods])
    
    for ax, (title, z_data) in zip(axes.flatten(), methods):
        im = ax.imshow(z_data, origin='lower', extent=extent, cmap='viridis', vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=12)
        ax.scatter(X, Y, c='red', s=8, edgecolor='black', linewidth=0.5)
        ax.set_xticks([])
        ax.set_yticks([])
    
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    fig.colorbar(im, cax=cbar_ax, label='Rainfall (mm)')
    plt.savefig(f'../outputs/compare_{event_name}.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Difference Map (Kriging - RF)
    z_diff = z_ok - z_rf
    diff_vmax = np.nanmax(np.abs(z_diff))
    
    plt.figure(figsize=(10, 8))
    im = plt.imshow(z_diff, origin='lower', extent=extent, cmap='RdBu_r', vmin=-diff_vmax, vmax=diff_vmax)
    plt.colorbar(im, label='Rainfall Diff (mm)')
    plt.title(f'Difference Map (Kriging - Random Forest)\n{event_name.replace("_", " ")}')
    plt.scatter(X, Y, c='black', s=5, alpha=0.5)
    plt.xticks([]); plt.yticks([])
    plt.savefig(f'../outputs/diff_{event_name}.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Sigma Map (Kriging Variance)
    plt.figure(figsize=(10, 8))
    im = plt.imshow(ss_ok, origin='lower', extent=extent, cmap='Blues')
    plt.colorbar(im, label='Variance')
    plt.title(f'Sigma Map (Kriging Variance)\n{event_name.replace("_", " ")}')
    plt.scatter(X, Y, c='red', s=5, alpha=0.6)
    plt.xticks([]); plt.yticks([])
    plt.savefig(f'../outputs/sigma_{event_name}.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. GeoTIFF Export
    if export_geotiff:
        print(f"[{event_name}] Exporting GeoTIFFs...")
        # Note: rasterio writes from top-left, so we need ymax as top coordinate and flipud the raster array
        transform = from_origin(grid_x.min(), grid_y.max(), res, res)
        
        z_ok_tiff = np.flipud(z_ok).astype('float32')
        ss_ok_tiff = np.flipud(ss_ok).astype('float32')
        z_rf_tiff = np.flipud(z_rf).astype('float32')
        
        def save_tiff(data, filename):
            with rasterio.open(
                filename, 'w',
                driver='GTiff',
                height=data.shape[0],
                width=data.shape[1],
                count=1,
                dtype=data.dtype,
                crs='EPSG:3826',
                transform=transform,
                nodata=np.nan
            ) as dst:
                dst.write(data, 1)
        
        save_tiff(z_ok_tiff, f'../outputs/kriging_rainfall_{event_name}.tif')
        save_tiff(ss_ok_tiff, f'../outputs/kriging_variance_{event_name}.tif')
        save_tiff(z_rf_tiff, f'../outputs/rf_rainfall_{event_name}.tif')

if __name__ == '__main__':
    # Setup paths
    os.makedirs('../outputs', exist_ok=True)
    
    # Run Process
    process_event('../data/rain_20240725.csv', 'Event_20240725', export_geotiff=True)
    process_event('../data/rain_20250718.csv', 'Event_20250718', export_geotiff=False)
    
    print("\n✅ All Part A subtasks completed successfully!")
