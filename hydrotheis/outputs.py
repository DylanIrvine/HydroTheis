# files to download: one xlsx workbook, GeoTIFFs of the maps, and the map grids as CSV

import io

import numpy as np
import pandas as pd

NODATA = -9999.0


def _write(writer, frame, sheet):
    numeric = frame.select_dtypes('number').columns
    frame = frame.copy()
    frame[numeric] = frame[numeric].round(6)
    frame.to_excel(writer, sheet_name=sheet[:31], index=False)
    ws = writer.sheets[sheet[:31]]
    ws.freeze_panes(1, 1)
    for i, column in enumerate(frame.columns):
        ws.set_column(i, i, min(max(len(str(column)) + 2, 11), 45))


def workbook(settings, sheets):
    # settings: table of Setting, Value. sheets: {name: DataFrame}, written in order after the settings
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine='xlsxwriter') as writer:
        settings.to_excel(writer, sheet_name='Settings', index=False)
        ws = writer.sheets['Settings']
        ws.set_column(0, 0, 46)
        ws.set_column(1, 1, 90)
        for name, frame in sheets.items():
            if frame is not None and len(frame):
                _write(writer, frame, name)
    return buffer.getvalue()


def geotiff(grid, xc, yc, epsg=None, factor=1.0):
    # one band, float32, north up. grid rows follow yc (south to north); values divided by factor.
    # epsg None: no coordinate system (local x and y)
    import rasterio
    from rasterio.transform import from_origin
    step_x = float(xc[1] - xc[0]) if len(xc) > 1 else 1.0
    step_y = float(yc[1] - yc[0]) if len(yc) > 1 else 1.0
    transform = from_origin(float(xc[0]) - step_x / 2, float(yc[-1]) + step_y / 2, step_x, step_y)
    data = np.flipud(np.where(np.isfinite(grid), grid / factor, NODATA)).astype('float32')
    buffer = io.BytesIO()
    with rasterio.MemoryFile() as mem:
        with mem.open(driver='GTiff', height=data.shape[0], width=data.shape[1], count=1, dtype='float32',
                      crs=None if epsg is None else f'EPSG:{int(epsg)}', transform=transform, nodata=NODATA,
                      compress='deflate') as dst:
            dst.write(data, 1)
        buffer.write(mem.read())
    return buffer.getvalue()


def grid_table(frame, X, Y, fields, factor=1.0, dd_unit='m'):
    # every cell: x and y (calculation metres), the input coordinates, longitude and latitude if
    # available, and each field
    x, y = X.ravel(), Y.ravel()
    out = pd.DataFrame({'x (m)': x, 'y (m)': y})
    if frame.geographic:
        lon, lat = frame.to_lonlat(x, y)
        out['Longitude'] = lon
        out['Latitude'] = lat
    for name, F in fields.items():
        out[f'{name} ({dd_unit})'] = np.asarray(F).ravel() / factor
    return out
