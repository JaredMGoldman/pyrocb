"""Figures: maps, fire time series, and an interactive map of fires and PFT.

Needs matplotlib; maps use cartopy when it is installed, and :func:`fire_map` needs folium.
"""
from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .parallel import bounded_map

__all__ = ["plot_map", "plot_fire", "fire_map", "PFT_LEVELS"]

#: Colour steps for PFT in GW, close to logarithmic.
PFT_LEVELS = (5, 7.5, 10, 25, 50, 75, 100, 250, 500, 750, 1000)
_TOP_COLOURS = ("#1b6ca8", "#d1495b", "#3a7d44", "#8a5a9e")


def _pft_norm(cmap="viridis_r"):
    import matplotlib as mpl
    cmap = mpl.colormaps[cmap]
    return cmap, mpl.colors.BoundaryNorm(PFT_LEVELS, cmap.N, extend="both")


def plot_map(field: xr.DataArray, ax=None, *, stipple=None, cmap=None, norm=None, vmin=None, vmax=None, label=None,
             title=None):
    """Draw a latitude/longitude field, with borders if cartopy is installed.

    A field called ``pft`` gets the PFT colour steps. ``stipple`` is a boolean field, such as the result
    of :func:`pyrocb.analysis.stats.fdr_mask`; its True cells are dotted. Returns the axes.
    """
    import matplotlib.pyplot as plt
    if field.name == "pft" and cmap is None and norm is None:
        cmap, norm = _pft_norm()
        label = label or "PFT (GW)"
    options = {}
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        options["transform"] = ccrs.PlateCarree()
    except ImportError:
        ccrs = None
    if ax is None:
        lon, lat = field["longitude"], field["latitude"]
        projection = None
        if ccrs:
            centre = float(lon.mean()), float(lat.mean())
            wide = float(lon.max() - lon.min()) > 150
            projection = ccrs.Robinson() if wide else ccrs.LambertConformal(*centre) if centre[1] > 0 else \
                ccrs.LambertConformal(*centre, cutoff=30)
        ax = plt.figure(figsize=(8, 5.5), layout="constrained").add_subplot(projection=projection)
    drawn = ax.pcolormesh(field["longitude"], field["latitude"], field, cmap=cmap, norm=norm, shading="nearest",
                          rasterized=True, **({} if norm else {"vmin": vmin, "vmax": vmax}), **options)
    if stipple is not None:
        rows, cols = np.nonzero(np.asarray(stipple))
        lon, lat = field["longitude"].values, field["latitude"].values
        x, y = (lon[cols], lat[rows]) if lon.ndim == 1 else (lon[rows, cols], lat[rows, cols])
        ax.scatter(x, y, s=0.6, c="k", lw=0, **options)
    if ccrs and hasattr(ax, "coastlines"):
        ax.coastlines(lw=0.5)
        ax.add_feature(cfeature.BORDERS, lw=0.4)
        ax.add_feature(cfeature.STATES, lw=0.2)
    bar = ax.figure.colorbar(drawn, ax=ax, shrink=0.75, label=label or field.attrs.get("units", ""))
    if field.name == "pft" and norm is not None:
        bar.set_ticks(PFT_LEVELS, labels=[f"{v:g}" for v in PFT_LEVELS])
    ax.set_title(title or "")
    return ax


def plot_fire(table: pd.DataFrame, ax=None, *, frp: pd.DataFrame | None = None, title=None):
    """PFT of one fire through time, one line per plume-top temperature, on a logarithmic axis.

    ``table`` holds that fire's rows from :func:`pyrocb.fire_pft`. ``frp`` is an optional table of other
    powers in MW (time index, one column each), drawn dashed. PFT is a total power and FRP only its
    radiated part, so the two are shown for their timing; FRP below PFT does not rule out a pyroCb.
    """
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter
    if ax is None:
        ax = plt.subplots(figsize=(6, 3.2), layout="constrained")[1]
    for colour, (top, rows) in zip(_TOP_COLOURS, table.groupby("plume_temp")):
        rows = rows.sort_values("time")
        ax.plot(rows["time"], rows["pft"], "o-", ms=3, lw=1.3, color=colour, label=f"PFT, top {top:g} °C")
    if frp is not None:
        for grey, name in zip(("0.25", "0.6", "0.75"), frp):
            ax.plot(frp.index, frp[name] / 1000, "--", lw=1.2, color=grey, label=name)
    ax.set_yscale("log")
    low, high = ax.get_ylim()
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    # the steps between powers of ten are only labelled where there is room
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}") if high < 50 * low else NullFormatter())
    ax.tick_params(axis="y", which="minor", labelsize=7)
    ax.set_ylabel("GW")
    ax.grid(True, which="major", color="0.88")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    ax.legend(fontsize=7, frameon=False)
    ax.set_title(title if title is not None else str(table["fire_name"].iloc[0]) if len(table) else "", fontsize=10)
    return ax


def _png(figure) -> str:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=110)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def _popup_image(task) -> tuple:
    fire_id, table, frp = task
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ax = plot_fire(table, frp=frp, title="")
    image = _png(ax.figure)
    plt.close(ax.figure)
    return fire_id, image


def _mercator(lat):
    return np.log(np.tan(np.pi / 4 + np.deg2rad(lat) / 2))


def _overlay_images(pft: xr.DataArray, step: float = 0.25) -> tuple:
    """PNG images of every time and plume top, on rows evenly spaced in Web Mercator."""
    from PIL import Image
    from scipy.spatial import cKDTree
    lon, lat = pft["longitude"].values, pft["latitude"].values
    if lon.ndim == 1:
        step = max(step, float(abs(lon[1] - lon[0])))
        lon, lat = np.meshgrid(lon, lat)
    west, east, south, north = lon.min(), lon.max(), max(lat.min(), -80), min(lat.max(), 80)
    x = np.arange(west, east + step / 2, step)
    m = np.linspace(_mercator(north), _mercator(south), max(2, int((north - south) / step)))
    y = np.rad2deg(2 * np.arctan(np.exp(m)) - np.pi / 2)
    distance, near = cKDTree(np.column_stack([lon.ravel(), lat.ravel()])).query(
        np.column_stack([a.ravel() for a in np.meshgrid(x, y)]))
    # a curvilinear grid does not fill its bounding box
    spacing = np.hypot(*(np.abs(np.diff(a, axis=1)).max() for a in (lon, lat)))
    inside = distance <= max(spacing, step)
    cmap, norm = _pft_norm()
    dims = tuple(d for d in pft.dims if d not in ("time", "plume_temp"))
    images = {}
    for top in pft["plume_temp"].values:
        images[f"{top:g}"] = []
        for time in pft["time"].values:
            v = pft.sel(plume_temp=top, time=time).transpose(*dims).values.ravel()[near]
            rgba = cmap(norm(np.nan_to_num(v)), bytes=True)
            rgba[..., 3] = np.where(np.isfinite(v) & inside, 165, 0)
            buffer = io.BytesIO()
            Image.fromarray(rgba.reshape(len(y), len(x), 4)).save(buffer, format="PNG", optimize=True)
            images[f"{top:g}"].append("data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode())
    return images, [[float(y[-1]), float(x[0])], [float(y[0]), float(x[-1])]]


_PANEL = """
<div style="position:fixed;bottom:24px;left:50%;transform:translateX(-50%);z-index:9999;background:#fff;
 padding:10px 16px;border-radius:6px;box-shadow:0 1px 6px rgba(0,0,0,.35);font:13px system-ui,sans-serif;
 max-width:94vw;box-sizing:border-box">
 <div style="display:flex;gap:14px;align-items:center;flex-wrap:wrap">
  <label>Plume top <select id="pcb-top"></select></label>
  <input id="pcb-time" type="range" min="0" step="1" value="0" style="width:240px" aria-label="Valid time">
  <span id="pcb-label" style="font-variant-numeric:tabular-nums;min-width:140px"></span></div>
 <div style="display:flex;margin-top:8px;font-size:11px">__LEGEND__</div></div>
<script>window.addEventListener("load", function () {
 var data = __DATA__, top_ = document.getElementById("pcb-top"), t = document.getElementById("pcb-time");
 Object.keys(data.images).forEach(function (k) { top_.add(new Option(k + " \\u00b0C", k)); });
 t.max = data.times.length - 1;
 var layer = L.imageOverlay(data.images[top_.value][0], data.bounds).addTo(__MAP__);
 function show() { layer.setUrl(data.images[top_.value][t.value]);
  document.getElementById("pcb-label").textContent = data.times[t.value] + " UTC"; }
 top_.onchange = show; t.oninput = show; show();
});</script>"""


def _details(fire) -> str:
    """The lines about a fire at the top of its popup."""
    a = fire.attributes
    start, area = pd.to_datetime(a.get("start_date"), errors="coerce"), pd.to_numeric(a.get("area_km2"), errors="coerce")
    lines = [("ID", fire.id), ("Status", a.get("status")), ("Started", None if pd.isna(start) else f"{start:%Y-%m-%d}"),
             ("Area", None if pd.isna(area) else f"{area:,.0f} km²" if area >= 10 else f"{area:.1f} km²")]
    return " &middot; ".join(f"{k}: {html.escape(str(v))}" for k, v in lines if v is not None and not pd.isna(v))


def _icon_tag(path) -> str:
    from PIL import Image
    image = Image.open(path).convert("RGBA")
    image.thumbnail((128, 128))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return f'<link rel="icon" type="image/png" href="data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}">'


_ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/{}/MapServer/tile/{{z}}/{{y}}/{{x}}"
_CLOUDS = ("https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/GOES-East_ABI_Band13_Clean_Infrared/default/default/"
           "GoogleMapsCompatible_Level6/{z}/{y}/{x}.png")


def fire_map(fires, table: pd.DataFrame, path=None, *, grid: xr.Dataset | None = None, frp: dict | None = None,
             clouds: bool = False, title: str | None = None, icon=None, workers: int | None = None):
    """Interactive HTML map: click a fire to see its PFT and details.

    Parameters
    ----------
    fires, table
        The fires and the result of :func:`pyrocb.fire_pft`.
    path
        Where to save the page. The folium map is returned either way.
    grid
        Optional result of :func:`pyrocb.pft_grid`, shown as a layer with a time slider.
    frp
        Optional ``{fire id: table}`` for :func:`plot_fire`, such as observed and forecast FRP.
    clouds
        Offer the newest GOES-East infrared image (NASA GIBS) as a layer.
    title, icon
        Title of the page, and an image file for the browser tab.

    :func:`pyrocb.make_dashboard` prepares all of this from the newest forecast.

    Map tiles and scripts come from the web, so viewing the page needs a connection.
    """
    import folium
    fires, frp = list(fires), frp or {}
    page = folium.Map(location=[45, -110], zoom_start=4, tiles=None)
    folium.TileLayer("OpenStreetMap", name="Streets").add_to(page)
    folium.TileLayer(_ESRI.format("World_Imagery"),
                     attr="Tiles &copy; Esri, Maxar, Earthstar Geographics, and the GIS User Community",
                     name="Satellite", show=False).add_to(page)
    folium.TileLayer(_ESRI.format("Reference/World_Boundaries_and_Places"), attr="Boundaries &copy; Esri",
                     name="Borders and places", overlay=True, show=False).add_to(page)
    if clouds:
        folium.TileLayer(_CLOUDS, attr="Clouds: NASA GIBS, NOAA GOES-East", name="Clouds now (GOES infrared)",
                         overlay=True, show=False, opacity=0.5, max_native_zoom=6).add_to(page)
    if title:
        page.get_root().title = title
        page.get_root().header.add_child(folium.Element(f"<title>{html.escape(title)}</title>"))
    if icon:
        page.get_root().header.add_child(folium.Element(_icon_tag(icon)))
    if grid is not None:
        images, bounds = _overlay_images(grid["pft"])
        cmap, norm = _pft_norm()
        import matplotlib as mpl
        steps = "".join(f'<div style="flex:1;text-align:center;min-width:34px"><div style="height:9px;background:'
                        f'{mpl.colors.to_hex(cmap(norm(v)))}"></div>{v:g}</div>' for v in PFT_LEVELS)
        data = {"images": images, "bounds": bounds,
                "times": [f"{pd.Timestamp(t):%Y-%m-%d %H:%M}" for t in grid["time"].values]}
        page.get_root().html.add_child(folium.Element(
            _PANEL.replace("__LEGEND__", steps + '<div style="padding:9px 0 0 6px">GW</div>')
            .replace("__DATA__", json.dumps(data)).replace("__MAP__", page.get_name())))
    by_fire = dict(tuple(table.groupby("fire_idx"))) if len(table) else {}
    tasks = [(f.id, by_fire[f.id], frp.get(f.id)) for f in fires if f.id in by_fire]
    images = dict(bounded_map(_popup_image, tasks, workers=workers)) if tasks else {}
    group = folium.FeatureGroup(name="Fires").add_to(page)
    for fire in fires:
        image = images.get(fire.id)
        content = f"<b>{html.escape(str(fire.name))}</b><br><small>{_details(fire)}</small><br>" + (
            f'<img src="{image}" width="560" alt="PFT through time">' if image else "No soundings for this fire.")
        centre = fire.geometry.centroid
        style = {"color": "#c1121f", "weight": 1.5, "fillOpacity": 0.25}
        one = folium.FeatureGroup(name=str(fire.id), control=False).add_to(group)  # so that both shapes share a popup
        label = html.escape(str(fire.name))
        folium.GeoJson(fire.geometry.simplify(0.002).__geo_interface__, style_function=lambda _, s=style: s,
                       tooltip=label).add_to(one)
        folium.CircleMarker([centre.y, centre.x], radius=4, color="#c1121f", weight=1.5, fill=True, fill_opacity=0.8,
                            tooltip=label).add_to(one)
        folium.Popup(content, max_width=600, auto_pan_padding=(56, 12)).add_to(one)
    folium.LayerControl(collapsed=True).add_to(page)
    if fires:
        b = np.array([f.geometry.bounds for f in fires])
        page.fit_bounds([[b[:, 1].min(), b[:, 0].min()], [b[:, 3].max(), b[:, 2].max()]], max_zoom=8)
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        page.save(str(path))
    return page
