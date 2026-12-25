"""Forest fill: build a forest overlay DSF per tile, meant to replace the
simHeaven X-* 7-forests packs (which stay on disk, disabled).

Per tile:
- forest areas from ESA WorldCover 2021 tree cover,
- minus corridors around the roads/railways/powerlines X-Plane draws there
  (simHeaven 8-network, else yOrtho4XP_Overlays, else Global Scenery),
- leaf type (conifer/broadleaf/mixed) of each forest taken from the default
  X-Plane forests it overlaps (yOrtho4XP_Overlays, else Global Scenery),
- density from the climate in the names of the default forests, from how
  wooded the surroundings are, from the slope direction in dry climates (if
  the tile's elevation data is on disk), and lower in towns,
- written with a whole-tile forest exclusion, so the default forests below
  are hidden.

Output: yOrtho4XP_Forests/Earth nav data/<+XX+YYY>/<tile>.dsf
Scenery order: below Global Airports, above yOrtho4XP_Overlays.

Land cover: ESA WorldCover 10m 2021 v200 (CC BY 4.0, (c) ESA WorldCover
project / Contains modified Copernicus Sentinel data (2021)).
"""

import math
import os
import re
import shutil
import subprocess
import time

import numpy
import requests
import shapely
from PIL import Image, ImageDraw, ImageFilter
from shapely.geometry import box
from shapely.geometry.polygon import orient

import O4_DEM_Utils as DEM
import O4_File_Names as FNAMES
import O4_Overlay_Utils as OVL
import O4_UI_Utils as UI

try:
    from osgeo import gdal, ogr
    gdal.UseExceptions()
    ogr.UseExceptions()
    has_gdal = True
except Exception:
    has_gdal = False

WORLDCOVER_URL = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
)
# WorldCover classes kept in the per-tile cutouts (everything else -> 0)
LANDCOVER = {10: 1, 95: 1, 20: 2, 90: 3, 50: 4}  # tree (+mangrove), shrub,
TREE, BUILT = 1, 4                                # wetland, built-up

min_area = 200.0  # m2, smaller forest patches are dropped
# Edge smoothing tolerance: simplify_factor * sqrt(patch area), capped at
# simplify_max, so small groups of trees keep their shape
simplify_factor = 0.1
simplify_max = 15.0  # m
road_margin = 2.0  # m, extra clearance on each side of a road corridor
min_width = 1.0  # m, half the width of the narrowest part kept after cutting
default_road_width = 8.0  # m, for network types whose width is unknown
leaf_search_radius = 1000.0  # m, how far a default forest's type reaches
mixed_band = 200.0  # m, width of the mixed strip where conifer meets broadleaf
# Forest density (0-255) outside towns by climate, estimates compared with
# Hansen tree cover data. X-Plane's default vegetation names end in a moisture
# class and may be marked sparse, e.g. coni_sp_tmp_sdry.for.
# (moisture, sparse): (in open land, deep in a forest, slope)
# slope: in dry climates shady slopes (facing north, south of the equator
# south) are much more wooded than sunny ones. Added at a vertical shady
# slope, subtracted at a sunny one, less at gentler ones (~34% at 20 degrees).
climate_density = {
    ("dry", False): (0, 85, 160), ("dry", True): (0, 25, 160),
    ("sdry", False): (150, 230, 0), ("sdry", True): (0, 150, 160),
    ("wet", False): (200, 255, 0), ("wet", True): (120, 230, 0),
    ("rain", False): (200, 255, 0), ("rain", True): (120, 230, 0),
}
no_climate_density = (200, 255, 0)  # no default vegetation to go by
climate_cells = 400  # climate map cells per tile side (~180 x 280 m at 55N)
climate_blur = 3  # cells, softens the borders between climates
# "Open land" is at most, "deep in a forest" at least this share of trees
# within open_radius.
open_radius = 500.0  # m
open_shares = (0.2, 0.8)
slope_cells = 1200  # slope map cells per tile side (~50 x 90 m at 55N)
# Elevation sources to look for on disk, the first one found is used
slope_sources = ("Sonny", "NED1", "ALOS", "SRTM", "View", "NED1/3")
# Towns: WorldCover counts leafy streets and gardens as tree cover. Where at
# least town_share of the surroundings (town_radius) is built-up, a density of
# 0..255 is squeezed into the range town_density.
town_radius = 150.0  # m
town_share = 0.15
town_density = (48, 128)
density_levels = (45, 70, 100, 140, 190, 255)  # densities are rounded to these
type_cell = 5  # WorldCover pixels per leaf type map cell (~27 x 46 m at 55N)
max_vertices = 4000  # per polygon, bigger ones are split
max_holes = 128  # per polygon, DSF polygons allow at most 255 windings
# Vectorize in 1/60 degree blocks (200 WorldCover pixels, ~1.1 x 1.9 km at
# 55N): small pieces are much faster to simplify and cut than huge ones.
blocks_per_side = 60

LEAF_TYPES = ("coni", "broad", "mixed")  # leaf type map values 1, 2, 3
PACK_PATTERNS = {  # matched anywhere in the folder name, case-insensitive,
    # so renamed/disabled copies (e.g. "..._DISABLED") are found as well
    "forests": r"simheaven_x-.*-7-forests",
    "network": r"simheaven_x-.*-8-network",
    "overlays": r"yortho4xp_overlays",
    "veglib": r"simheaven_vegetation_library",
}


################################################################################
# Land cover
################################################################################
def worldcover_tile_name(lat, lon):
    """WorldCover tiles are 3x3 degrees, named after their SW corner."""
    la, lo = 3 * math.floor(lat / 3), 3 * math.floor(lon / 3)
    return "ESA_WorldCover_10m_2021_v200_{}{:02d}{}{:03d}_Map.tif".format(
        "N" if la >= 0 else "S", abs(la), "E" if lo >= 0 else "W", abs(lo))


def landcover_cutout(lat, lon):
    return os.path.join(FNAMES.Landcover_dir, "WorldCover",
                        FNAMES.round_latlon(lat, lon),
                        FNAMES.short_latlon(lat, lon) + ".tif")


def download_worldcover(lat, lon):
    """Download the 3x3 degree WorldCover tile. Returns its path, "" when
    there is none (open ocean) or None on failure."""
    name = worldcover_tile_name(lat, lon)
    path = os.path.join(FNAMES.Landcover_dir, "WorldCover", name)
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    UI.vprint(1, "   Downloading", name)
    try:
        r = requests.get(WORLDCOVER_URL + name, stream=True, timeout=60)
    except Exception as e:
        UI.lvprint(0, "   ERROR: could not reach WorldCover server:", e)
        return None
    if r.status_code == 404:
        return ""
    if r.status_code != 200:
        UI.lvprint(0, "   ERROR: WorldCover download failed, HTTP",
                   r.status_code)
        return None
    total, done = int(r.headers.get("content-length", 0)), 0
    with open(path + ".part", "wb") as f:
        for chunk in r.iter_content(chunk_size=1 << 20):
            if UI.red_flag:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                UI.progress_bar(1, int(100 * done / total))
    if UI.red_flag or (total and done != total):
        os.remove(path + ".part")
        if not UI.red_flag:
            UI.lvprint(0, "   ERROR: WorldCover download incomplete.")
        return None
    os.replace(path + ".part", path)
    return path


def split_worldcover(src_file):
    """Cut a 3x3 degree WorldCover tile into compact 1x1 degree cutouts
    (only the classes we use, 3 bits per pixel), then delete it."""
    src = gdal.Open(src_file)
    gt = src.GetGeoTransform()
    n = int(round(1 / gt[1]))
    lut = numpy.zeros(256, numpy.uint8)
    for k, v in LANDCOVER.items():
        lut[k] = v
    lon0, lat1 = int(round(gt[0])), int(round(gt[3]))
    for dlat in range(3):
        for dlon in range(3):
            lat, lon = lat1 - 1 - dlat, lon0 + dlon
            out = landcover_cutout(lat, lon)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            data = lut[src.GetRasterBand(1).ReadAsArray(dlon * n, dlat * n,
                                                        n, n)]
            ds = gdal.GetDriverByName("GTiff").Create(
                out + ".part", n, n, 1, gdal.GDT_Byte,
                ["COMPRESS=DEFLATE", "ZLEVEL=9", "NBITS=3", "TILED=YES"])
            ds.SetGeoTransform((lon, 1 / n, 0, lat + 1, 0, -1 / n))
            ds.GetRasterBand(1).WriteArray(data)
            ds = None
            os.replace(out + ".part", out)
    src = None
    os.remove(src_file)


def read_landcover(lat, lon):
    """1x1 degree land cover array (values of LANDCOVER), None if there is no
    data (open ocean), False on failure."""
    cutout = landcover_cutout(lat, lon)
    if not os.path.exists(cutout):
        src = download_worldcover(lat, lon)
        if not src:
            return None if src == "" else False
        UI.vprint(1, "   Cutting the WorldCover tile into 1x1 degree tiles")
        split_worldcover(src)
    ds = gdal.Open(cutout)  # keep a reference: the band dies with it
    return ds.GetRasterBand(1).ReadAsArray()


################################################################################
# Geometry helpers
################################################################################
def metres_per_degree(lat):
    """(kx, ky) metres per degree of longitude/latitude at the tile middle."""
    phi = math.radians(lat + 0.5)
    ky = 111132.92 - 559.82 * math.cos(2 * phi) + 1.175 * math.cos(4 * phi)
    kx = 111412.84 * math.cos(phi) - 93.5 * math.cos(3 * phi)
    return kx, ky


def polygons_of(geom):
    """The non-empty polygons contained in any geometry."""
    if geom.geom_type == "Polygon":
        return [] if geom.is_empty else [geom]
    return [p for g in getattr(geom, "geoms", []) for p in polygons_of(g)]


def split_polygon(poly):
    """Recursively halve polygons with too many vertices or holes."""
    if (shapely.get_num_coordinates(poly) <= max_vertices
            and len(poly.interiors) <= max_holes):
        return [poly]
    minx, miny, maxx, maxy = poly.bounds
    if maxx - minx >= maxy - miny:
        mid = (minx + maxx) / 2
        halves = (box(minx, miny, mid, maxy), box(mid, miny, maxx, maxy))
    else:
        mid = (miny + maxy) / 2
        halves = (box(minx, miny, maxx, mid), box(minx, mid, maxx, maxy))
    return [q for h in halves
            for p in polygons_of(shapely.make_valid(poly.intersection(h)))
            for q in split_polygon(p)]


################################################################################
# Raster -> polygons
################################################################################
def dilate(mask, rx, ry):
    """Grow a boolean mask by rx cells sideways and ry cells up/down."""
    out = mask.copy()
    for _ in range(rx):
        out[:, 1:] |= out[:, :-1]
        out[:, :-1] |= out[:, 1:]
    for _ in range(ry):
        out[1:] |= out[:-1]
        out[:-1] |= out[1:]
    return out


def paint(shapes, lat, n):
    """n x n grid of the tile with the (polygon, value) shapes painted on it
    one after the other, 0 elsewhere."""
    kx, ky = metres_per_degree(lat)
    img = Image.new("L", (n, n), 0)
    draw = ImageDraw.Draw(img)
    for p, v in shapes:
        for ring, fill in ((p.exterior, v), *((h, 0) for h in p.interiors)):
            draw.polygon([(x / kx * n, (1 - y / ky) * n)
                          for x, y in ring.coords], fill=fill)
    return numpy.array(img)


def fill_gaps(grid, steps):
    """Fill the 0 cells from their neighbours, i.e. with the nearest value at
    most that many steps away. Works in place."""
    for _ in range(steps):
        if grid.all() or not grid.any():
            break
        for dst, src in (((slice(1, None),), (slice(None, -1),)),
                         ((slice(None, -1),), (slice(1, None),)),
                         ((slice(None), slice(1, None)),
                          (slice(None), slice(None, -1))),
                         ((slice(None), slice(None, -1)),
                          (slice(None), slice(1, None)))):
            empty = grid[dst] == 0
            grid[dst][empty] = grid[src][empty]


def leaf_type_map(leaf, lat, n):
    """n x n leaf type grid of the tile (values: index in LEAF_TYPES + 1):
    the default forests painted on it, gaps filled with the nearest type
    within leaf_search_radius, the rest with the tile's most common type, and
    a mixed strip mixed_band wide wherever conifer meets broadleaf."""
    if not any(leaf.values()):
        return numpy.full((n, n), LEAF_TYPES.index("mixed") + 1, numpy.uint8)
    kx, ky = metres_per_degree(lat)
    types = paint([(p, v) for v, lt in enumerate(LEAF_TYPES, 1)
                   for p in leaf[lt]], lat, n)
    most_common = numpy.bincount(types.ravel(), minlength=4)[1:].argmax() + 1
    # Forests that are not in the default data get the nearest one's type
    fill_gaps(types, int(leaf_search_radius / (min(kx, ky) / n)))
    types[types == 0] = most_common
    coni, broad = (types == LEAF_TYPES.index(lt) + 1 for lt in ("coni",
                                                                "broad"))
    rx = round(mixed_band / 2 / (kx / n))
    ry = round(mixed_band / 2 / (ky / n))
    types[dilate(coni, rx, ry) & dilate(broad, rx, ry)] = \
        LEAF_TYPES.index("mixed") + 1
    return types


def upscale(grid, n):
    """A coarse grid scaled up to n x n with smooth interpolation, so borders
    become smooth curves instead of coarse staircases."""
    return numpy.asarray(Image.fromarray(grid).resize((n, n),
                                                      Image.BILINEAR))


def share_map(mask, cells, lat, radius):
    """cells x cells grid (like the leaf type map) of the share of the mask
    in the surroundings within radius (m), 0..255."""
    kx, ky = metres_per_degree(lat)
    c = mask.shape[0] // cells
    share = mask[:cells * c, :cells * c].reshape(cells, c, cells, c).mean(
        (1, 3))
    img = Image.fromarray((share * 255).astype(numpy.uint8))
    return numpy.asarray(img.filter(ImageFilter.BoxBlur(
        radius / ((kx + ky) / 2 / cells))))


def climate_of(forest_def):
    """(moisture, sparse) of a default vegetation definition, None if its
    name does not tell. Shrubland counts as sparse."""
    base = forest_def.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    climate = (base.rsplit("_", 1)[-1],
               "_sp_" in base or base.startswith(("shrb_", "sparse_")))
    return climate if climate in climate_density else None


def shade_map(lat, lon, n):
    """n x n grid of how much the ground faces away from the sun, -1..1, from
    the elevation data on disk. None if there is none for the whole tile."""
    path = next(filter(os.path.exists, (FNAMES.elevation_data(s, lat, lon)
                                        for s in slope_sources)), None)
    if path is None:
        return None
    # extent in degrees from the SW corner, at the centres of the outer pixels
    _, x0, y0, x1, y1, nodata, nx, ny, alt = DEM.read_elevation_from_file(
        path, lat, lon)
    if (max(x0, y0, 1 - x1, 1 - y1) > 0.001
            or not DEM.fill_nodata_values_with_nearest_neighbor(alt, nodata)):
        return None
    px, py = (nx - 1) / (x1 - x0), (ny - 1) / (y1 - y0)
    area = (max(0, -x0 * px), max(0, (y1 - 1) * py),
            min(nx, (1 - x0) * px + 1), min(ny, y1 * py + 1))
    alt = numpy.asarray(Image.fromarray(alt).resize(
        (slope_cells, slope_cells), Image.BOX, box=area))
    kx, ky = metres_per_degree(lat)
    # rows go south: rising southwards means facing north
    south, east = numpy.gradient(alt, ky / slope_cells, kx / slope_cells)
    shade = south / numpy.sqrt(1 + south ** 2 + east ** 2)
    # weaker near the equator, reversed south of it
    shade *= max(-1, min(1, (lat + 0.5) / 30))
    return upscale(shade.astype(numpy.float32), n)


def climate_maps(defaults, lat, n):
    """The three columns of climate_density as n x n grids, from the climate of
    the nearest default vegetation."""
    climates = list(climate_density)
    shapes = [(p, climates.index(climate_of(d)) + 1)
              for (d, _), polys in defaults.items() if climate_of(d)
              for p in polys]
    # big ones first, so that smaller ones in their holes stay visible
    shapes.sort(key=lambda shape: -shape[0].area)
    grid = paint(shapes, lat, climate_cells)
    fill_gaps(grid, 2 * climate_cells)
    table = numpy.array([no_climate_density, *climate_density.values()],
                        numpy.uint8)
    blur = ImageFilter.BoxBlur(climate_blur)
    return [upscale(numpy.asarray(Image.fromarray(column[grid]).filter(blur)),
                    n).astype(numpy.float32) for column in table.T]


def density_level_map(defaults, landcover, lat, lon):
    """Grid (like landcover) of the forest density, as an index in
    density_levels: the climate gives a range, the share of trees around the
    place in it, slopes move it up or down and towns squeeze it."""
    n = landcover.shape[0]
    cells = n // type_cell
    in_open, in_forest, slope = climate_maps(defaults, lat, cells)
    wooded = share_map(landcover == TREE, cells, lat, open_radius) / 255
    density = in_open + (in_forest - in_open) * numpy.clip(
        (wooded - open_shares[0]) / (open_shares[1] - open_shares[0]), 0, 1)
    shade = shade_map(lat, lon, cells)
    if shade is None:
        UI.vprint(1, "   No usable elevation data on disk, slopes are ignored")
    else:
        density += slope * shade
    density = upscale(numpy.clip(density, 0, 255).astype(numpy.uint8), n)
    town = upscale(share_map(landcover == BUILT, cells, lat, town_radius), n)

    def nearest_level(values):
        return numpy.abs(values[:, None] - numpy.array(density_levels)).argmin(
            1).astype(numpy.uint8)

    in_town = nearest_level(numpy.linspace(*town_density, 256))
    outside = nearest_level(numpy.arange(256))
    return numpy.where(town >= 255 * town_share, in_town[density],
                       outside[density])


def forest_polygons(tree, types, levels, lat):
    """{(leaf type, density): [polygons in local metres]} of the tree cells of
    a 1x1 degree mask, split along the leaf type and density level grids.
    Specks/pinholes below min_area are removed first, and the vectorization
    runs block by block: a connected forest network would otherwise become one
    polygon with millions of points and thousands of holes."""
    kx, ky = metres_per_degree(lat)
    n = tree.shape[0]
    sieve_px = max(2, int(math.ceil(min_area / ((kx / n) * (ky / n)))))
    mem = gdal.GetDriverByName("MEM")
    ds = mem.Create("", n, n, 1, gdal.GDT_Byte)
    ds.GetRasterBand(1).WriteArray(tree)
    gdal.SieveFilter(ds.GetRasterBand(1), None, ds.GetRasterBand(1),
                     sieve_px, 8)
    labels = ds.GetRasterBand(1).ReadAsArray()
    ds = None
    # Scale the leaf type grid up to the mask (per type, then the strongest
    # wins).
    best = winner = None
    for v in range(1, len(LEAF_TYPES) + 1):
        share = upscale((types == v).astype(numpy.uint8) * 255, n)
        if best is None:
            best, winner = share.copy(), numpy.full((n, n), v, numpy.uint8)
        else:
            stronger = share > best
            winner[stronger] = v
            best[stronger] = share[stronger]
    # label = leaf type + number of leaf types * density level
    labels *= winner + len(LEAF_TYPES) * levels
    del best, winner, share
    # GDAL >= 3.11 has vector support in "MEM", older versions use "Memory"
    vdrv = ogr.GetDriverByName("MEM")
    if vdrv is None or not vdrv.GetMetadataItem("DCAP_VECTOR"):
        vdrv = ogr.GetDriverByName("Memory")
    bsize = -(-n // blocks_per_side)
    wkbs, values = [], []
    for by in range(0, n, bsize):
        for bx in range(0, n, bsize):
            if UI.red_flag:
                return {}
            sub = labels[by:by + bsize, bx:bx + bsize]
            if not sub.any():
                continue
            bds = mem.Create("", sub.shape[1], sub.shape[0], 1, gdal.GDT_Byte)
            # geotransform in local metres, so no reprojection is needed later
            bds.SetGeoTransform((bx * kx / n, kx / n, 0, (n - by) * ky / n, 0,
                                 -ky / n))
            band = bds.GetRasterBand(1)
            band.WriteArray(sub)
            vds = vdrv.CreateDataSource("")
            layer = vds.CreateLayer("", geom_type=ogr.wkbPolygon)
            layer.CreateField(ogr.FieldDefn("v", ogr.OFTInteger))
            gdal.Polygonize(band, band, layer, 0, [])
            for feat in layer:
                wkbs.append(bytes(feat.GetGeometryRef().ExportToWkb()))
                values.append(feat.GetField(0))
            vds = bds = None
    polys = shapely.from_wkb(wkbs)
    # Smooth the pixel staircase
    tol = numpy.clip(simplify_factor * numpy.sqrt(shapely.area(polys)), 1.0,
                     simplify_max)
    polys = shapely.make_valid(
        shapely.simplify(polys, tol, preserve_topology=True))
    out = {(lt, d): [] for d in density_levels for lt in LEAF_TYPES}
    for g, v in zip(polys, values):
        level, lt = divmod(v - 1, len(LEAF_TYPES))
        out[(LEAF_TYPES[lt], density_levels[level])] += polygons_of(g)
    return out


################################################################################
# Reading other sceneries
################################################################################
def find_packs():
    """{kind: [pack folders]} in the Ortho4XP folder and the Custom Scenery
    folder of the config."""
    import O4_Config_Utils as CFG
    roots = [FNAMES.resource_path(".")]
    if getattr(CFG, "custom_scenery_dir", ""):
        roots.append(CFG.custom_scenery_dir)
    packs = {k: [] for k in PACK_PATTERNS}
    for root in roots:
        if not os.path.isdir(root):
            continue
        for name in sorted(os.listdir(root)):
            path = os.path.join(root, name)
            for kind, pattern in PACK_PATTERNS.items():
                if re.search(pattern, name, re.I) and os.path.isdir(path):
                    packs[kind].append(path)
    return packs


def tile_dsf(pack, lat, lon):
    f = os.path.join(pack, "Earth nav data", FNAMES.long_latlon(lat, lon)
                     + ".dsf")
    return f if os.path.exists(f) else None


def global_scenery_dsf(lat, lon):
    for src in (OVL.custom_overlay_src, OVL.custom_overlay_src_alternate):
        f = src and tile_dsf(src, lat, lon)
        if f:
            return f
    return None


def dsf_text_lines(dsf):
    """Lines of the DSF converted to text by DSFTool (7z DSFs uncompressed
    first). Temporary files are removed afterwards."""
    tmp = os.path.join(FNAMES.Tmp_dir, "forest_read")
    os.makedirs(FNAMES.Tmp_dir, exist_ok=True)
    with open(dsf, "rb") as f:
        packed = f.read(2) == b"7z"
    if packed:
        with open(tmp + ".dsf", "wb") as f:
            subprocess.run([OVL.unzip_cmd, "e", "-so", dsf], stdout=f,
                           stderr=subprocess.DEVNULL, env=UI.subprocess_env())
    subprocess.run([OVL.dsftool_cmd.strip(), "-dsf2text",
                    tmp + ".dsf" if packed else dsf, tmp + ".txt"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   env=UI.subprocess_env())
    try:
        with open(tmp + ".txt", errors="replace") as f:
            yield from f
    finally:
        for ext in (".dsf", ".txt", ".txt.elevation.raw",
                    ".txt.sea_level.raw"):
            if os.path.exists(tmp + ext):
                os.remove(tmp + ext)


def leaf_type(forest_def):
    """Leaf type of a forest definition (e.g. lib/g8/coni_tmp_sdry.for), None
    for other vegetation (orchards, shrubs...)."""
    base = forest_def.rsplit("/", 1)[-1]
    return next((lt for lt in LEAF_TYPES if base.startswith(lt)), None)


def read_dsf(dsf, lat, lon):
    """Area forests and road network of a DSF, in local metres:
    ({(forest def, density): [polygons]},
     [(network def index, subtype, points)], [network defs])"""
    kx, ky = metres_per_degree(lat)
    xy = lambda a, b: ((float(a) - lon) * kx, (float(b) - lat) * ky)
    pol_defs, net_defs, forests, segments = [], [], {}, []
    cur, rings, pts = None, [], []
    for line in dsf_text_lines(dsf):
        t = line.split()
        if not t:
            continue
        key = t[0]
        if key == "POLYGON_DEF":
            pol_defs.append(t[1])
        elif key == "NETWORK_DEF":
            net_defs.append(t[1])
        elif key == "BEGIN_POLYGON":
            d, density = pol_defs[int(t[1])], int(t[2])
            # area forests only (line/point forests have density >= 256)
            cur = (d, density) if d.endswith(".for") and density < 256 \
                else None
            rings = []
        elif cur and key == "BEGIN_WINDING":
            pts = []
        elif cur and key == "POLYGON_POINT":
            pts.append(xy(t[1], t[2]))
        elif cur and key == "END_WINDING":
            rings.append(pts)
        elif cur and key == "END_POLYGON":
            if len(rings[0]) > 2:
                forests.setdefault(cur, []).append(shapely.Polygon(
                    rings[0], [r for r in rings[1:] if len(r) > 2]))
            cur = None
        elif key.startswith("BEGIN_SEGMENT"):
            seg = (int(t[1]), int(t[2]), [xy(t[4], t[5])])
        elif key.startswith("SHAPE_POINT"):
            seg[2].append(xy(t[1], t[2]))
        elif key.startswith("END_SEGMENT"):
            seg[2].append(xy(t[2], t[3]))
            segments.append(seg)
    return forests, segments, net_defs


_net_widths = {}


def network_widths(net_def, pack, xplane_dir):
    """{subtype: drawn width in m} of a network definition, resolved through
    the pack's own library.txt first, then X-Plane's default libraries, as
    X-Plane does (e.g. simHeaven overrides lib/g10/roads_EU.net)."""
    libs = [pack] + sorted(
        os.path.join(xplane_dir, "Resources", "default scenery", d)
        for d in (os.listdir(os.path.join(xplane_dir, "Resources",
                                          "default scenery"))
                  if xplane_dir else []))
    net_file = os.path.join(pack, net_def)
    for lib in libs:
        lib_txt = os.path.join(lib, "library.txt")
        if not os.path.exists(lib_txt):
            continue
        with open(lib_txt, errors="replace") as f:
            for line in f:
                t = line.split()
                if len(t) >= 3 and t[0] == "EXPORT" and t[1] == net_def:
                    net_file = os.path.join(lib, t[2])
                    break
            else:
                continue
        break
    if net_file in _net_widths:
        return _net_widths[net_file]
    widths = {}
    if os.path.exists(net_file):
        road_type, draped, cur = {}, {}, None
        with open(net_file, errors="replace") as f:
            for line in f:
                t = line.split()
                if not t:
                    continue
                if t[0] == "ROAD_TYPE":
                    road_type[int(t[1])] = float(t[2])
                elif t[0] == "ROAD_DRAPED":
                    cur = int(t[2])
                    draped[cur] = []
                elif t[0] == "ROAD_DRAPE_CHOICE" and cur is not None:
                    draped[cur].append(int(t[2]))
                elif not t[0].startswith("#"):
                    cur = None
        for sub, choices in draped.items():
            w = [road_type[c] for c in choices if c in road_type]
            if w:
                widths[sub] = max(w)
    _net_widths[net_file] = widths
    return widths


def road_corridors(segments, net_defs, pack, xplane_dir):
    """Buffered road/rail/powerline corridors (local metres)."""
    widths = [network_widths(d, pack, xplane_dir) for d in net_defs]
    lines, half = [], []
    for d, sub, pts in segments:
        if len(pts) > 1:
            lines.append(shapely.LineString(pts))
            half.append(widths[d].get(sub, default_road_width) / 2
                        + road_margin)
    if not lines:
        return []
    return list(shapely.buffer(lines, half, quad_segs=2, cap_style="flat"))


################################################################################
# Forest polygons
################################################################################
def cut_corridors(polys, corridors):
    """Remove the corridors from the polygons, then the parts narrower than
    2 * min_width they leave (slivers, necks): those would self-intersect
    once DSF rounds the coordinates (~1-1.5 m)."""
    if not corridors or not polys:  # STRtree.query fails on an empty list
        return polys
    tree = shapely.STRtree(corridors)
    hits = {}
    for i, j in zip(*tree.query(polys, predicate="intersects")):
        hits.setdefault(i, []).append(j)
    out = [p for i, p in enumerate(polys) if i not in hits]
    cut = [shapely.make_valid(polys[i].difference(shapely.union_all(
        [corridors[j] for j in js]))) for i, js in hits.items()]
    cut = shapely.buffer(shapely.buffer(cut, -min_width, join_style="mitre"),
                         min_width, join_style="mitre")
    return out + [p for g in cut for p in polygons_of(g)]


def forest_def_names(leaf_defs, has_veglib):
    """POLYGON_DEF name for each leaf type."""
    if has_veglib:
        return {lt: "simheaven/forests/{}.for".format(lt) for lt in LEAF_TYPES}
    # X-Plane's own climate specific types, e.g. lib/g8/coni_tmp_sdry.for
    climate = next((d.split("_", 1)[1] for d in leaf_defs if "_" in d),
                   "tmp_sdry.for")
    return {lt: "lib/g8/{}_{}".format(lt, climate) for lt in LEAF_TYPES}


################################################################################
# Output
################################################################################
def write_dsf(lat, lon, layers):
    """Write [(POLYGON_DEF, density, [polygons in lon/lat])] as an overlay
    DSF with a whole-tile forest exclusion, compiled with DSFTool."""
    base = os.path.join(FNAMES.Tmp_dir, FNAMES.short_latlon(lat, lon)
                        + "_forests")
    os.makedirs(FNAMES.Tmp_dir, exist_ok=True)
    with open(base + ".txt", "w") as f:
        f.write("I\n800 written by Ortho4XP\nDSF2TEXT\n\n")
        for prop in ("sim/planet earth", "sim/overlay 1",
                     "sim/creation_agent Ortho4XP forest fill",
                     "sim/exclude_for {}/{}/{}/{}".format(lon, lat, lon + 1,
                                                         lat + 1),
                     "sim/west {}".format(lon), "sim/east {}".format(lon + 1),
                     "sim/north {}".format(lat + 1),
                     "sim/south {}".format(lat)):
            f.write("PROPERTY " + prop + "\n")
        defs = list(dict.fromkeys(name for name, _, _ in layers))
        for name in defs:
            f.write("POLYGON_DEF " + name + "\n")
        for name, density, polys in layers:
            idx = defs.index(name)
            for p in polys:
                text = ["BEGIN_POLYGON %d %d 2\n" % (idx, density)]
                for ring in (p.exterior, *p.interiors):
                    # DSF windings are not closed: skip the repeated point
                    text.append("BEGIN_WINDING\n" + "".join(
                        "POLYGON_POINT %.9f %.9f\n" % xy for xy in map(
                            tuple, shapely.get_coordinates(ring)[:-1]))
                        + "END_WINDING\n")
                text.append("END_POLYGON\n")
                f.write("".join(text))
    r = subprocess.run([OVL.dsftool_cmd.strip(), "-text2dsf", base + ".txt",
                        base + ".dsf"], stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, env=UI.subprocess_env())
    if r.returncode or not os.path.exists(base + ".dsf"):
        UI.lvprint(0, "   ERROR: DSFTool failed, text DSF kept in",
                   base + ".txt")
        UI.vprint(1, r.stdout.decode("utf-8", "replace"))
        return None
    dest = os.path.join(FNAMES.Forest_overlay_dir, "Earth nav data",
                        FNAMES.long_latlon(lat, lon) + ".dsf")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    shutil.move(base + ".dsf", dest)
    os.remove(base + ".txt")
    return dest


################################################################################
# Step
################################################################################
def build_forests(lat, lon):
    """Build the forest overlay of one tile. Returns the DSF path or None."""
    if UI.is_working:
        return None
    UI.is_working = 1
    UI.red_flag = 0
    timer = time.time()
    UI.logprint("Forest fill for tile lat=", lat, ", lon=", lon,
                ": starting.")
    UI.vprint(0, "\nForest fill for tile " + FNAMES.short_latlon(lat, lon)
              + " : \n--------\n")
    if not has_gdal:
        UI.exit_message_and_bottom_line("   ERROR: forest fill needs GDAL.")
        return None
    kx, ky = metres_per_degree(lat)

    def stage(msg):
        UI.vprint(1, "-> " + msg)
        return time.time()

    def took(t):
        UI.vprint(2, "    (%.0fs)" % (time.time() - t))

    stage("Finding source sceneries")
    import O4_Config_Utils as CFG
    packs = find_packs()

    def first_dsf(kind):
        return next(filter(None, (tile_dsf(p, lat, lon)
                                  for p in packs[kind])), None)

    defaults_dsf = first_dsf("overlays") or global_scenery_dsf(lat, lon)
    network_dsf = first_dsf("network") or defaults_dsf
    special_dsf = first_dsf("forests")
    has_veglib = bool(packs["veglib"])
    xplane_dir = (os.path.dirname(os.path.normpath(CFG.custom_scenery_dir))
                  if getattr(CFG, "custom_scenery_dir", "") else "")
    for label, f in (("Default forests", defaults_dsf),
                     ("Road network", network_dsf),
                     ("Orchards, shrubs, wetland...", special_dsf)):
        UI.vprint(1, "  ", label + ":", f or "NOT FOUND")
    UI.vprint(1, "   Vegetation library:",
              "simHeaven" if has_veglib else "X-Plane default")

    t = stage("Reading land cover")
    landcover = read_landcover(lat, lon)
    if landcover is False or UI.red_flag:
        UI.exit_message_and_bottom_line()
        return None
    if landcover is None:
        UI.exit_message_and_bottom_line("   No land cover here (ocean).")
        return None
    UI.vprint(1, "   Tree cover: %.1f%%" % (100 * (landcover == TREE).mean()))
    took(t)

    t = stage("Reading default forests, road network, other vegetation")
    pack_of = lambda dsf: os.path.dirname(os.path.dirname(
        os.path.dirname(dsf)))  # <pack>/Earth nav data/+XX+YYY/<tile>.dsf
    defaults, segs, ndefs = (read_dsf(defaults_dsf, lat, lon) if defaults_dsf
                             else ({}, [], []))
    if network_dsf != defaults_dsf:
        _, segs, ndefs = read_dsf(network_dsf, lat, lon)
    corridors = (road_corridors(segs, ndefs, pack_of(network_dsf), xplane_dir)
                 if network_dsf else [])
    leaf = {lt: [p for (d, _), v in defaults.items() if leaf_type(d) == lt
                 for p in v] for lt in LEAF_TYPES}
    leaf_defs = [d.rsplit("/", 1)[-1] for d, _ in defaults if leaf_type(d)]
    # simHeaven's non-forest vegetation (orchards, vineyards, shrubs,
    # wetland) is copied as is; our forests are kept out of it
    special = {k: v for k, v in (read_dsf(special_dsf, lat, lon)[0].items()
                                 if special_dsf else []) if not leaf_type(k[0])}
    del segs
    UI.vprint(1, "  ", sum(map(len, leaf.values())), "default forests,",
              len(corridors), "road segments,",
              sum(map(len, special.values())), "other vegetation areas")
    took(t)

    t = stage("Building the leaf type and density maps")
    types = leaf_type_map(leaf, lat, landcover.shape[0] // type_cell)
    levels = density_level_map(defaults, landcover, lat, lon)
    del leaf, defaults
    took(t)

    t = stage("Building forest polygons")
    forests = forest_polygons((landcover == TREE).astype(numpy.uint8), types,
                              levels, lat)
    del landcover, types, levels
    took(t)

    t = stage("Cutting roads and other vegetation out of the forests")
    cutters = corridors + list(shapely.make_valid(
        [p for v in special.values() for p in v]))
    for key in forests:
        polys = cut_corridors(forests[key], cutters)
        polys = [q for p in polys if p.area >= min_area
                 for q in split_polygon(p)]
        # splitting can leave slivers
        forests[key] = [p for p in polys if p.area >= min_area]
    area = {k: sum(p.area for p in v) for k, v in forests.items()}
    total = sum(area.values()) or 1
    UI.vprint(1, "  ", sum(map(len, forests.values())), "forest polygons,",
              ", ".join("%s %.0f%%" % (lt, 100 * sum(
                  area[(lt, d)] for d in density_levels) / total)
                        for lt in LEAF_TYPES))
    UI.vprint(1, "   Density:", ", ".join("%d: %.0f%%" % (d, 100 * sum(
        area[(lt, d)] for lt in LEAF_TYPES) / total) for d in density_levels))
    took(t)

    t = stage("Writing forest overlay DSF")
    to_deg = lambda c: numpy.column_stack((c[:, 0] / kx + lon,
                                           c[:, 1] / ky + lat))
    names = forest_def_names(leaf_defs, has_veglib)
    layers = [(names[lt], d, v) for (lt, d), v in forests.items()]
    layers += [(d, density, v) for (d, density), v in special.items()]
    dest = write_dsf(lat, lon, [
        (d, density, [orient(p, 1.0) for p in shapely.transform(
            numpy.array(v, dtype=object), to_deg)])
        for d, density, v in layers if v])
    if dest is None:
        UI.exit_message_and_bottom_line()
        return None
    UI.vprint(1, "   Written", dest,
              "(%s)" % UI.human_print(os.path.getsize(dest), "B"))
    took(t)
    UI.logprint("Forest fill for tile lat=", lat, ", lon=", lon,
                ": normal exit.")
    UI.timings_and_bottom_line(timer)
    return dest


################################################################################
if __name__ == "__main__":
    # Command line use (until the GUI button exists), from the Ortho4XP folder:
    #   python src\O4_Forest_Utils.py 54 25 [54 24 ...]
    import sys
    sys.path.append(FNAMES.Provider_dir)
    import O4_Config_Utils  # noqa: F401  loads Ortho4XP.cfg
    args = [int(a) for a in sys.argv[1:]]
    if not args or len(args) % 2:
        print("Usage: python src\\O4_Forest_Utils.py LAT LON [LAT LON ...]")
        sys.exit(1)
    UI.verbosity = 2
    for la, lo in zip(args[::2], args[1::2]):
        build_forests(la, lo)
