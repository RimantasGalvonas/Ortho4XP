"""Forest fill: build an overlay DSF with forest polygons from ESA WorldCover.

Phase 1 ("replace below simHeaven" setup): every WorldCover tree-cover area of
the tile becomes a forest polygon, and the DSF carries a whole-tile forest
exclusion so that the default X-Plane forests below it are hidden. Placed
under a forest pack with smart exclusions (e.g. simHeaven osm+autogen), that
pack's own forests win where it has them.

Output: yOrtho4XP_Forests/Earth nav data/<+XX+YYY>/<tile>.dsf

Land cover data: ESA WorldCover 10m 2021 v200 (CC BY 4.0, (c) ESA WorldCover
project / Contains modified Copernicus Sentinel data (2021)).
"""

import math
import os
import shutil
import struct
import subprocess
import time

import numpy
import requests
import shapely
from shapely.geometry import box
from shapely.geometry.polygon import orient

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
WORLDCOVER_TREE = 10  # "Tree cover" class
WORLDCOVER_RES = 12000  # pixels per degree (1/12000 deg ~ 10 m)

# Defaults (become config settings in phase 4)
default_min_area = 200.0  # m2, patches below this are dropped
default_simplify_max = 5.0  # m, max simplification tolerance (large patches)
default_density = 255  # 0-255, X-Plane default forests all use 255
default_exclude_below = True  # whole-tile forest exclusion
max_vertices_per_polygon = 4000  # bigger polygons are split
max_holes_per_polygon = 128  # DSF polygons allow at most 255 windings
blocks_per_side = 16  # vectorize in 1/16 degree blocks (~4x7 km here)


################################################################################
def worldcover_tile_name(lat, lon):
    """WorldCover tiles are 3x3 degrees, named after their SW corner."""
    la = 3 * math.floor(lat / 3)
    lo = 3 * math.floor(lon / 3)
    return "ESA_WorldCover_10m_2021_v200_{}{:02d}{}{:03d}_Map.tif".format(
        "N" if la >= 0 else "S", abs(la), "E" if lo >= 0 else "W", abs(lo)
    )


################################################################################
def get_worldcover_file(lat, lon):
    """Return the local path of the WorldCover tile, downloading if needed."""
    name = worldcover_tile_name(lat, lon)
    path = os.path.join(FNAMES.Landcover_dir, "WorldCover", name)
    if os.path.exists(path):
        UI.vprint(1, "   Recycling", name)
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    url = WORLDCOVER_URL + name
    UI.vprint(1, "   Downloading", url)
    try:
        r = requests.get(url, stream=True, timeout=60)
    except Exception as e:
        UI.lvprint(0, "   ERROR: could not reach WorldCover server:", e)
        return None
    if r.status_code == 404:
        # WorldCover has no tiles over open ocean
        UI.vprint(1, "   No WorldCover tile here (open water).")
        return ""
    if r.status_code != 200:
        UI.lvprint(0, "   ERROR: WorldCover download failed, HTTP",
                   r.status_code)
        return None
    total = int(r.headers.get("content-length", 0))
    done = 0
    last_pct = -1
    with open(path + ".part", "wb") as f:
        for chunk in r.iter_content(chunk_size=1 << 20):
            if UI.red_flag:
                f.close()
                os.remove(path + ".part")
                return None
            f.write(chunk)
            done += len(chunk)
            if total:
                pct = int(100 * done / total)
                UI.progress_bar(1, pct)
                if pct // 10 != last_pct // 10:
                    UI.vprint(2, "     ", pct, "%")
                last_pct = pct
    if total and done != total:
        os.remove(path + ".part")
        UI.lvprint(0, "   ERROR: WorldCover download incomplete.")
        return None
    os.replace(path + ".part", path)
    return path


################################################################################
def read_tree_mask(wc_file, lat, lon):
    """Return (dataset, band) of an in-memory uint8 raster: 1 = tree cover,
    covering exactly the 1x1 degree tile."""
    src = gdal.Open(wc_file)
    gt = src.GetGeoTransform()
    xoff = int(round((lon - gt[0]) / gt[1]))
    yoff = int(round((lat + 1 - gt[3]) / gt[5]))
    n = int(round(1 / gt[1]))
    data = src.GetRasterBand(1).ReadAsArray(xoff, yoff, n, n)
    src = None
    mask = (data == WORLDCOVER_TREE).astype(numpy.uint8)
    del data
    ds = gdal.GetDriverByName("MEM").Create("", n, n, 1, gdal.GDT_Byte)
    ds.SetGeoTransform((lon, 1 / n, 0, lat + 1, 0, -1 / n))
    ds.SetProjection(
        'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,'
        '298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",'
        '0.0174532925199433],AUTHORITY["EPSG","4326"]]'
    )
    band = ds.GetRasterBand(1)
    band.WriteArray(mask)
    return ds, band, float(mask.mean())


################################################################################
def metres_per_degree(lat):
    """(kx, ky) metres per degree of longitude/latitude at the tile middle."""
    phi = math.radians(lat + 0.5)
    ky = 111132.92 - 559.82 * math.cos(2 * phi) + 1.175 * math.cos(4 * phi)
    kx = 111412.84 * math.cos(phi) - 93.5 * math.cos(3 * phi)
    return kx, ky


################################################################################
def split_polygon(poly, max_vertices, max_holes=None):
    """Recursively halve polygons with too many vertices or holes."""
    if max_holes is None:
        max_holes = max_holes_per_polygon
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
    out = []
    for h in halves:
        part = shapely.make_valid(poly.intersection(h))
        for p in getattr(part, "geoms", [part]):
            if p.geom_type == "Polygon" and not p.is_empty:
                out.extend(split_polygon(p, max_vertices))
            elif p.geom_type == "MultiPolygon":
                for q in p.geoms:
                    out.extend(split_polygon(q, max_vertices))
    return out


################################################################################
def build_forest_polygons(band, lat, lon, min_area, simplify_max):
    """Turn the tree mask into cleaned forest polygons in lon/lat."""
    kx, ky = metres_per_degree(lat)
    n = band.XSize
    pixel_area = (kx / n) * (ky / n)
    # 1. Remove isolated specks and pinholes smaller than about min_area
    #    (and at least 2 pixels, single pixels are mostly noise)
    sieve_px = max(2, int(math.ceil(min_area / pixel_area)))
    UI.vprint(1, "   Removing patches/holes smaller than", sieve_px,
              "pixels (%.0f m2)" % (sieve_px * pixel_area))
    gdal.SieveFilter(band, None, band, sieve_px, 8)
    if UI.red_flag:
        return []
    # 2. Raster -> vector, block by block: one connected forest network can
    #    otherwise become a single polygon with millions of points and
    #    thousands of holes, which is extremely slow to simplify and far
    #    beyond what a DSF polygon may hold.
    UI.vprint(1, "   Vectorizing tree cover")
    t = time.time()
    # GDAL >= 3.11 has vector support in "MEM", older versions use "Memory"
    drv = ogr.GetDriverByName("MEM")
    if drv is None or not drv.GetMetadataItem("DCAP_VECTOR"):
        drv = ogr.GetDriverByName("Memory")
    mask = band.ReadAsArray()
    bsize = max(1, n // blocks_per_side)
    wkbs = []
    nblocks = blocks_per_side * blocks_per_side
    for bi, (by, bx) in enumerate(
            (by, bx) for by in range(0, n, bsize) for bx in range(0, n, bsize)):
        if UI.red_flag:
            return []
        sub = mask[by:by + bsize, bx:bx + bsize]
        if not sub.any():
            continue
        h, w = sub.shape
        bds = gdal.GetDriverByName("MEM").Create("", w, h, 1, gdal.GDT_Byte)
        bds.SetGeoTransform((lon + bx / n, 1 / n, 0, lat + 1 - by / n, 0,
                             -1 / n))
        bband = bds.GetRasterBand(1)
        bband.WriteArray(sub)
        vds = drv.CreateDataSource("forests")
        layer = vds.CreateLayer("forests", geom_type=ogr.wkbPolygon)
        layer.CreateField(ogr.FieldDefn("v", ogr.OFTInteger))
        gdal.Polygonize(bband, bband, layer, 0, [], callback=None)
        wkbs.extend(bytes(feat.GetGeometryRef().ExportToWkb())
                    for feat in layer)
        vds = bds = None
        UI.progress_bar(1, int(100 * (bi + 1) / nblocks))
    del mask
    UI.vprint(2, "    (vectorized in %.0fs)" % (time.time() - t))
    if not wkbs:
        return []
    polys = shapely.from_wkb(wkbs)
    del wkbs
    UI.vprint(1, "   ", len(polys), "raw patches")
    # 3. Work in local metres so tolerances and areas are in m / m2
    to_m = lambda c: numpy.column_stack(((c[:, 0] - lon) * kx,
                                         (c[:, 1] - lat) * ky))
    to_deg = lambda c: numpy.column_stack((c[:, 0] / kx + lon,
                                           c[:, 1] / ky + lat))
    polys = shapely.transform(polys, to_m)
    t = time.time()
    # 4. Smooth the pixel staircase: simplification tolerance grows with the
    #    patch size so small groups of trees keep their shape
    areas = shapely.area(polys)
    tol = numpy.clip(0.05 * numpy.sqrt(areas), 1.0, simplify_max)
    polys = shapely.simplify(polys, tol, preserve_topology=True)
    polys = shapely.make_valid(polys)
    UI.vprint(2, "    (simplified in %.0fs)" % (time.time() - t))
    t = time.time()
    # 5. Explode, drop slivers / tiny patches, split huge polygons
    out = []
    for g in polys:
        for p in getattr(g, "geoms", [g]):
            if p.geom_type == "MultiPolygon":
                parts = list(p.geoms)
            elif p.geom_type == "Polygon":
                parts = [p]
            else:
                continue  # lines/points from make_valid
            for q in parts:
                if q.area < min_area:
                    continue
                out.extend(split_polygon(q, max_vertices_per_polygon))
    UI.vprint(1, "   ", len(out), "forest polygons after cleaning")
    UI.vprint(2, "    (cleaned/split in %.0fs)" % (time.time() - t))
    t = time.time()
    # 6. Back to degrees, clip to tile, enforce X-Plane winding
    #    (outer ring counter-clockwise, holes clockwise)
    tile = box(lon, lat, lon + 1, lat + 1)
    result = []
    for p in shapely.transform(numpy.array(out, dtype=object), to_deg):
        if not tile.contains(p):
            p = shapely.make_valid(p.intersection(tile))
        for q in getattr(p, "geoms", [p]):
            # area check again: splitting/clipping can leave slivers
            if (q.geom_type == "Polygon" and not q.is_empty
                    and q.area * kx * ky >= min_area):
                result.append(orient(q, 1.0))
    UI.vprint(2, "    (clipped/oriented in %.0fs)" % (time.time() - t))
    return result


################################################################################
def global_scenery_dsf(lat, lon):
    for src in (OVL.custom_overlay_src, OVL.custom_overlay_src_alternate):
        if not src:
            continue
        f = os.path.join(src, "Earth nav data",
                         FNAMES.long_latlon(lat, lon) + ".dsf")
        if os.path.exists(f):
            return f
    return None


################################################################################
def read_dsf_bytes(dsf_file):
    """Return the raw bytes of a DSF, uncompressing 7z in memory."""
    with open(dsf_file, "rb") as f:
        head = f.read(2)
    if head == b"7z":
        r = subprocess.run([OVL.unzip_cmd, "e", "-so", dsf_file],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                           env=UI.subprocess_env())
        return r.stdout
    with open(dsf_file, "rb") as f:
        return f.read()


################################################################################
def dsf_polygon_defs(data):
    """List of POLYGON_DEF names stored in a DSF (binary)."""
    p = 12
    while p < len(data) - 16:
        hdr = data[p:p + 4]
        size = struct.unpack("<I", data[p + 4:p + 8])[0]
        if hdr == b"NFED":
            q = p + 8
            while q < p + size:
                sub = data[q:q + 4]
                sub_size = struct.unpack("<I", data[q + 4:q + 8])[0]
                if sub == b"YLOP":
                    return [x.decode("ascii", "replace")
                            for x in data[q + 8:q + sub_size].split(b"\0")
                            if x]
                q += sub_size
        if size < 8:
            break
        p += size
    return []


################################################################################
def choose_forest_def(lat, lon):
    """Pick a forest type that suits the tile's climate, taken from the forest
    definitions X-Plane's own Global Scenery uses for this tile."""
    dsf = global_scenery_dsf(lat, lon)
    defs = []
    if dsf:
        try:
            defs = [d for d in dsf_polygon_defs(read_dsf_bytes(dsf))
                    if d.endswith(".for")]
        except Exception as e:
            UI.vprint(1, "   WARNING: could not read", dsf, ":", e)
    for pref in ("/mixed_", "/broad_", "/coni_"):
        for d in defs:
            if pref in d and "_sp_" not in d:
                return d
    if defs:
        return defs[0]
    UI.vprint(1, "   WARNING: no forest type found in Global Scenery for",
              "this tile, using lib/g8/mixed_tmp_sdry.for")
    return "lib/g8/mixed_tmp_sdry.for"


################################################################################
def write_forest_dsf(lat, lon, polygons, forest_def, density, exclude_below):
    """Write the polygons as a text DSF and compile it with DSFTool."""
    base = FNAMES.short_latlon(lat, lon) + "_forests"
    txt = os.path.join(FNAMES.Tmp_dir, base + ".txt")
    dsf_tmp = os.path.join(FNAMES.Tmp_dir, base + ".dsf")
    os.makedirs(FNAMES.Tmp_dir, exist_ok=True)
    with open(txt, "w") as f:
        f.write("I\n800 written by Ortho4XP\nDSF2TEXT\n\n")
        f.write("PROPERTY sim/planet earth\n")
        f.write("PROPERTY sim/overlay 1\n")
        f.write("PROPERTY sim/creation_agent Ortho4XP forest fill\n")
        if exclude_below:
            f.write("PROPERTY sim/exclude_for {}/{}/{}/{}\n".format(
                lon, lat, lon + 1, lat + 1))
        f.write("PROPERTY sim/west {}\n".format(lon))
        f.write("PROPERTY sim/east {}\n".format(lon + 1))
        f.write("PROPERTY sim/north {}\n".format(lat + 1))
        f.write("PROPERTY sim/south {}\n".format(lat))
        f.write("\nPOLYGON_DEF {}\n\n".format(forest_def))
        for p in polygons:
            f.write("BEGIN_POLYGON 0 {} 2\n".format(density))
            for ring in (p.exterior, *p.interiors):
                f.write("BEGIN_WINDING\n")
                # DSF windings are not closed: drop the repeated last point
                for x, y in ring.coords[:-1]:
                    f.write("POLYGON_POINT {:.9f} {:.9f}\n".format(x, y))
                f.write("END_WINDING\n")
            f.write("END_POLYGON\n")
    UI.vprint(1, "   Converting to binary DSF")
    r = subprocess.run([OVL.dsftool_cmd.strip(), "-text2dsf", txt, dsf_tmp],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       env=UI.subprocess_env())
    for line in r.stdout.decode("utf-8", "replace").splitlines():
        UI.vprint(2, "     " + line)
    if r.returncode or not os.path.exists(dsf_tmp):
        UI.lvprint(0, "   ERROR: DSFTool failed, text DSF kept in", txt)
        return None
    dest_dir = os.path.join(FNAMES.Forest_overlay_dir, "Earth nav data",
                            FNAMES.round_latlon(lat, lon))
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, FNAMES.short_latlon(lat, lon) + ".dsf")
    shutil.move(dsf_tmp, dest)
    if UI.cleaning_level:
        os.remove(txt)
    return dest


################################################################################
def save_preview(band, polygons, lat, lon, size=2048):
    """PNG overview: grey = WorldCover tree cover, green = forest polygons."""
    from PIL import Image, ImageDraw
    n = band.XSize
    step = n // size
    small = band.ReadAsArray(buf_xsize=size, buf_ysize=size)
    img = Image.new("RGB", (size, size), (235, 230, 220))
    img.paste((150, 150, 150), mask=Image.fromarray(small * 255))
    draw = ImageDraw.Draw(img)
    sx = sy = size
    for p in polygons:
        pts = [((x - lon) * sx, (lat + 1 - y) * sy) for x, y in
               p.exterior.coords]
        if len(pts) > 2:
            draw.polygon(pts, fill=(40, 140, 40), outline=(0, 70, 0))
        for hole in p.interiors:
            pts = [((x - lon) * sx, (lat + 1 - y) * sy) for x, y in
                   hole.coords]
            if len(pts) > 2:
                draw.polygon(pts, fill=(235, 230, 220))
    out_dir = os.path.join(FNAMES.Forest_overlay_dir, "Previews")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, FNAMES.short_latlon(lat, lon) + ".png")
    img.save(out)
    return out


################################################################################
def build_forests(lat, lon, min_area=None, simplify_max=None, density=None,
                  exclude_below=None, forest_def=None, preview=True):
    """Step: Fill forests for one tile. Returns the DSF path or None."""
    min_area = default_min_area if min_area is None else min_area
    simplify_max = default_simplify_max if simplify_max is None \
        else simplify_max
    density = default_density if density is None else density
    exclude_below = default_exclude_below if exclude_below is None \
        else exclude_below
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
    UI.vprint(1, "-> Getting ESA WorldCover land cover")
    wc_file = get_worldcover_file(lat, lon)
    if wc_file is None:
        UI.exit_message_and_bottom_line()
        return None
    if wc_file == "":
        UI.exit_message_and_bottom_line("   Nothing to do for this tile.")
        return None
    UI.vprint(1, "-> Reading tree cover")
    ds, band, tree_share = read_tree_mask(wc_file, lat, lon)
    UI.vprint(1, "   Tree cover: %.1f%% of the tile" % (100 * tree_share))
    UI.vprint(1, "-> Building forest polygons")
    polygons = build_forest_polygons(band, lat, lon, min_area, simplify_max)
    if UI.red_flag:
        UI.exit_message_and_bottom_line()
        return None
    if forest_def is None:
        forest_def = choose_forest_def(lat, lon)
    UI.vprint(1, "   Forest type:", forest_def, " density:", density)
    UI.vprint(1, "-> Writing forest overlay DSF")
    dest = write_forest_dsf(lat, lon, polygons, forest_def, density,
                            exclude_below)
    if dest is None:
        UI.exit_message_and_bottom_line()
        return None
    UI.vprint(1, "   Written", dest,
              "(%s)" % UI.human_print(os.path.getsize(dest), "B"))
    if preview:
        UI.vprint(1, "-> Saving preview")
        UI.vprint(1, "  ", save_preview(band, polygons, lat, lon))
    ds = None
    UI.logprint("Forest fill for tile lat=", lat, ", lon=", lon,
                ": normal exit.")
    UI.timings_and_bottom_line(timer)
    return dest


################################################################################
if __name__ == "__main__":
    # Command line use (until the GUI button exists), from the Ortho4XP folder:
    #   python src\O4_Forest_Utils.py 54 25 [54 24 ...]
    import sys
    os.chdir(FNAMES.resource_path("."))
    sys.path.append(FNAMES.Provider_dir)
    import O4_Config_Utils  # noqa: F401  loads Ortho4XP.cfg (overlay src...)
    args = [int(a) for a in sys.argv[1:]]
    if not args or len(args) % 2:
        print("Usage: python src\\O4_Forest_Utils.py LAT LON [LAT LON ...]")
        sys.exit(1)
    for la, lo in zip(args[::2], args[1::2]):
        build_forests(la, lo)
