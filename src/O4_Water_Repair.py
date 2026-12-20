"""Repair inland water areas that are cut at the tile edge in cached OSM data.

Some prebuilt OSM packs drop the members of a water multipolygon that lie
outside the tile, so Ortho4XP cannot close it and silently leaves the lake or
river out (it becomes land). Here the shorelines inside the tile and the tile
edge split the tile into faces (only the shoreline pieces that are not closed
rings; complete rings, e.g. islands, are added back afterwards); faces on
either side of a shoreline alternate between water and land, so only two
colourings are possible. The water one
is picked from the tile's own data: roads (bridges excluded) and streams lie
on land; failing that, a narrow river-like strip is water. Areas where none
of this is clear are skipped, i.e. left out as before.
"""

import bz2
import os
import re

import numpy
import shapely
from shapely import ops
from shapely.geometry import LineString, box

import O4_File_Names as FNAMES
import O4_Geo_Utils as GEO
import O4_UI_Utils as UI

STREAMS = {"stream", "ditch", "drain", "brook"}
clear_ratio = 0.1  # water side has at most this fraction of the land density
min_evidence = 2000.0  # m of roads/streams needed on the land side
river_width = 1500.0  # m, mean width below which a strip counts as a river

_node = re.compile(r'<node id="(-?\d+)"[^>]*? lat="([-\d.]+)" lon="([-\d.]+)"')
_way = re.compile(r'<way id="(-?\d+)"(.*?)</way>', re.S)
_rel = re.compile(r'<relation id="(-?\d+)"(.*?)</relation>', re.S)
_nd = re.compile(r'<nd ref="(-?\d+)"')
_tag = re.compile(r'<tag k="([^"]+)" v="([^"]*)"')
_member = re.compile(r'<member type="way" ref="(-?\d+)" role="(\w*)"')


def read_osm(path, lat, lon):
    """({way id: (LineString in tile coordinates, tags)}, [(tags, members)])
    of a cached OSM file, members being [(way id, role)]."""
    if not os.path.exists(path):
        return {}, []
    with bz2.open(path, "rt", encoding="utf-8") as f:
        text = f.read()
    nodes = {i: (float(lo) - lon, float(la) - lat)
             for i, la, lo in _node.findall(text)}
    ways = {}
    for i, body in _way.findall(text):
        pts = [nodes[n] for n in _nd.findall(body) if n in nodes]
        if len(pts) > 1:
            ways[i] = (LineString(pts), dict(_tag.findall(body)))
    rels = [(dict(_tag.findall(body)), _member.findall(body))
            for _, body in _rel.findall(text)]
    return ways, rels


def is_water(tags):
    return (tags.get("natural") == "water"
            or tags.get("waterway") == "riverbank")


def two_colourings(lines):
    """The faces the lines cut the tile into, and for each face its colour
    (0/1) such that neighbouring faces differ; None if that is impossible."""
    tile = box(0, 0, 1, 1)
    cut = ops.unary_union([l.intersection(tile) for l in lines]
                          + [tile.boundary])
    faces = list(ops.polygonize(cut))
    if len(faces) < 2:
        return None, None
    shores = ops.unary_union(lines)
    tree = shapely.STRtree(faces)
    colour = [None] * len(faces)
    for start in range(len(faces)):
        if colour[start] is not None:
            continue
        colour[start], todo = 0, [start]
        while todo:
            i = todo.pop()
            for j in tree.query(faces[i]):
                shared = faces[i].boundary.intersection(faces[j].boundary)
                if j == i or shared.length == 0:
                    continue
                if shared.intersection(shores).length < 0.5 * shared.length:
                    continue  # touching along the tile edge only
                if colour[j] is None:
                    colour[j] = 1 - colour[i]
                    todo.append(j)
                elif colour[j] == colour[i]:
                    return None, None
    return faces, colour


def clipped(lines):
    """Array of the parts of the lines inside the tile."""
    parts = shapely.intersection(numpy.array(lines, dtype=object),
                                 box(0, 0, 1, 1))
    return parts[~shapely.is_empty(parts)]


def pick_water(faces, colour, roads, streams, lat):
    """The water side as a (Multi)Polygon, or None if unclear."""
    sides = [ops.unary_union([f for f, c in zip(faces, colour) if c == k])
             for k in (0, 1)]
    for lines in (roads, streams):
        total = shapely.length(lines).sum()
        shapely.prepare(sides[0])
        hit = lines[shapely.intersects(lines, sides[0])]
        length0 = shapely.length(shapely.intersection(hit, sides[0])).sum()
        density = [length0 / sides[0].area, (total - length0) / sides[1].area]
        for k in (0, 1):  # k: candidate water side
            on_land = total - length0 if k == 0 else length0
            if (on_land * GEO.lat_to_m >= min_evidence
                    and density[k] <= clear_ratio * density[1 - k]):
                return sides[k]
    # mean width = 2 area / perimeter, in metres
    kx, ky = GEO.lon_to_m(lat + 0.5), GEO.lat_to_m
    width = [2 * s.area * kx * ky / max(s.length * (kx + ky) / 2, 1e-9)
             for s in sides]
    narrow = [k for k in (0, 1) if width[k] < river_width]
    if len(narrow) == 1:
        return sides[narrow[0]]
    return None


def repaired_water(lat, lon):
    """Water areas of the cached OSM data that Ortho4XP cannot close, closed
    along the tile edge, in tile coordinates (lon - lon0, lat - lat0)."""
    ways, rels = read_osm(FNAMES.osm_cached(lat, lon, "water"), lat, lon)
    broken = []
    for tags, members in rels:
        if not (tags.get("type") == "multipolygon" and is_water(tags)):
            continue
        parts = {}  # role: merged line pieces
        for role in ("outer", "inner"):
            lines = [ways[w][0] for w, r in members if w in ways and r == role]
            merged = ops.linemerge(lines) if lines else None
            parts[role] = ([] if merged is None or merged.is_empty
                           else list(getattr(merged, "geoms", [merged])))
        open_parts = [p for v in parts.values() for p in v if not p.is_ring]
        if not open_parts:
            continue  # Ortho4XP handles it
        if not any(p.intersects(box(0, 0, 1, 1)) for p in open_parts):
            continue
        name = tags.get("name", "unnamed")
        if any(0 < x < 1 and 0 < y < 1 for p in open_parts
               for x, y in (p.coords[0], p.coords[-1])):
            UI.vprint(1, "      Skipped (shoreline missing inside the tile):",
                      name)
            continue
        rings = {r: ops.unary_union([shapely.Polygon(p) for p in v
                                     if p.is_ring])
                 for r, v in parts.items()}
        broken.append((name, open_parts, rings))
    if not broken:
        return []
    UI.vprint(1, "    * Repairing", len(broken),
              "water area(s) cut at the tile edge.")
    road_ways, _ = read_osm(FNAMES.osm_cached(lat, lon, "big_roads"), lat, lon)
    roads = clipped([l for l, t in road_ways.values()
                     if "bridge" not in t and "highway" in t])
    streams = clipped([l for l, t in ways.values()
                       if t.get("waterway") in STREAMS])
    out = []
    for name, open_parts, rings in broken:
        faces, colour = two_colourings(open_parts)
        water = (pick_water(faces, colour, roads, streams, lat)
                 if faces else None)
        if water is None or water.is_empty:
            UI.vprint(1, "      Skipped (unclear which side is water):", name)
            continue
        water = shapely.make_valid(water.union(rings["outer"]).difference(
            rings["inner"]).intersection(box(0, 0, 1, 1)))
        UI.vprint(2, "      Repaired:", name)
        out += [p for p in getattr(water, "geoms", [water]) if p.area]
    return out
