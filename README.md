# Ortho4XP (RimantasGalvonas fork)

Based on [shred86's Ortho4XP](https://github.com/shred86/Ortho4XP). Refer to it for installation, usage and all other documentation.

Everything added here is vibecoded with Claude and has only been tested on X-Plane 11. Use at your own risk.

## What this adds

- **Forest fill:** builds a forest overlay from ESA WorldCover 2021 tree cover. Run it with the "Fill Forests" button, the batch build option, or All in one. It writes to `yOrtho4XP_Forests`, which goes below Global Airports and above `yOrtho4XP_Overlays` in the scenery order.
  - Made to replace simHeaven X-World's forests. Disable the `7-forests` packs if you use them. Their orchards, shrubs and wetland are copied over, and simHeaven's vegetation library and `8-network` roads are used if installed.
  - Also works without simHeaven, using X-Plane's default forest types and roads.
- **Inland water repair:** restores lakes and rivers that some OSM data drops at the tile edge.
- **Sonny's elevation data:** adds [Sonny's LiDAR DTM 1"](https://sonny.4lima.de) (Europe, CC BY 4.0) as a `custom_dem` option.
- **sdoamy's OSM data:** adds [sdoamy's preprocessed OSM data](https://forums.x-plane.org/forums/topic/351585-i-made-an-experimental-processing-of-osm-data-not-relying-on-overpass-servers/) as an alternative to Overpass servers, used by default.
- **X-Plane 11:** fixes an incompatibility with X-Plane 11 in how water is handled, and sets XP11 as the default target.
