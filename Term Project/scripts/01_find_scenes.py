"""List Landsat 8/9 Collection 2 Level-2 scenes over the study area.

Source: Microsoft Planetary Computer open STAC API (no login needed).
"""
import planetary_computer as pc
from pystac_client import Client

BBOX = [72.90, 33.45, 73.25, 33.80]          # W, S, E, N  (same AOI as the Earth Engine script)
DATES = "2026-05-01/2026-06-30"

catalog = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace)
search = catalog.search(collections=["landsat-c2-l2"], bbox=BBOX, datetime=DATES)
items = [i for i in search.items() if i.properties.get("platform") in ("landsat-8", "landsat-9")]
items.sort(key=lambda i: i.datetime)

print(len(items), "Landsat 8/9 items intersect the AOI")
for it in items:
    p = it.properties
    print(it.id, p["datetime"][:10], p["platform"],
          "cloud", p.get("eo:cloud_cover"), "epsg", p.get("proj:epsg"),
          "path/row", p.get("landsat:wrs_path"), p.get("landsat:wrs_row"))

if items:
    print("assets:", sorted(items[0].assets))
    print("lwir11 raster:bands:", items[0].assets["lwir11"].extra_fields.get("raster:bands"))
    print("qa_pixel raster:bands:", items[0].assets["qa_pixel"].extra_fields.get("raster:bands"))
