"""
Verify live Earth Engine access through the app's adapter.

Usage (PowerShell):
    $env:EE_PROJECT = "hackcore-502412"
    $env:EE_AUTH = "gcloud"          # reuse gcloud login (bypasses blocked OAuth)
    python verify_ee.py

Prints whether NDVI came from live Sentinel-2 ('gee-sentinel2') or the mock fallback,
and shows the initialization error if EE isn't ready yet (e.g., project not registered).
"""

from app import adapters

# A field near Ludhiana, Punjab (kharif rice belt) — change as needed.
LAT, LON = 30.9, 75.85

ok = adapters._ee_init()
print("EE initialized:", ok)
if not ok:
    print("EE init error:", adapters._EE_STATE.get("error", "unknown"))

result = adapters.get_ndvi(LAT, LON)
print("NDVI source :", result["source"])
print("NDVI current:", result["ndvi"])
print("NDVI series :", result.get("series"))
if result["source"].startswith("gee"):
    print("scenes used :", result.get("scenes"))
    print("\n[OK] LIVE Sentinel-2 NDVI is working.")
else:
    print("\n[INFO] Using mock fallback. If EE init failed with 'not registered',")
    print("       complete registration at the EE configuration page, then re-run.")
