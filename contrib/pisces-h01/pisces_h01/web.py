"""A fixed public reading list. No identity data, user arguments, cookies, proxies or redirects."""
import concurrent.futures
from datetime import datetime, timezone
import http.client
import os
import ssl

from .codec import (array, canonical, fields, millis, number, one, parse, require, timestamp)

# Only public data from fixed sites. Weather is an arbitrary city, never a user's location.
SOURCES = {
    "geomagnetic": ("services.swpc.noaa.gov", "/products/noaa-planetary-k-index.json"),
    "seismic": ("earthquake.usgs.gov", "/earthquakes/feed/v1.0/summary/2.5_day.geojson"),
    "weather": ("api.open-meteo.com",
                "/v1/forecast?latitude=64.15&longitude=-21.94&current=temperature_2m,wind_speed_10m"),
}
DESCRIPTIONS = {
    "geomagnetic": "NOAA SWPC. UTC ms, planetary Kp, contributing station count.",
    "seismic": "USGS catalog. Up to 12 reported earthquakes. UTC ms, magnitude, latitude, longitude, depth km.",
    "weather": "Open-Meteo (CC BY 4.0). Reykjavik model estimate. UTC ms, degrees C, wind km/h.",
}
BOUNDS = {"geomagnetic": [(0, 9.1), (0, 100)], "seismic": [(-4, 12), (-90, 90), (-180, 180), (-20, 1000)],
          "weather": [(-120, 80), (0, 600)]}


def endpoint(key):
    host, path = SOURCES[one(key, SOURCES)]
    return "https://"+host+path


def utc(s):
    require(type(s) is str and len(s) <= 35, "timestamp")
    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return timestamp(int(dt.timestamp()*1000))


def validated(items):
    seen = set()
    for obj in array(items, len(SOURCES)):
        fields(obj, ("source", "url", "description", "fetched_ms", "samples"))
        k = one(obj["source"], SOURCES)
        require(k not in seen and obj["url"] == endpoint(k) and obj["description"] == DESCRIPTIONS[k],
                "source")
        seen.add(k)
        fetched = timestamp(obj["fetched_ms"])
        for row in array(obj["samples"], 1 if k == "weather" else 12, 1):
            require(type(row) is list and len(row) == len(BOUNDS[k])+1, "columns")
            number(row[0], 0, fetched+3600000, integer=True)
            for cell, limits in zip(row[1:], BOUNDS[k], strict=True):
                number(cell, *limits)
    return items


def normalize(key, doc, now):
    if key == "geomagnetic":
        require(doc[0][:4] == ["time_tag", "Kp", "a_running", "station_count"], "columns")
        data = [[utc(i[0]), float(i[1]), int(i[3])] for i in doc[1:][-12:] if i[1] is not None]
    elif key == "seismic":
        require(doc["type"] == "FeatureCollection", "features")
        data = []
        for f in doc["features"][:12]:
            p, g = f["properties"], f["geometry"]
            if p["type"] == "earthquake" and g["type"] == "Point" and p["mag"] is not None:
                lon, lat, depth = g["coordinates"]
                data.append([p["time"], p["mag"], lat, lon, depth])
    else:
        one(key, ("weather",))
        obj = doc["current"]
        u = doc["current_units"]
        require(u["temperature_2m"] == "°C" and u["wind_speed_10m"] == "km/h"
                and doc["utc_offset_seconds"] == 0, "units")
        data = [[utc(obj["time"]), obj["temperature_2m"], obj["wind_speed_10m"]]]
    return validated([dict(source=key, description=DESCRIPTIONS[key], url=endpoint(key),
                           fetched_ms=now, samples=data)])[0]


def fetch(key):
    host, path = SOURCES[one(key, SOURCES)]
    c = http.client.HTTPSConnection(host, timeout=7, context=ssl.create_default_context())
    try:
        c.request("GET", path, headers={"Accept": "application/json", "Accept-Encoding": "identity",
                                        "User-Agent": "Pisces-Public-Reader/1.0"})
        res = c.getresponse()
        require(res.status == 200 and res.getheader("Content-Encoding","identity") == "identity"
                and res.getheader("Content-Type","").partition(";")[0].strip().lower() in
                ("application/json", "application/geo+json"), "response")
        doc = parse(res.read(524289), 524288)
        return normalize(key, doc, millis())
    finally:
        c.close()


def collect():
    """Unprivileged isolated process. Omitted sources are unavailable, never negative observations."""
    require(os.geteuid() and os.environ.get("HOME") == "/nonexistent", "reader_account")
    result = []
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for future in [pool.submit(fetch, k) for k in SOURCES]:
            try:
                result.append(future.result())
            except Exception:
                continue
    return validated(result)
