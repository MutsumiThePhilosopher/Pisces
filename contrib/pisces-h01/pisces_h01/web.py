"""A fixed public reading list. No identity data, user arguments, cookies, proxies or redirects."""
import concurrent.futures
from datetime import datetime, timezone
import http.client
import os
import re
import ssl

from . import science
from .codec import (array, fields, millis, number, one, parse, require, timestamp)

# Only public data from fixed sites. Weather is an arbitrary city, never a user's location.
SOURCES = {
    "science": ("www.nasa.gov", "/feed/"),
    "geomagnetic": ("services.swpc.noaa.gov", "/products/noaa-planetary-k-index.json"),
    "seismic": ("earthquake.usgs.gov", "/earthquakes/feed/v1.0/summary/2.5_day.geojson"),
    "weather": ("api.open-meteo.com",
                "/v1/forecast?latitude=64.15&longitude=-21.94&current=temperature_2m,wind_speed_10m"),
}
DESCRIPTIONS = {
    "science": "NASA news feed. Up to three untrusted excerpts. Publication times are UTC ms.",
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
        require(isinstance(obj, dict), "source")
        k = one(obj.get("source"), SOURCES)
        label = "articles" if k == "science" else "samples"
        fields(obj, ("source", "url", "description", "fetched_ms", label))
        require(k not in seen and obj["url"] == endpoint(k) and obj["description"] == DESCRIPTIONS[k],
                "source")
        seen.add(k)
        fetched = timestamp(obj["fetched_ms"])
        if k == "science":
            science.validate(obj["articles"], fetched)
            continue
        for row in array(obj["samples"], 1 if k == "weather" else 12, 1):
            require(type(row) is list and len(row) == len(BOUNDS[k])+1, "columns")
            number(row[0], 0, fetched+3600000, integer=True)
            for cell, limits in zip(row[1:], BOUNDS[k], strict=True):
                number(cell, *limits)
    return items


def normalize(key, doc, now):
    if key == "geomagnetic":
        # SWPC publishes both the original array table and a list of
        # records. Preserve observation times. Discard missing values.
        columns=["time_tag","Kp","a_running","station_count"]
        require(type(doc) is list and 1<=len(doc)<=2048,"kp_table")
        if type(doc[0]) is dict:
            require(all(type(row) is dict and set(columns)<=row.keys() for row in doc),"columns")
            records=[[row[k] for k in columns] for row in doc]
        else:
            require(doc[0]==columns and all(type(row) is list and len(row)==4 for row in doc[1:]),
                    "columns")
            records=doc[1:]
        data=[]
        for at,kp,_,stations in records[-12:]:
            if kp is None or stations is None:
                continue
            require(type(kp) in (float,int) or
                    (type(kp) is str and re.fullmatch(r"[0-9](?:\.[0-9]{1,6})?",kp)),"kp")
            require(type(stations) is int or
                    (type(stations) is str and re.fullmatch(r"[0-9]{1,3}",stations)),"stations")
            data.append([utc(at),float(kp),int(stations)])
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
        accept = "application/rss+xml" if key == "science" else "application/json"
        c.request("GET", path, headers={"Accept": accept, "Accept-Encoding": "identity",
                                        "User-Agent": "Pisces-Public-Reader/1.0"})
        res = c.getresponse()
        require(res.status == 200 and res.getheader("Content-Encoding","identity") == "identity",
                "response")
        mime = res.getheader("Content-Type","").partition(";")[0].strip().lower()
        if key == "science":
            require(mime in ("application/rss+xml", "application/xml", "text/xml"), "content_type")
            raw = res.read(science.MAX_BODY+1)
            now = millis()
            item = dict(source=key, description=DESCRIPTIONS[key], url=endpoint(key),
                        fetched_ms=now, articles=science.summaries(raw, now))
            return validated([item])[0]
        require(mime in ("application/json", "application/geo+json"), "content_type")
        doc = parse(res.read(524289), 524288)
        return normalize(key, doc, millis())
    finally:
        c.close()


def collect(*, articles=False):
    """Unprivileged isolated process. Omitted sources are unavailable, never negative observations."""
    require(os.geteuid() and os.environ.get("HOME") == "/nonexistent", "reader_account")
    result = []
    keys = [k for k in SOURCES if articles or k != "science"]
    with concurrent.futures.ThreadPoolExecutor(len(keys)) as pool:
        for future in [pool.submit(fetch, k) for k in keys]:
            try:
                result.append(future.result())
            except Exception:
                continue
    return validated(result)
