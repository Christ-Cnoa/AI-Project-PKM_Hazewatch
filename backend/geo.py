"""Geography helpers: approximate Kalimantan outline, analysis grid, distances."""
import math

# Simplified outline of Indonesian Kalimantan (lon, lat), clockwise from Tanjung Datu.
# Accurate to roughly 10-30 km: good enough to place an analysis grid on land.
KALIMANTAN_POLYGON = [
    (109.65, 2.08), (109.00, 1.40), (108.95, 0.90), (109.25, -0.05), (109.50, -0.80),
    (110.00, -1.70), (110.25, -2.90), (111.00, -3.00), (111.70, -2.95), (112.50, -3.40),
    (113.00, -3.20), (113.90, -3.40), (114.50, -3.80), (114.60, -4.10), (115.00, -3.90),
    (115.90, -3.60), (116.30, -3.00), (116.20, -2.00), (116.50, -1.50), (116.80, -1.25),
    (117.30, -0.60), (117.60, 0.00), (117.50, 0.80), (118.00, 0.90), (118.90, 1.00),
    (118.10, 1.70), (117.90, 2.30), (117.60, 3.00), (117.70, 4.15), (116.50, 4.30),
    (115.60, 4.20), (115.50, 3.00), (115.10, 2.50), (114.60, 1.50), (113.90, 1.40),
    (113.00, 1.50), (112.20, 1.40), (111.80, 1.00), (111.20, 1.10), (110.50, 0.90),
    (109.90, 1.60),
]

# Bounding box used for NASA FIRMS queries: west, south, east, north
KALIMANTAN_BBOX = (108.5, -4.5, 119.5, 4.6)


def point_in_polygon(lon: float, lat: float, poly=KALIMANTAN_POLYGON) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > lat) != (yj > lat):
            x_cross = (xj - xi) * (lat - yi) / (yj - yi) + xi
            if lon < x_cross:
                inside = not inside
        j = i
    return inside


def in_kalimantan(lat: float, lon: float) -> bool:
    return point_in_polygon(lon, lat)


def analysis_grid(step: float = 0.6):
    """Regular lat/lon grid of points that fall on Kalimantan land."""
    w, s, e, n = KALIMANTAN_BBOX
    pts = []
    lat = s + step / 2
    while lat < n:
        lon = w + step / 2
        while lon < e:
            if point_in_polygon(lon, lat):
                pts.append((round(lat, 3), round(lon, 3)))
            lon += step
        lat += step
    return pts


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def count_hotspots_near(lat, lon, hotspots, radius_km=25.0) -> int:
    """hotspots: iterable of dicts with 'lat' and 'lon'."""
    # Quick degree pre-filter (~0.25° ≈ 28 km) before the exact distance.
    d = radius_km / 100.0 + 0.05
    count = 0
    for h in hotspots:
        if abs(h["lat"] - lat) > d or abs(h["lon"] - lon) > d:
            continue
        if haversine_km(lat, lon, h["lat"], h["lon"]) <= radius_km:
            count += 1
    return count
