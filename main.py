import json, math, os, sys
from pathlib import Path

def median(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2

def slope_pts(pts):
    slopes = []
    for i in range(len(pts)):
        x1, y1 = pts[i]
        for x2, y2 in pts[i + 1:]:
            slopes.append((y2 - y1) / (x2 - x1))
    return median(slopes)

CAP = (7.76045, [-0.17457,0.68526,-0.04094,-5.67414,-0.19199,0.15413,-0.02843,-0.13572,0.15653,-0.09148,-0.16173,-0.07056,0.05947,0.02318,-0.00035,0.75335,0.71383,-0.41116,0.64858,-0.30092,-0.14969,0.08053,-0.12661,0.29626,0.08556,-0.42601,0.68645,1.15558,0.26733,0.29113,0.13262,-0.24155,0.26733,0.21887,-0.09166,-0.19724,0.01393,-0.13076,0.02543,0.06919,0.00730,0.05570,-0.08524,0.00876,-0.00500,0.00432,-6.02844,-0.01739,0.00729,0.01924,0.04881,0.14601,0.02318,0.08921,0.04965,0.02139])
CLS = (0.017152, [0.51752,-1.81153,-1.10445,2.87278,-0.56077,-1.37538,-0.28752,0.12683,0.06497,1.15342,-0.26843,0.12911,-0.10113,0.02187,0.14640,-1.96158,0.01338,1.55495,-0.07767,-0.22705,-0.07262,0.15353,2.73594,0.76752,-0.58342,-0.45460,2.11266,1.02420,0.53792,0.17841,-0.11299,-0.27943,0.53792,1.76452,0.31235,-1.31753,-0.69336,0.26258,0.08130,-0.05363,0.10253,0.34389,-0.84670,0.40534,-0.05100,0.17595,-4.76027,-0.88426,-0.15790,-0.10024,0.18889,0.12144,0.02187,-0.15169,1.10751,-0.14586])

def slope_of(values):
    pts = [(i, math.log(x + 1)) for i, x in enumerate(values) if x > 0]
    if len(pts) < 2:
        return 0.0
    return slope_pts(pts)

def platform_slope(daily):
    pts = [(i, math.log(x + 1)) for i, x in enumerate(daily) if x > 0]
    if len(pts) < 2:
        return 0.0
    mean_x = sum(x for x, y in pts) / len(pts)
    mean_y = sum(y for x, y in pts) / len(pts)
    denom = sum((x - mean_x) ** 2 for x, y in pts)
    if not denom:
        return 0.0
    return sum((x - mean_x) * (y - mean_y) for x, y in pts) / denom

def fit(daily):
    pts = [(i, math.log(x + 1)) for i, x in enumerate(daily) if x > 0]
    if not pts:
        return 0.0, 0.0, 0.0, 0
    if len(pts) == 1:
        return pts[0][1], 0.0, 0.0, 1
    slope = slope_pts(pts)
    intercept = median([y - slope * x for x, y in pts])
    residuals = [y - (intercept + slope * x) for x, y in pts]
    keep = [p for p, r in zip(pts, residuals) if r < 0.9]
    if 3 <= len(keep) < len(pts):
        slope = slope_pts(keep)
        intercept = median([y - slope * x for x, y in keep])
        residuals = [y - (intercept + slope * x) for x, y in pts]
    resid = math.sqrt(sum(min(r, 2) ** 2 for r in residuals) / len(residuals))
    return intercept + 13 * slope, slope, resid, len(pts)

def features(game, platform):
    d = list(game["daily_visits"]) + [0] * max(0, 14 - len(game["daily_visits"]))
    d = d[:14]
    level, slope, resid, active = fit(d)
    fav = game["favorites"] / max(1, game["visits"])
    sess = game["avg_session_min"]
    logfav = math.log(fav + 0.002)
    logsess = math.log(sess)
    quality = (logfav + 4.2) / 1.1 + (logsess - 2.45) / 0.75
    median_active = median([x for x in d if x > 0] or [0])
    spike = max(d) / (median_active + 1)
    jump = max(d[-3:]) / (median(d[:-3]) + 1)
    drop = 1 - d[-1] / max(1, max(d))
    mono = sum(d[i] > d[i - 1] for i in range(1, 14) if d[i - 1] > 0) / max(1, sum(d[i - 1] > 0 for i in range(1, 14)))
    age = game["days_since_release"]
    last3 = median(d[-3:])
    previous = median(d[-7:-3])
    values = [
        level, slope * 10, (slope * 10) ** 2 / 10, level * slope, resid,
        math.log1p(spike), math.log1p(jump), drop, mono, logfav, logsess,
        quality, quality * slope * 5, quality * level / 5, math.log1p(age),
        age <= 3, age <= 7, active / 14, math.log1p(game["visits"]),
        game["visits"] / 25000, math.log1p(last3), math.log((last3 + 5) / (previous + 5)),
        platform * 20, slope * 10 * platform * 20, level * platform * 5,
        max(0, slope - 0.12) * 10, max(0, 0.04 - slope) * 10,
        min(level, 7) * max(0, slope) * 5,
    ]
    needed = max(1, 100000 - game["visits"])
    for damp in (0, 0.3, 0.6, 0.9):
        step = slope * damp
        if step == 0:
            total = math.log(30)
        elif step > 0:
            total = 30 * step + math.log(-math.expm1(-30 * step)) - math.log(-math.expm1(-step))
        else:
            total = step + math.log(-math.expm1(30 * step)) - math.log(-math.expm1(step))
        values.append(level + total - math.log(needed))
    recent_slope = slope_of(d[7:])
    early_slope = slope_of(d[:7])
    values += [
        level - math.log(needed / 30), quality * (age <= 3), level * (age <= 3),
        slope * 10 * (age <= 3), quality * (age <= 7), level * (age <= 7),
        recent_slope * 10, early_slope * 10, (recent_slope - early_slope) * 10,
        math.log1p(median(d[7:])), math.log1p(sorted(d)[-2]),
        math.log1p(min(d[-3:])), sum(x > 300 for x in d[7:]),
        sum(x > 700 for x in d[7:]), max(0, -slope) * level,
        (logfav + 3) ** 2, (logsess - 2.7) ** 2, abs(quality),
        min(quality, 2), max(quality, -2), level * quality / 5,
        slope * 10 * quality / 3, platform * 20 * quality,
        platform * 20 * level,
    ]
    return values

def ranked(games):
    established = [platform_slope(g["daily_visits"]) for g in games if g["visits"] >= 25000]
    platform = median(established) if established else 0.0
    eligible = [g for g in games if g["visits"] < 25000]
    scored = []
    for game in eligible:
        values = features(game, platform)
        cap = CAP[0] + sum(w * x for w, x in zip(CAP[1], values))
        cls = CLS[0] + sum(w * x for w, x in zip(CLS[1], values))
        scored.append([game["id"], cap, cls, 0.0])
    for column, weight in ((1, 2), (2, 1)):
        order = sorted(scored, key=lambda row: (-row[column], row[0]))
        for rank, row in enumerate(order):
            row[3] += weight / (60 + rank)
    order = [row[0] for row in sorted(scored, key=lambda row: (-row[3], row[0]))]
    # Established-game drift separates empty, quiet, normal, and viral weeks.
    if platform < -0.017:
        count = 0
    elif platform < -0.002:
        count = 2
    elif platform < 0.014:
        count = 5
    else:
        count = 10
    return order[:count]

def main():
    input_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    output_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    if len(sys.argv) >= 3:
        pairs = [(Path(sys.argv[1]), Path(sys.argv[2]))]
    elif input_dir.is_dir():
        pairs = [(p, output_dir / (p.stem + ".out")) for p in sorted(input_dir.glob("*.in"))]
    else:
        pairs = []
    if not pairs:
        data = json.load(sys.stdin)
        print(json.dumps({"ranked": ranked(data["games"])}, separators=(",", ":")))
        return
    for source, target in pairs:
        data = json.loads(source.read_text(encoding="utf-8-sig"))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({"ranked": ranked(data["games"])}, separators=(",", ":")), encoding="utf-8")

if __name__ == "__main__":
    main()
