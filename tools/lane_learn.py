#!/usr/bin/env python3
import glob, json, math, os, statistics, sys, collections
ROOT = os.environ.get('RC_ROOT', '/home/mowen/rc')
FP = [(-0.15, -0.14), (-0.15, 0.14), (0.18, 0.14), (0.19, -0.14)]


def learn():
    by = collections.defaultdict(list); width = collections.defaultdict(list)
    for f in glob.glob(os.path.join(ROOT, 'logs/lane_samples_*.jsonl')):
        for line in open(f):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            key = '%s,%s,%s,%s' % tuple(round(v, 2) for v in list(d['start']) + list(d['end']))
            by[key].append(d['lane_left'] - d['amcl_left']); width[key].append(d['width'])
    res = {k: dict(offset=round(statistics.median(v), 3), n=len(v), width=round(statistics.median(width[k]), 3))
           for k, v in by.items() if len(v) >= 10}
    json.dump(res, open(os.path.join(ROOT, 'config/lane_offsets.json'), 'w'), indent=1)
    return res


def check(profile, half_default=0.295):
    res = json.load(open(os.path.join(ROOT, 'run/patrol_%s_result.json' % profile)))
    route = json.load(open(os.path.join(ROOT, res['route']), encoding='utf-8'))['waypoints']
    S = json.load(open(os.path.join(ROOT, 'run/patrol_%s_trace.json' % profile)))
    offs = learn_cache
    seg = {}; p0 = (0., 0.)
    for g in route:
        if math.hypot(g['x'] - p0[0], g['y'] - p0[1]) > .01:
            seg[g['index']] = (p0, (g['x'], g['y']))
        p0 = (g['x'], g['y'])
    worst = {}
    for s in S:
        g = s['goal']
        if g not in seg or not s.get('tf_pose'):
            continue
        (ax, ay), (bx, by) = seg[g]; L = math.hypot(bx - ax, by - ay)
        tx, ty = (bx - ax) / L, (by - ay) / L; nx, ny = -ty, tx
        x, y, yaw = s['tf_pose']
        al = (x - ax) * tx + (y - ay) * ty
        if al < 0.10 or al > L - 0.10:
            continue
        o = offs.get('%s,%s,%s,%s' % tuple(round(v, 2) for v in (ax, ay, bx, by)), {})
        half = o.get('width', 2 * half_default) / 2
        cross = (x - ax) * nx + (y - ay) * ny + o.get('offset', 0.)
        rel = yaw - math.atan2(ty, tx)
        m = half - max(abs(cross + px * math.sin(rel) + py * math.cos(rel)) for px, py in FP)
        if g not in worst or m < worst[g]['margin_cm'] / 100:
            worst[g] = dict(margin_cm=round(100 * m, 1), cross_cm=round(100 * cross, 1),
                            body_deg=round(math.degrees(math.atan2(math.sin(rel), math.cos(rel)))), at=round(al / L, 2), mode=s['mode'])
    return worst


if __name__ == '__main__':
    prof = sys.argv[1] if len(sys.argv) > 1 else 'national_a2'
    learn_cache = learn()
    print('lane offsets learned for %d segments -> config/lane_offsets.json' % len(learn_cache))
    try:
        w = check(prof)
    except (OSError, ValueError, KeyError) as e:
        print('line check skipped: %s' % e); sys.exit(0)
    json.dump(w, open(os.path.join(ROOT, 'logs/line_check_%s.json' % prof), 'w'), indent=1)
    near = {g: d for g, d in w.items() if d['margin_cm'] < 3}
    print('line check: smallest room body -> lane line %.1f cm (goal %s)' % min((d['margin_cm'], g) for g, d in w.items()))
    for g, d in sorted(near.items()):
        print('  goal %s: %.1f cm left (cross %+.1f cm, body %+d deg to the lane, %s)' % (g, d['margin_cm'], d['cross_cm'], d['body_deg'], d['mode']))
