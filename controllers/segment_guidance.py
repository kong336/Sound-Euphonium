import math


def segment_error(start, end, pose):
    dx, dy = end[0]-start[0], end[1]-start[1]
    length = math.hypot(dx, dy)
    bearing = math.atan2(dy, dx)
    return dict(cross_error=(dx*(pose[1]-start[1])-dy*(pose[0]-start[0]))/length,
                heading_error=math.atan2(math.sin(bearing-pose[2]),
                                         math.cos(bearing-pose[2])))
