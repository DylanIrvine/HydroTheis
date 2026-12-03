# straight-line boundaries by the method of images (e.g. Ferris et al. 1962)
#
# a no-flow boundary is an image bore with the same pumping, mirrored across the line. A
# constant-head boundary is an image with the opposite sign (an injecting image). The lines are
# treated as infinite. With two lines the images are reflected again and again; this is exact when
# the lines are parallel (an infinite row of images, cut off where their effect is negligible) or
# meet at an angle of 180/n degrees around the bores (a wedge: 90, 60, 45 degrees ...). Other
# angles have no image solution and are refused

import math

import numpy as np

NO_FLOW = 'No flow'
CONSTANT_HEAD = 'Constant head'
KINDS = [NO_FLOW, CONSTANT_HEAD]
MAX_LINES = 2
MAX_IMAGES = 400        # per real bore
ANGLE_TOL = 0.5         # degrees


class BoundaryError(ValueError):
    pass


class Line:
    def __init__(self, x1, y1, x2, y2, kind=NO_FLOW, name='Boundary'):
        self.x1, self.y1, self.x2, self.y2 = float(x1), float(y1), float(x2), float(y2)
        length = math.hypot(self.x2 - self.x1, self.y2 - self.y1)
        if not np.isfinite(length) or length <= 0:
            raise BoundaryError(f'{name}: the two points of the line are the same.')
        self.dx, self.dy = (self.x2 - self.x1) / length, (self.y2 - self.y1) / length
        self.nx, self.ny = -self.dy, self.dx       # unit normal, flipped by orient() to face the aquifer
        if kind not in KINDS:
            raise BoundaryError(f'{name}: unknown boundary type {kind}.')
        self.kind = kind
        self.name = name
        self.sign = 1.0 if kind == NO_FLOW else -1.0

    def side(self, x, y):
        # signed distance, positive on the aquifer side
        return (np.asarray(x, dtype=float) - self.x1) * self.nx + (np.asarray(y, dtype=float) - self.y1) * self.ny

    def reflect(self, x, y):
        d = self.side(x, y)
        return x - 2.0 * d * self.nx, y - 2.0 * d * self.ny

    def orient(self, x, y):
        # point the normal at the bores (x, y arrays). Every bore must be on the same side
        d = self.side(x, y)
        if np.all(d < 0):
            self.nx, self.ny = -self.nx, -self.ny
            d = -d
        if not np.all(d > 0):
            raise BoundaryError(f'{self.name}: every pumping bore must be on the same side of the line, and not on it.')


def check(lines):
    # the angle between two lines must allow an image solution. Returns a short description
    if len(lines) > MAX_LINES:
        raise BoundaryError(f'Up to {MAX_LINES} boundary lines.')
    if len(lines) < 2:
        return 'one straight boundary' if lines else 'no boundaries'
    a, b = lines
    cross = a.dx * b.dy - a.dy * b.dx
    if abs(cross) < math.sin(math.radians(ANGLE_TOL)):
        gap = abs(b.side(a.x1, a.y1))
        if a.side(b.x1, b.y1) < 0 or b.side(a.x1, a.y1) < 0:
            raise BoundaryError('The two parallel lines must have the bores between them.')
        return f'two parallel boundaries {gap:,.0f} m apart'
    # interior angle of the wedge holding the bores: 180 degrees less the angle between the inward normals
    cos_n = max(-1.0, min(1.0, a.nx * b.nx + a.ny * b.ny))
    wedge = 180.0 - math.degrees(math.acos(cos_n))
    n = round(180.0 / wedge)
    if n < 2 or abs(180.0 / n - wedge) > ANGLE_TOL:
        raise BoundaryError(f'The two lines enclose the bores in a wedge of {wedge:.1f} degrees. Images give an exact '
                            'answer only for parallel lines or a wedge of 180/n degrees (90, 60, 45, 36, 30 ...). '
                            'Move a line, or use one line.')
    return f'a wedge of {180.0 / n:g} degrees'


def images(bores, lines, reach):
    # image bores for each real bore. bores: list of dicts with x, y, t_on, dq, name.
    # reach: images further than this from their real bore are left out (their effect is negligible).
    # returns (list of image dicts like the bores, with real=False, and a note if the list was cut short)
    if not lines:
        return [], None
    out, capped = [], False
    tol = 1e-6 * max(1.0, reach)
    for b in bores:
        found = [(b['x'], b['y'], 1.0)]
        frontier = [(b['x'], b['y'], 1.0, -1)]
        while frontier:
            new = []
            for x, y, sign, last in frontier:
                for i, line in enumerate(lines):
                    if i == last:
                        continue
                    xr, yr = line.reflect(x, y)
                    sr = sign * line.sign
                    if math.hypot(xr - b['x'], yr - b['y']) > reach:
                        continue
                    same = [f for f in found if abs(f[0] - xr) < tol and abs(f[1] - yr) < tol]
                    if same:
                        if same[0][2] != sr:
                            raise BoundaryError('This combination of boundary types cannot be represented by '
                                                'image bores at this angle. Use one line, or the same type for both.')
                        continue
                    found.append((xr, yr, sr))
                    new.append((xr, yr, sr, i))
                    if len(found) - 1 >= MAX_IMAGES:
                        capped = True
                        break
                if capped:
                    break
            frontier = [] if capped else new
            if capped:
                break
        for x, y, sign in found[1:]:
            out.append(dict(name=f"{b['name']} (image)", x=x, y=y, t_on=b['t_on'], dq=sign * np.asarray(b['dq']),
                            real=False))
    note = (f'The images were cut off at {MAX_IMAGES} per bore. The parallel lines are close together for '
            'the time and diffusivity, so results near the boundaries are approximate.') if capped else None
    return out, note


def inside(lines, x, y):
    # True where a point is on the aquifer side of every line
    ok = np.ones(np.broadcast(np.asarray(x), np.asarray(y)).shape, dtype=bool)
    for line in lines:
        ok &= line.side(x, y) >= 0
    return ok
