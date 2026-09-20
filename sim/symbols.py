"""APP-6 style unit symbols, drawn to a single icon atlas for deck.gl.

deck.gl's IconLayer wants one image holding every symbol plus a mapping from name to box, so
the whole set is drawn once with Pillow and cached. Symbols follow APP-6 / MIL-STD-2525 closely
enough to read at a glance without claiming to be a compliant renderer: a frame carries
affiliation (rectangle friendly, diamond hostile) and the fill carries the type (crossed
diagonals infantry, oval armour, single diagonal recon, chevron anti-tank).

Sizes are in pixels on screen, so a symbol stays the same size as the map zooms.
"""
from __future__ import annotations

import base64
import io
from functools import lru_cache

from PIL import Image, ImageDraw

from .units import IFV, INF, R_AT, R_INF, SCOUT, TANK

CELL = 64                      # atlas cell, px
SS = 4                         # supersample factor, for smooth edges
FRIEND_RGB = (31, 95, 168)
HOSTILE_RGB = (194, 59, 34)
DEAD_RGB = (122, 122, 126)
WHITE = (255, 255, 255)

# name -> (affiliation, type, state); state is "ok", "dead" or "unseen"
TYPE_KEY = {TANK: "tank", IFV: "ifv", INF: "inf", SCOUT: "scout", R_AT: "at", R_INF: "inf"}


def symbol_name(btype, hostile, dead=False, unseen=False):
    """The atlas key for one unit's current state."""
    state = "dead" if dead else ("unseen" if unseen else "ok")
    return f"{'hos' if hostile else 'fr'}-{TYPE_KEY[btype]}-{state}"


NAMES = [f"{aff}-{ty}-{st}"
         for aff in ("fr", "hos")
         for ty in ("tank", "ifv", "inf", "scout", "at")
         for st in ("ok", "dead", "unseen")]


def _frame_points(hostile, w, h, pad):
    """Outline of the affiliation frame inside a cell of w x h."""
    if hostile:                                     # diamond, point up
        cx, cy = w / 2, h / 2
        rx, ry = w / 2 - pad, h / 2 - pad
        return [(cx, cy - ry), (cx + rx, cy), (cx, cy + ry), (cx - rx, cy)]
    x0, y0 = pad, h / 2 - (h / 2 - pad) * 0.74      # rectangle, wider than tall
    return [(x0, y0), (w - pad, y0), (w - pad, h - y0), (x0, h - y0)]


def _btype_of(kind, hostile):
    if kind == "at":
        return R_AT
    if kind == "inf":
        return R_INF if hostile else INF
    return {"tank": TANK, "ifv": IFV, "scout": SCOUT}[kind]


def _draw_symbol(name):
    """One legend cell, drawn from the same geometry the map uses so the two always agree."""
    aff, kind, state = name.split("-")
    hostile = aff == "hos"
    size = CELL * SS
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    edge = DEAD_RGB if state == "dead" else (HOSTILE_RGB if hostile else FRIEND_RGB)
    alpha = 130 if state == "unseen" else 255      # a contact Blue has not seen yet is ghosted
    stroke = max(2, int(2.4 * SS))
    outlines, lines = geometry(_btype_of(kind, hostile), hostile, size * 0.72)

    def px(pts):                                   # unit metres -> image pixels, y up
        return [(size / 2 + x, size / 2 - y) for x, y in pts]

    fill = (*WHITE, 90) if state == "unseen" else (*WHITE, 235 if state != "dead" else 200)
    for poly in outlines:
        d.polygon(px(poly), fill=fill, outline=(*edge, alpha), width=stroke)
    if state == "dead":
        lines = lines + [strike(size * 0.5)]
    for line in lines:
        d.line(px(line), fill=(*edge, alpha), width=stroke, joint="curve")
    return img.resize((CELL, CELL), Image.LANCZOS)


# ------------------------------------------------------------------ map geometry
# The same symbols as vector geometry, for drawing on the map. deck.gl's IconLayer renders
# nothing in the deck build Streamlit ships, so the frames go out as polygons and the type
# marks as paths, which the Path and Polygon layers draw reliably. Coordinates below are in a
# unit square centred on (0, 0); the caller scales them to metres and offsets them to the unit.
HALF_W, HALF_H = 0.5, 0.37                       # friendly rectangle
DIAG = 0.5                                       # hostile diamond half-diagonal


def _unit_frame(hostile):
    if hostile:
        return [(0, DIAG), (DIAG, 0), (0, -DIAG), (-DIAG, 0)]
    return [(-HALF_W, -HALF_H), (HALF_W, -HALF_H), (HALF_W, HALF_H), (-HALF_W, HALF_H)]


def _unit_marks(kind, hostile):
    """Type marks as a list of polylines in the unit square."""
    x, y = (DIAG * 0.44, DIAG * 0.44) if hostile else (HALF_W * 0.62, HALF_H * 0.62)
    out = []
    if kind in ("inf", "ifv"):                   # crossed diagonals
        out += [[(-x, -y), (x, y)], [(-x, y), (x, -y)]]
    if kind in ("tank", "ifv"):                  # armour oval, as a closed polyline
        import math
        rx, ry = x * 1.05, y * 0.62
        out.append([(rx * math.cos(a), ry * math.sin(a))
                    for a in [i * math.pi / 8 for i in range(17)]])
    if kind == "scout":                          # single diagonal, recon
        out.append([(-x, -y), (x, y)])
    if kind == "at":                             # chevron, anti-tank
        out.append([(-x, -y), (0, y), (x, -y)])
    return out


# A single vehicle is equipment, not a unit, so it carries a platform glyph rather than a framed
# unit symbol: framed symbols on this map mean team and above.
PLATFORM = {TANK, IFV}


def _platform_glyph(kind):
    """Side view of one vehicle: (closed outlines, open lines), in the unit square."""
    if kind == "tank":
        hull = [(-0.5, -0.16), (0.34, -0.16), (0.34, 0.14), (-0.5, 0.14)]
        turret = [(-0.16, 0.14), (0.1, 0.14), (0.1, 0.30), (-0.16, 0.30)]
        return [hull, turret], [[(-0.5, -0.3), (0.34, -0.3)],          # track
                                [(0.1, 0.22), (0.62, 0.22)]]           # gun
    hull = [(-0.5, -0.16), (0.26, -0.16), (0.48, 0.0), (0.26, 0.14), (-0.5, 0.14)]
    return [hull], [[(-0.5, -0.3), (0.3, -0.3)], [(0.0, 0.14), (0.0, 0.3)]]


# APP-6 echelon amplifiers, above the frame: a slashed circle for a team or crew, then one dot
# per step up. Only the echelons this model has are listed.
ECHELON_DOTS = {"squad": 1, "section": 2, "platoon": 3}


def _amplifier(top, echelon):
    """The echelon amplifier that sits above a framed symbol."""
    import math
    r = 0.1
    cy = top + 0.18
    if echelon not in ECHELON_DOTS:                          # team or crew: a slashed circle
        ring = [(r * math.cos(a), cy + r * math.sin(a)) for a in [i * math.pi / 6 for i in range(13)]]
        return [ring, [(-r, cy - r), (r, cy + r)]]
    n = ECHELON_DOTS[echelon]
    out, step, rd = [], 0.17, 0.045
    for k in range(n):
        cx = (k - (n - 1) / 2) * step
        out.append([(cx + rd * math.cos(a), cy + rd * math.sin(a))
                    for a in [i * math.pi / 4 for i in range(9)]])
    return out


def geometry(btype, hostile, size_m, echelon="team"):
    """Symbol geometry in metres around the unit, ready to offset and project.

    Returns (outlines, lines): closed shapes to fill and stroke, and open polylines to stroke.
    A team or larger gets the affiliation frame, its type mark and the echelon amplifier; a
    single vehicle below team level gets an unframed platform glyph instead, because one
    vehicle is equipment rather than a unit.
    """
    kind = TYPE_KEY[btype]
    s = size_m
    scale = lambda pts: [(px * s, py * s) for px, py in pts]
    if btype in PLATFORM and not hostile and echelon == "team":
        outlines, lines = _platform_glyph(kind)
        return [scale(o) for o in outlines], [scale(ln) for ln in lines]
    outlines = [scale(_unit_frame(hostile))]
    lines = [scale(ln) for ln in _unit_marks(kind, hostile)]
    lines += [scale(ln) for ln in _amplifier(DIAG if hostile else HALF_H, echelon)]
    return outlines, lines


def strike(size_m):
    """The line struck through a destroyed unit."""
    h = size_m * 0.5
    return [(-h, -h), (h, h)]


@lru_cache(maxsize=64)
def icon(name):
    """One symbol as a PNG data URI (used by the HTML legend, not by the map)."""
    buf = io.BytesIO()
    _draw_symbol(name).save(buf, format="PNG")
    return {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
            "width": CELL, "height": CELL, "anchorX": CELL // 2, "anchorY": CELL // 2, "mask": False}


@lru_cache(maxsize=1)
def atlas():
    """(data URI, icon mapping) for every symbol, laid out in one row."""
    sheet = Image.new("RGBA", (CELL * len(NAMES), CELL), (0, 0, 0, 0))
    mapping = {}
    for i, name in enumerate(NAMES):
        sheet.paste(_draw_symbol(name), (i * CELL, 0))
        mapping[name] = {"x": i * CELL, "y": 0, "width": CELL, "height": CELL,
                         "anchorX": CELL // 2, "anchorY": CELL // 2, "mask": False}
    buf = io.BytesIO()
    sheet.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), mapping
