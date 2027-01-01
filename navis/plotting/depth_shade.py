#    This script is part of navis (http://www.github.com/navis-org/navis).
#    Copyright (C) 2018 Philipp Schlegel
#
#    This program is free software: you can redistribute it and/or modify
#    it under the terms of the GNU General Public License as published by
#    the Free Software Foundation, either version 3 of the License, or
#    (at your option) any later version.
#
#    This program is distributed in the hope that it will be useful,
#    but WITHOUT ANY WARRANTY; without even the implied warranty of
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#    GNU General Public License for more details.

"""Depth-shaded surfaces for `plot2d(..., mesh_shade="depth")`.

The other shading modes light each face and leave matplotlib to paint the faces
back to front. This one works out which surface is nearest at every *pixel* (a
depth buffer) and takes the shading from there: surfaces facing the viewer are
bright, steep ones dark, and wherever the depth jumps - one branch passing in
front of another - the jump comes out as a thin dark outline.
"""

import matplotlib.colors as mcl
import numpy as np

from matplotlib.artist import Artist, allow_rasterization
from matplotlib.transforms import Bbox

from .. import config
from .plot_utils import background_color, vertex_normals

__all__ = ["DepthShadedSurfaces"]

logger = config.get_logger(__name__)

# How fast the light falls off with the slope of the surface
SLOPE_FALLOFF = 0.5

# Creases between neighbouring faces bend the depth a little, jumps between two
# surfaces a lot. Bends below this (in pixels of depth per pixel) are no outline.
OUTLINE_THRESHOLD = 2.0

# Work limits for the rasterizer: faces and pixel tests to hold in memory at once
FACE_CHUNK = 1_000_000
PIXEL_CHUNK = 5_000_000

# Do not supersample images that would end up with more pixels than this
MAX_PIXELS = 50_000_000

# The corners at either end of a triangle's edges
EDGES = np.array([(0, 1), (0, 2), (1, 2)])


class _Surface:
    """One mesh: geometry in view space plus its colour."""

    def __init__(self, points, faces, color):
        # either (1, 4) or one colour per face
        color = mcl.to_rgba_array(color).astype(np.float32)

        finite = np.isfinite(points).all(axis=1)
        if not finite.all():
            ok = finite[faces].all(axis=1)
            faces = faces[ok]
            color = color if len(color) == 1 else color[ok]

        # vertices without a face are not drawn, so they must not count either
        used = np.zeros(len(points), dtype=bool)
        used[faces] = True
        visible = points[used]

        self.points = points  # data coordinates of the view, depth towards the viewer
        self.faces = faces
        self.color = color
        self.bounds = np.array(
            [
                visible[:, :2].min(axis=0, initial=np.inf),
                visible[:, :2].max(axis=0, initial=-np.inf),
            ]
        )
        # a sample of the depths is enough to work out their range
        self.depths = visible[:: max(1, len(visible) // 10_000), 2].copy()
        self.opaque = bool((self.color[:, 3] >= 1).all())
        self._normals = None

    @property
    def normals(self):
        """Vertex normals, weighted by the area of the adjacent faces."""
        if self._normals is None:
            a, b, c = (self.points[self.faces[:, k]] for k in range(3))
            normals = vertex_normals(
                self.faces, np.cross(b - a, c - a), len(self.points)
            )
            self._normals = normals.astype(np.float32)
        return self._normals


class _DepthBuffer:
    """Nearest surface per pixel.

    Besides the depth this remembers which face won the pixel and where on that
    face we are (barycentric coordinates), so that colours and normals only have
    to be looked up for what is actually visible.
    """

    def __init__(self, shape):
        self.shape = shape
        n = shape[0] * shape[1]
        self.depth = np.full(n, np.inf, dtype=np.float32)
        self.surface = np.full(n, -1, dtype=np.int32)
        self.face = np.zeros(n, dtype=np.int32)
        self.u = np.zeros(n, dtype=np.float32)
        self.v = np.zeros(n, dtype=np.float32)

    def _write(self, pix, depth, surface, face, u, v):
        depth = depth.astype(np.float32)
        near = np.flatnonzero(depth < self.depth[pix])
        pix, depth = pix[near], depth[near]
        np.minimum.at(self.depth, pix, depth)
        won = depth == self.depth[pix]
        pix, near = pix[won], near[won]
        self.surface[pix] = surface
        self.face[pix] = face[near]
        self.u[pix] = u[near]
        self.v[pix] = v[near]

    def add(self, points, faces, surface):
        """Draw triangles. `points` are column, row and distance, all in pixels."""
        H, W = self.shape
        for start in range(0, len(faces), FACE_CHUNK):
            tri = points[faces[start : start + FACE_CHUNK]]
            # spelled out because reductions over such short axes are slow
            a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
            lo = np.minimum(np.minimum(a, b), c)
            hi = np.maximum(np.maximum(a, b), c)
            ix = np.flatnonzero(
                (hi[:, 0] >= 0) & (hi[:, 1] >= 0) & (lo[:, 0] < W) & (lo[:, 1] < H)
                # log axes can turn finite coordinates into infinite ones
                & np.isfinite(lo.sum(axis=1)) & np.isfinite(hi.sum(axis=1))
            )
            if not len(ix):
                continue
            tri, lo, hi = tri[ix], lo[ix, :2], hi[ix, :2]
            ix += start

            # range of pixels whose centre lies inside the triangle's bounding box
            lo = np.maximum(np.ceil(lo - 0.5), 0).astype(np.int64)
            hi = np.minimum(np.floor(hi - 0.5), [W - 1, H - 1]).astype(np.int64)
            size = np.maximum(hi - lo + 1, 0)
            count = size[:, 0] * size[:, 1]

            e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
            area = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])

            for part in _split_work(np.flatnonzero((count > 0) & (area > 1e-9)), count):
                self._fill(tri[part], lo[part], size[part], ix[part], surface)

            # Triangles thinner than a pixel can slip between the pixel centres,
            # which would leave fine neurites dotted. Trace their longest edge.
            lengths = np.stack([np.hypot(e[:, 0], e[:, 1]) for e in (e1, e2, e2 - e1)])
            length = lengths.max(axis=0)
            thin = np.flatnonzero((area < length) | (length == 0))
            edge = lengths[:, thin].argmax(axis=0)
            start, end = (tri[thin, EDGES[edge, k]] for k in (0, 1))
            # only the part inside the image, or else zooming in costs ever more
            t0, t1 = _clip(start, end, (W, H))
            steps = np.ceil(length[thin] * (t1 - t0)).astype(np.int64) + 1
            for part in _split_work(np.arange(len(thin)), steps):
                self._trace(
                    *(a[part] for a in (start, end, t0, t1, steps, edge, ix[thin])),
                    surface,
                )

    def _fill(self, tri, lo, size, face, surface):
        """Draw every pixel whose centre lies inside a triangle."""
        i, r = _expand(size[:, 0] * size[:, 1])
        x = lo[i, 0] + r % size[i, 0]
        y = lo[i, 1] + r // size[i, 0]
        e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        area = (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])[i]
        dx, dy = x + 0.5 - tri[i, 0, 0], y + 0.5 - tri[i, 0, 1]
        u = (dx * e2[i, 1] - dy * e2[i, 0]) / area
        v = (e1[i, 0] * dy - e1[i, 1] * dx) / area
        ok = np.flatnonzero((u >= 0) & (v >= 0) & (u + v <= 1))
        i, u, v = i[ok], u[ok], v[ok]
        depth = tri[i, 0, 2] + u * e1[i, 2] + v * e2[i, 2]
        self._write(y[ok] * self.shape[1] + x[ok], depth, surface, face[i], u, v)

    def _trace(self, start, end, t0, t1, steps, edge, face, surface):
        """Draw lines of `steps` points, from `t0` to `t1` along an edge."""
        i, r = _expand(steps)
        t = t0[i] + (t1 - t0)[i] * r / np.maximum(steps[i] - 1, 1)
        p = start[i] + (end - start)[i] * t[:, None]
        x, y = np.floor(p[:, 0]), np.floor(p[:, 1])
        ok = np.flatnonzero(
            (x >= 0) & (x < self.shape[1]) & (y >= 0) & (y < self.shape[0])
        )
        i, t = i[ok], t[ok]
        u = np.choose(edge[i], [t, 0, 1 - t])
        v = np.choose(edge[i], [0, t, t])
        pix = (y[ok] * self.shape[1] + x[ok]).astype(np.int64)
        self._write(pix, p[ok, 2], surface, face[i], u, v)


def _clip(start, end, size):
    """Which part of each line lies inside the image, as fractions of its length."""
    start, delta = start[:, :2], (end - start)[:, :2]
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = -start / delta, (size - start) / delta
    # a line that does not move along an axis never leaves through its borders
    enter = np.where(delta == 0, 0, np.minimum(a, b)).max(axis=1)
    leave = np.where(delta == 0, 1, np.maximum(a, b)).min(axis=1)
    t0 = enter.clip(0, 1)
    return t0, np.maximum(leave.clip(0, 1), t0)


def _expand(count):
    """Enumerate groups of the given sizes: group and position within the group."""
    group = np.repeat(np.arange(len(count)), count)
    return group, np.arange(len(group)) - np.repeat(np.cumsum(count) - count, count)


def _split_work(ix, count):
    """Split `ix` such that each part sums to roughly `PIXEL_CHUNK` in `count`."""
    if not len(ix):
        return []
    ends = np.cumsum(count[ix])
    cuts = np.searchsorted(ends, np.arange(PIXEL_CHUNK, ends[-1], PIXEL_CHUNK))
    return [part for part in np.split(ix, np.unique(cuts)) if len(part)]


def _bend(depth):
    """How sharply the depth bends at each pixel, along rows and columns.

    That is the difference between the step to the previous and the step to the
    next pixel. Flat surfaces have none, however steep they are, which is what
    tells a jump between two surfaces from a slope.
    """
    out = np.zeros_like(depth)
    out[1:-1] = np.abs(depth[2:] - 2 * depth[1:-1] + depth[:-2])
    cols = np.abs(depth[:, 2:] - 2 * depth[:, 1:-1] + depth[:, :-2])
    np.maximum(out[:, 1:-1], cols, out=out[:, 1:-1])
    return out


def _blend(layers):
    """Combine layers of `(pixels, depths, colours)` by depth.

    Returns the unique pixels and their colours, premultiplied by alpha.
    """
    pix, depth, rgba = (np.concatenate(a) for a in zip(*layers))
    rgba[:, :3] *= rgba[:, 3:]
    if len(layers) == 1:
        return pix, rgba

    # furthest first within each pixel, then blend rank by rank
    order = np.lexsort((-depth, pix))
    rgba = rgba[order]
    pix, count = np.unique(pix[order], return_counts=True)
    row, rank = _expand(count)
    out = np.zeros((len(pix), 4), dtype=np.float32)
    for r in range(count.max(initial=0)):
        at = rank == r
        out[row[at]] = rgba[at] + out[row[at]] * (1 - rgba[at, 3:])
    return pix, out


def _downsample(pix, rgba, shape, factor):
    """Average supersampled, premultiplied pixels into an RGBA image of `shape`."""
    row, col = np.divmod(pix, shape[1] * factor)
    target = row // factor * shape[1] + col // factor
    out = np.stack(
        [np.bincount(target, c, shape[0] * shape[1]) for c in rgba.T], axis=-1
    ).reshape(*shape, 4) / factor**2
    alpha = out[..., 3:]
    out[..., :3] /= np.where(alpha == 0, 1, alpha)
    return (out.clip(0, 1) * 255 + 0.5).astype(np.uint8)


class DepthShadedSurfaces(Artist):
    """Surfaces sharing one depth buffer, rendered when the figure is drawn.

    Rendering in `draw` rather than up front is what makes this behave like any
    other matplotlib artist: the image always matches the current axis limits and
    the resolution of the output, so zooming in or saving at a higher dpi shows
    more detail instead of larger pixels. Vector formats get an embedded image.

    Parameters
    ----------
    frame :         (across, up, towards viewer)
                    The view as three signed unit vectors in data space, see
                    `navis.plotting.dd._view_frame`.
    ambient :       float
                    Brightness of the steepest surfaces and of the outlines.
    strength :      float
                    Scales how quickly surfaces darken with their slope.
    depth_cue :     float
                    How far the most distant surfaces fade into the background.
    smooth :        bool
                    Light from smoothed normals. If False, the light comes from
                    the depth alone, which shows the facets of coarse meshes.
    supersample :   int
                    Render at this multiple of the final resolution.

    """

    def __init__(
        self,
        frame,
        ambient=0.25,
        strength=1.0,
        depth_cue=0.4,
        smooth=True,
        supersample=2,
        **kwargs,
    ):
        super().__init__()
        # Only the depth needs its sign: matplotlib flips axes by inverting them
        across, up, towards = np.asarray(frame, dtype=float)
        self._frame = np.stack([np.abs(across), np.abs(up), towards])
        self._ambient = float(ambient)
        self._strength = float(strength)
        self._depth_cue = float(depth_cue)
        self._smooth = bool(smooth)
        self._supersample = max(int(supersample), 1)
        self._surfaces = []
        self._cache = (None, None)
        self.set(**kwargs)

    def add_surface(self, vertices, faces, color):
        """Add a mesh. `color` is a single colour or one RGB(A) per face.

        Returns the mesh's extent in the view, as `[(x, y) min, (x, y) max]`.
        """
        points = np.asarray(vertices, dtype=float) @ self._frame.T
        surface = _Surface(points, np.asarray(faces), color)
        if len(surface.faces):
            self._surfaces.append(surface)
        self._cache = (None, None)
        self.stale = True
        return surface.bounds

    def get_data_bbox(self):
        """Extent of the surfaces, in data coordinates."""
        bounds = np.stack([s.bounds for s in self._surfaces])
        return Bbox([bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)])

    def get_window_extent(self, renderer=None):
        if not self._surfaces or self.axes is None:
            return Bbox.null()
        # corners may swap places on an inverted axis
        co = self.axes.transData.transform(self.get_data_bbox().corners())
        return Bbox([co.min(axis=0), co.max(axis=0)])

    def _depth_range(self):
        """Nearest and furthest depth, ignoring the odd outlier."""
        z = np.concatenate([s.depths for s in self._surfaces])
        far, near = np.percentile(z, [1, 99])
        return near, far

    @allow_rasterization
    def draw(self, renderer):
        if not self.get_visible() or not self._surfaces:
            return

        # > 1 for vector formats, which embed images at a higher resolution than
        # their own 72 dpi
        mag = renderer.get_image_magnification()
        view = Bbox.intersection(self.axes.bbox, self.get_window_extent(renderer))
        if view is not None and view.width >= 0 and view.height >= 0:
            # one pixel to spare, so that outlines are not cut off
            x0, y0 = np.floor(view.min * mag).astype(int) - 1
            x1, y1 = np.ceil(view.max * mag).astype(int) + 1
            background = mcl.to_rgb(background_color(self.axes))
            trans = self.axes.transData

            # Most draws are not zooms, so don't render the same thing twice
            key = (
                x0, y0, x1, y1, mag, background,
                trans.transform([(0.1, 0.1), (1, 1)]).tobytes(),
            )
            if self._cache[0] != key:
                img = self._render((x0, y0), (y1 - y0, x1 - x0), mag, background)
                self._cache = (key, img)

            gc = renderer.new_gc()
            self._set_gc_clip(gc)
            gc.set_alpha(1 if self.get_alpha() is None else self.get_alpha())
            renderer.draw_image(gc, x0 / mag, y0 / mag, self._cache[1])
            gc.restore()

        self.stale = False

    def _render(self, origin, shape, mag, background):
        """Render to an RGBA image of `shape` with its first row at the bottom."""
        ss = self._supersample
        while ss > 1 and shape[0] * shape[1] * ss**2 > MAX_PIXELS:
            ss -= 1
        if ss < self._supersample:
            logger.info(f"Large image: reduced `supersample` to {ss}")
        size = (shape[0] * ss, shape[1] * ss)

        # Depth has to be in pixels too: that way a slope of 1 is 45 degrees and
        # looks the same at any zoom.
        lims = np.array([self.axes.get_xlim(), self.axes.get_ylim()])
        corners = self.axes.transData.transform(lims.T)
        scale = np.abs(np.diff(corners, axis=0)[0] / np.diff(lims, axis=1)[:, 0])
        scale = np.sqrt(scale.prod()) * mag * ss
        near, far = self._depth_range()
        extent = (near - far) * scale

        opaque = None
        layers = []
        for i, s in enumerate(self._surfaces):
            # from the bounds, as `points` may hold unused or non-finite vertices
            corners = self.axes.transData.transform(s.bounds)
            corners = (corners * mag - origin) * ss
            lo, hi = corners.min(axis=0), corners.max(axis=0)
            if (hi < 0).any() or lo[0] > size[1] or lo[1] > size[0]:
                continue
            xy = self.axes.transData.transform(s.points[:, :2])
            xy = (xy * mag - origin) * ss
            points = np.column_stack([xy, (near - s.points[:, 2]) * scale])

            if s.opaque:
                if opaque is None:
                    opaque = _DepthBuffer(size)
                opaque.add(points, s.faces, i)
            else:
                # Translucent surfaces must not hide what is behind them. Only
                # their own nearest side is kept, so they do not double-darken.
                # The buffer covers just the surface, plus a margin for the outline.
                x0, y0 = np.maximum(np.floor(lo) - 2, 0).astype(int)
                x1, y1 = np.minimum(np.ceil(hi) + 2, size[::-1]).astype(int)
                buffer = _DepthBuffer((y1 - y0, x1 - x0))
                buffer.add(points - (x0, y0, 0), s.faces, i)
                pix, depth, rgba = self._shade(buffer, extent, background)
                row, col = np.divmod(pix, x1 - x0)
                layers.append(((row + y0) * size[1] + col + x0, depth, rgba))

        if opaque is not None:
            for k, (pix, depth, rgba) in enumerate(layers):
                keep = depth < opaque.depth[pix]
                layers[k] = pix[keep], depth[keep], rgba[keep]
            layers.append(self._shade(opaque, extent, background))

        img = np.zeros((*shape, 4), dtype=np.uint8)
        if layers:
            img = _downsample(*_blend(layers), shape, ss)
        # PostScript drops the alpha channel, so empty pixels need a sensible colour
        img[img[..., 3] == 0, :3] = np.round(np.array(background) * 255)
        return img

    def _shade(self, buffer, extent, background):
        """Pixels, depths and lit colours of everything in the buffer.

        `extent` is the depth, in pixels, at which surfaces are fully faded.
        """
        pix = np.flatnonzero(buffer.surface >= 0)
        depth = buffer.depth[pix]
        if not len(pix):
            return pix, depth, np.zeros((0, 4), dtype=np.float32)

        # the background sits just behind the furthest surface
        z = buffer.depth.copy()
        z[buffer.surface < 0] = depth.max() + 0.5 * self._supersample
        z = z.reshape(buffer.shape)
        if self._smooth:
            bend = _bend(z).ravel()[pix]
            slope2 = np.maximum(bend - OUTLINE_THRESHOLD, 0) ** 2
        else:
            gy, gx = np.gradient(z)
            slope2 = (gx**2 + gy**2).ravel()[pix]

        # Look up colours (and normals) one surface at a time
        rgba = np.empty((len(pix), 4), dtype=np.float32)
        which = buffer.surface[pix]
        order = np.argsort(which, kind="stable")
        starts = np.flatnonzero(np.r_[True, np.diff(which[order]) != 0])
        for ix in np.split(order, starts[1:]):
            s = self._surfaces[which[ix[0]]]
            p = pix[ix]
            face = buffer.face[p]
            rgba[ix] = s.color[0] if len(s.color) == 1 else s.color[face]
            if self._smooth:
                u, v = buffer.u[p][:, None], buffer.v[p][:, None]
                a, b, c = (s.normals[s.faces[face, k]] for k in range(3))
                n = a * (1 - u - v) + b * u + c * v
                slope2[ix] += (n[:, 0] ** 2 + n[:, 1] ** 2) / np.maximum(
                    n[:, 2] ** 2, 1e-6
                )

        light = 1 / np.sqrt(1 + SLOPE_FALLOFF * self._strength * slope2)
        light = self._ambient + (1 - self._ambient) * light
        rgba[:, :3] *= light[:, None]

        if extent > 0 and self._depth_cue:
            fade = self._depth_cue * np.clip(depth / extent, 0, 1)[:, None]
            rgba[:, :3] += (np.array(background, dtype=np.float32) - rgba[:, :3]) * fade

        return pix, depth, rgba
