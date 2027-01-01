#    This script is part of navis (http://www.github.com/navis-org/navis).
#    Copyright (C) 2017 Philipp Schlegel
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
#
#    You should have received a copy of the GNU General Public License
#    along

"""Module contains functions to plot neurons in 2D and 3D."""

from .. import config, core, utils

import math
import random

import matplotlib.colors as mcl
import numpy as np

from collections.abc import Iterable
from typing import Tuple, Optional, List


__all__ = [
    "tn_pairs_to_coords",
    "segments_to_coords",
    "skeleton_capsules",
    "mesh_faces",
    "mesh_rings",
    "fibonacci_sphere",
    "make_tube",
]

logger = config.get_logger(__name__)


def tn_pairs_to_coords(
    x: core.Skeleton, modifier: Optional[Tuple[float, float, float]] = (1, 1, 1)
) -> np.ndarray:
    """Return pairs of child->parent node coordinates.

    Parameters
    ----------
    x :         Skeleton
                Must contain the nodes.
    modifier :  ints, optional
                Use to modify/invert x/y/z axes.

    Returns
    -------
    coords :    np.array
                `[[[x1, y1, z1], [x2, y2, z2]], [[x3, y3, y4], [x4, y4, z4]]]`

    """
    if not isinstance(modifier, np.ndarray):
        modifier = np.array(modifier)

    nodes = x.nodes[x.nodes.parent_id >= 0]

    tn_co = nodes.loc[:, ["x", "y", "z"]].values
    parent_co = (
        x.nodes.set_index("node_id").loc[nodes.parent_id.values, ["x", "y", "z"]].values
    )

    coords = np.append(tn_co, parent_co, axis=1)

    if any(modifier != 1):
        coords *= modifier

    return coords.reshape((coords.shape[0], 2, 3))


def segments_to_coords(
    x: core.Skeleton,
    modifier: Optional[Tuple[float, float, float]] = (1, 1, 1),
    node_colors: Optional[np.ndarray] = None,
    *,
    flat: bool = False,
):
    """Turn lists of node IDs into coordinates.

    Runs on navis-fastcore.

    Parameters
    ----------
    x :             Skeleton
                    Must contain the nodes
    node_colors :   numpy.ndarray, optional
                    A value for each node in `x.nodes` - a color, but anything
                    per-node works. If provided, will also be returned, sorted
                    to match the coordinates.
    modifier :      ints, optional
                    Use e.g. to modify/invert x/y/z axes.
    flat :          bool
                    If True, return a single array with the segments separated
                    by rows of NaNs instead of a list of per-segment arrays.
                    Backends drawing a neuron as one artist (a `Line2D`, one
                    plotly trace) want this; those making per-path decisions -
                    depth sorting, per-segment collections - want the list.

    Returns
    -------
    coords :        list of (N, 3) arrays | (M, 3) array
                    One array per segment or - with `flat=True` - a single array
                    in which segments are separated by NaN rows.
    colors :        list of colors | (M, ...) array
                    If `node_colors` provided will return a copy of it sorted to
                    match `coords`, padded to match if `flat=True`. See
                    `navis_fastcore.segment_coords` for how the padded rows are
                    filled; they are only meaningful alongside `coords`.

    """
    # `np.column_stack` rather than `nodes[["x", "y", "z"]].values`: the column
    # sub-selection is most of that call's cost, and it hands back an F-ordered
    # array that fastcore then has to re-order
    nodes = x.nodes
    out = utils.fastcore.segment_coords(
        nodes.node_id.values,
        nodes.parent_id.values,
        np.column_stack((nodes.x.values, nodes.y.values, nodes.z.values)),
        node_colors=node_colors,
        flat=flat,
    )
    coords, colors = out if node_colors is not None else (out, None)

    modifier = np.asarray(modifier)
    if (modifier != 1).any():
        if flat:
            # Already one array; the NaN separators stay NaN
            coords *= modifier
        else:
            for seg in coords:
                seg *= modifier

    if colors is not None:
        return coords, colors

    return coords


def skeleton_capsules(
    x: core.Skeleton,
    xy_ix: Tuple[int, int],
    depth_ix: int,
    radius_scale: float = 1.0,
    node_values: Optional[np.ndarray] = None,
    disc_res: int = 12,
) -> Tuple[List[np.ndarray], np.ndarray, Optional[np.ndarray]]:
    """Outline a skeleton's neurites at their real radius, in 2D.

    Each edge becomes a rectangle perpendicular to it, with the child's radius at
    one end and the parent's at the other, and each node becomes a disc. Their
    union is the projection of a tapered tube: the discs are what round off the
    tips and stop branch points from showing a notch.

    The obvious alternative - offsetting each linear segment's polyline by its own
    radius - needs a fifth of the polygons but blows up wherever the polyline turns
    faster than its radius, and renders tips as spikes. Since the polygons are
    filled in a single opaque collection, overlap between neighbours is free.

    Note that this is a 2D construction: it relies on the projection, so it is only
    valid for `method="2d"`. 3D methods still go through
    [`navis.conversion.tree2meshneuron`][].

    Parameters
    ----------
    x :             Skeleton
                    Must have a `radius` column.
    xy_ix :         (int, int)
                    Indices of the two coordinate columns that make up the view.
    depth_ix :      int
                    Index of the remaining, into-the-screen axis.
    radius_scale :  float
                    Multiplier for the radii.
    node_values :   (N,) or (N, k) array, optional
                    Per-node values (e.g. colors) to carry over to the polygons.
                    Edges take the value of their child node.
    disc_res :      int
                    Number of vertices per node disc.

    Returns
    -------
    polygons :      list of (M, 2) arrays
                    Node discs first, then edge rectangles - so that with per-node
                    colors the edges paint over the discs and only the tips and
                    the notches at branch points show a disc's own color.
    depth :         (n_polygons,) array
                    Mean depth of each polygon, for painting back to front.
    values :        (n_polygons, k) array
                    Only if `node_values` was provided.

    """
    nodes = x.nodes
    radii = nodes.radius.fillna(0).values.astype(float) * radius_scale

    # fastcore sorts arbitrary per-node data onto the segments for us, so stack the
    # radii and whatever the caller wants to carry into one array and split later
    per_node = radii[:, None]
    if node_values is not None:
        node_values = np.asarray(node_values, dtype=float)
        if node_values.ndim == 1:
            node_values = node_values[:, None]
        per_node = np.hstack([per_node, node_values])

    coords, values = segments_to_coords(x, node_colors=per_node)

    xy_ix = list(xy_ix)
    quads, quad_depth, quad_values = [], [], []
    for co, va in zip(coords, values):
        co = np.asarray(co, dtype=float)
        va = np.asarray(va, dtype=float)
        if len(co) < 2:
            continue

        xy = co[:, xy_ix]
        r = va[:, 0]

        d = np.diff(xy, axis=0)
        length = np.hypot(d[:, 0], d[:, 1])
        # zero-length edges (duplicate nodes) would divide by zero; their quad is
        # degenerate either way and the node discs still cover the spot
        length[length == 0] = 1.0
        normal = np.column_stack([-d[:, 1], d[:, 0]]) / length[:, None]

        a, b = xy[:-1], xy[1:]
        ra, rb = r[:-1, None], r[1:, None]
        quads.append(
            np.stack(
                [a + normal * ra, b + normal * rb, b - normal * rb, a - normal * ra],
                axis=1,
            )
        )
        quad_depth.append((co[:-1, depth_ix] + co[1:, depth_ix]) / 2)
        if node_values is not None:
            # segments run tip->root, so the first node of an edge is its child -
            # matching the per-edge coloring used elsewhere
            quad_values.append(va[:-1, 1:])

    if quads:
        quads = np.concatenate(quads)
        quad_depth = np.concatenate(quad_depth)
    else:
        quads = np.zeros((0, 4, 2))
        quad_depth = np.zeros(0)

    co = nodes[["x", "y", "z"]].values
    # Clockwise, to match the winding of the quads above. Callers that fill the
    # polygons as one compound path rely on this: under the nonzero winding rule
    # two overlapping subpaths wound in *opposite* directions cancel out and
    # leave a hole where they overlap.
    angles = np.linspace(0, -2 * np.pi, disc_res, endpoint=False)
    unit = np.column_stack([np.cos(angles), np.sin(angles)])
    discs = co[:, xy_ix][:, None, :] + unit[None, :, :] * radii[:, None, None]

    polygons = list(discs) + list(quads)
    depth = np.concatenate([co[:, depth_ix], quad_depth])

    if node_values is None:
        return polygons, depth, None

    quad_values = (
        np.concatenate(quad_values)
        if quad_values
        else np.zeros((0, per_node.shape[1] - 1))
    )
    return polygons, depth, np.concatenate([node_values, quad_values])


def mesh_faces(
    vertices: np.ndarray,
    faces: np.ndarray,
    xy_ix: Tuple[int, int],
    depth_ix: int,
    front: int = 1,
    smooth: bool = False,
    normals: bool = True,
    order: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], np.ndarray]:
    """Project a mesh's triangles into the view plane, back to front.

    Faces pointing away from the viewer are dropped and the rest are sorted along
    the view axis, which between them are what turn a flat blob into something with
    an inside and an outside: for a closed mesh the front faces are exactly what you
    would see, and painting them far-to-near gives correct occlusion. Culling also
    roughly halves the number of polygons the renderer ever sees.

    The projection is the same one the rest of `plot2d` uses - coordinates are never
    flipped, since a `"-x"` style view is handled by inverting the axis. `front` is
    therefore needed to say which end of the depth axis the viewer is on.

    Parameters
    ----------
    vertices :  (N, 3) array
    faces :     (M, 3) array
    xy_ix :     (int, int)
                Indices of the two coordinate columns that make up the view.
    depth_ix :  int
                Index of the remaining, into-the-screen axis.
    front :     1 | -1
                Sign along `depth_ix` that points at the viewer.
    smooth :    bool
                Shade with area-weighted vertex normals averaged back over each
                face rather than with the face's own normal. Culling always uses
                the geometric normal, so the silhouette is unaffected - this only
                changes how a coarse mesh takes the light.
    normals :   bool
                Return unit normals. Implied by `smooth`. Off is for callers that
                are not shading: the normals cost a cross product per surviving
                face and nothing else needs them.
    order :     bool
                Return the triangles sorted furthest-first, and with them their
                depths. Off is for callers that fill the whole mesh as one path
                in one colour - the nonzero winding rule is blind to the order
                its subpaths arrive in, so for those the sort cannot change a
                pixel, and it is the most expensive step left here.

    Returns
    -------
    tri :       (K, 3, 2) array
                Projected front-facing triangles, furthest first (unless `order`
                is off, in which case they keep their order in `faces`).
    normals :   (K, 3) array or None
                Unit normals to shade them with. None if `normals` is off.
    depth :     (K,) array or None
                Mean depth of each triangle along `depth_ix` (not sign-corrected,
                so it can be handed straight to depth coloring). None if `order`
                is off.
    ix :        (K,) array
                Index of each triangle in the original `faces`.

    """
    vertices = np.asarray(vertices)
    faces = np.asarray(faces)

    if _projects_on_fastcore(vertices, smooth):
        rings, _, ix, depth, out = _project_on_fastcore(
            vertices, faces, xy_ix, depth_ix, front, normals, order
        )
        # a view of the rings, not a copy - the 4th point is the only difference
        return rings[:, :3], out, depth, ix

    # Project up front and work off the result. It is what the caller gets back,
    # and - see `_cull_backfaces` - it is also all the cull needs, so the depth
    # column is never widened and the (M, 3, 3) block every corner would
    # otherwise be gathered into is never built. That block is the single
    # largest allocation the old version made, and reading it a column at a time
    # strided over every triangle cost more than the arithmetic it fed.
    xy = np.ascontiguousarray(vertices[:, list(xy_ix)], dtype=np.float64)
    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]

    raw = None
    if smooth:
        # Vertex normals take a contribution from every face, back-facing ones
        # included, so smooth shading needs the full cross whatever happens.
        # Compute it once off contiguous corners and let the cull read its sign
        # off the same array. The cross product's length is twice the triangle's
        # area, which is exactly the weighting we want when accumulating vertex
        # normals - so normalise it late.
        v3 = np.asarray(vertices, dtype=np.float64)
        p = v3[f0]
        raw = np.cross(v3[f1] - p, v3[f2] - p)
        del p
        keep = np.flatnonzero(raw[:, depth_ix] * front > 0)
    else:
        keep = _cull_backfaces(xy, faces, front * _cull_sign(xy_ix, depth_ix))

    if order:
        vd = vertices[:, depth_ix]
        depth = (vd[f0[keep]].astype(np.float64) + vd[f1[keep]] + vd[f2[keep]]) / 3
        o = np.argsort(depth * front)
        ix, depth = keep[o], depth[o]
    else:
        ix, depth = keep, None

    kept = faces[ix]
    if smooth:
        vn = vertex_normals(faces, raw, len(vertices))
        del raw
        out = _normalize(vn[kept].mean(axis=1))
    elif normals:
        # only the survivors need a normal, which is about half the mesh
        v3 = np.asarray(vertices, dtype=np.float64)
        p = v3[kept[:, 0]]
        out = _normalize(np.cross(v3[kept[:, 1]] - p, v3[kept[:, 2]] - p))
    else:
        out = None

    return xy[kept], out, depth, ix


def mesh_rings(
    vertices: np.ndarray,
    faces: np.ndarray,
    xy_ix: Tuple[int, int],
    depth_ix: int,
    front: int = 1,
    smooth: bool = False,
    normals: bool = True,
    order: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], np.ndarray]:
    """`mesh_faces`, with each triangle closed into a ring, plus the bounding box.

    What a renderer actually wants. A path fill needs each triangle closed - its
    first corner repeated at the end - and the axes need to know what area the
    result covers; asking for both here is what lets fastcore produce them in the
    same pass that culls and sorts, rather than in two more walks over a buffer
    four times the size of the mesh's vertices.

    The triangles are still there: `rings[:, :3]` is exactly what `mesh_faces`
    returns, as a view rather than a copy.

    Parameters
    ----------
    As `mesh_faces`.

    Returns
    -------
    rings :     (K, 4, 2) array
                Projected front-facing triangles, each closed by a repeat of its
                first corner. Furthest first unless `order` is off.
    bbox :      (4,) array
                `[xmin, ymin, xmax, ymax]` over `rings`. Infinities if nothing
                survived the cull.
    normals :   (K, 3) array or None
    depth :     (K,) array or None
    ix :        (K,) array
                As `mesh_faces`.

    """
    vertices = np.asarray(vertices)
    faces = np.asarray(faces)

    if _projects_on_fastcore(vertices, smooth):
        rings, bbox, ix, depth, out = _project_on_fastcore(
            vertices, faces, xy_ix, depth_ix, front, normals, order
        )
        return rings, bbox, out, depth, ix

    tri, out, depth, ix = mesh_faces(
        vertices, faces, xy_ix, depth_ix, front, smooth, normals, order
    )
    rings = np.empty((len(tri), 4, 2), dtype=np.float64)
    rings[:, :3] = tri
    rings[:, 3] = tri[:, 0]

    if not len(tri):
        return rings, _EMPTY_BBOX.copy(), out, depth, ix

    # the corners are all that is in the rings, so box them rather than the repeats
    flat = tri.reshape(-1, 2)
    bbox = np.concatenate([flat.min(axis=0), flat.max(axis=0)])
    return rings, bbox, out, depth, ix


#: What a bounding box over nothing is, matching what fastcore returns: an empty
#: box that any real point widens, rather than a zero-sized one at the origin.
_EMPTY_BBOX = np.array([np.inf, np.inf, -np.inf, -np.inf])


def _projects_on_fastcore(vertices: np.ndarray, smooth: bool) -> bool:
    """Whether `project_mesh_2d` can take this one.

    Smooth shading weights every face's normal into its vertices, back-facing ones
    included, which fastcore does not do - so that path stays here. The face
    indices also go over as `uint32`, which stops being enough at a vertex count
    no mesh has ever reached, but is cheap to rule out.
    """
    return (
        not smooth
        and hasattr(utils.fastcore, "project_mesh_2d")
        and len(vertices) <= np.iinfo(np.uint32).max
    )


def _project_on_fastcore(vertices, faces, xy_ix, depth_ix, front, normals, order):
    """Cull, sort, project and box in one parallel pass.

    All four are memory-bound walks over the same arrays, and written separately
    each one produces an intermediate that only the next one reads - on a 17M-face
    mesh that is 1.23 s and 900 MB of buffers, against 0.13 s here.
    """
    return utils.fastcore.project_mesh_2d(
        vertices,
        faces,
        (int(xy_ix[0]), int(xy_ix[1])),
        int(depth_ix),
        int(front),
        order=bool(order),
        normals=bool(normals),
    )


def _cull_sign(xy_ix: Tuple[int, int], depth_ix: int) -> int:
    """+1 if `xy_ix` is already the cyclic pair for `depth_ix`, else -1.

    `cross(e1, e2)[depth_ix]` is a 2x2 determinant of the two *other* columns,
    taken in cyclic order. `xy_ix` is that same pair of columns but in whichever
    order the view asked for, so swapping them flips the sign of the determinant
    and with it which side of the surface the cull keeps.
    """
    return 1 if tuple(xy_ix) == ((depth_ix + 1) % 3, (depth_ix + 2) % 3) else -1


def _cull_backfaces(xy: np.ndarray, faces: np.ndarray, sign: int) -> np.ndarray:
    """Indices of the faces that wind `sign`-wards once projected onto `xy`.

    Telling front from back only needs the sign of the face normal's depth
    component, and that component is a determinant of the two *projected* edges -
    so the cull runs entirely off `xy` and never looks at the depth column or
    builds the other two components of the cross product.

    Done in blocks, which caps the intermediates at a few arrays the length of a
    block rather than of the mesh. That is a bound on what an arbitrarily large
    mesh costs here, and it is also faster, since the intermediates stay in cache.
    """
    parts = []
    for s in range(0, len(faces), _CULL_BLOCK):
        g0 = faces[s : s + _CULL_BLOCK, 0]
        g1 = faces[s : s + _CULL_BLOCK, 1]
        g2 = faces[s : s + _CULL_BLOCK, 2]
        x0, y0 = xy[g0, 0], xy[g0, 1]
        nd = (xy[g1, 0] - x0) * (xy[g2, 1] - y0)
        nd -= (xy[g1, 1] - y0) * (xy[g2, 0] - x0)
        block = np.flatnonzero(nd * sign > 0)
        block += s
        parts.append(block)

    if not parts:
        return np.empty(0, dtype=np.intp)
    return parts[0] if len(parts) == 1 else np.concatenate(parts)


#: Faces per block in `_cull_backfaces`. Large enough that the per-block overhead
#: is noise, small enough that the intermediates are not the peak allocation.
_CULL_BLOCK = 1 << 22


def _normalize(v: np.ndarray) -> np.ndarray:
    """Scale vectors to unit length, leaving zero-length ones alone."""
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(length == 0, 1, length)


def vertex_normals(faces: np.ndarray, cross: np.ndarray, n_vertices: int) -> np.ndarray:
    """Unit vertex normals from the (unnormalized) cross product of each face.

    The length of the cross product is twice the triangle's area, so simply summing
    them up weights each face by its area.
    """
    # bincount rather than `np.add.at`, which is unbuffered and ~3x slower
    flat = faces.ravel()
    vn = [np.bincount(flat, np.repeat(cross[:, k], 3), n_vertices) for k in range(3)]
    return _normalize(np.stack(vn, axis=1))


def background_color(ax):
    """Colour behind whatever is drawn into `ax`."""
    fig = ax.get_figure()
    patches = [fig.patch, fig.figure.patch]  # the same unless in a subfigure
    if ax.axison and ax.get_frame_on():
        patches.insert(0, ax.patch)
    for color in (p.get_facecolor() for p in patches if p.get_visible()):
        # a fully transparent patch tells us nothing about what will show through
        if mcl.to_rgba(color)[3] > 0:
            return color
    return "w"


def fibonacci_sphere(samples: int = 1, randomize: bool = True) -> list:
    """Generate points on a sphere."""
    rnd = 1.0
    if randomize:
        rnd = random.random() * samples

    points = []
    offset = 2.0 / samples
    increment = math.pi * (3.0 - math.sqrt(5.0))

    for i in range(samples):
        y = ((i * offset) - 1) + (offset / 2)
        r = math.sqrt(1 - pow(y, 2))

        phi = ((i + rnd) % samples) * increment

        x = math.cos(phi) * r
        z = math.sin(phi) * r

        points.append([x, y, z])

    return np.array(points)


def make_tube(segments, radii=1.0, tube_points=8, use_normals=True, caps=False):
    """Generate tube mesh (vertices + faces) from lines.

    This code was modified from the vispy library.

    Parameters
    ----------
    segments :      list
                    List of lists of x/y/z coordinates. Segments with just a
                    single point are skipped.
    radii :         float | list of floats | list of lists of floats
                    Either a single radius used for all nodes, one radius per
                    segment or one radius per point, i.e. a list of lists of
                    floats with the same shape as `segments`.
    tube_points :   int
                    Number of points making up the circle of the cross-section
                    of the tube.
    use_normals :   bool
                    If True will rotate tube along its curvature.
    caps :          bool
                    If True will close both ends of each tube.

    Returns
    -------
    vertices :      np.ndarray
    faces :         np.ndarray

    """
    # Everything is computed across all segments at once: neurons are made up of
    # hundreds of short segments, and a few numpy calls for each of them add up.
    keep = [i for i, points in enumerate(segments) if len(points) > 1]
    if not keep:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)

    points = np.concatenate([segments[i] for i in keep]).astype(np.float64)
    lengths = np.array([len(segments[i]) for i in keep])
    last = np.cumsum(lengths) - 1
    first = last - lengths + 1

    if not isinstance(radii, Iterable):
        radius = np.full(len(points), radii, dtype=np.float64)
    else:
        # each segment can have either one radius or one per point
        radius = np.concatenate(
            [
                # `broadcast_to` is slow, so only use it if there is a need to
                r if np.ndim(r) and len(r) == n else np.broadcast_to(r, n)
                for r, n in zip((radii[i] for i in keep), lengths.tolist())
            ]
        ).astype(np.float64)

    if use_normals:
        normals, binormals = _tube_frames(points, first, last)
    else:
        normals = binormals = np.ones_like(points)

    # One ring of vertices around each point
    v = np.arange(tube_points, dtype=np.float64) / tube_points * 2 * np.pi
    cx = (-np.cos(v) * radius[:, None])[..., None] * normals[:, None]
    cy = (np.sin(v) * radius[:, None])[..., None] * binormals[:, None]
    vertices = (points[:, None] + cx + cy).reshape(-1, 3)

    # Two triangles for each side of the tube between a point and the next
    start = np.delete(np.arange(len(points)), last)[:, None] * tube_points
    here = np.arange(tube_points)
    after = np.roll(here, -1)
    a, d = start + here, start + after
    b, c = a + tube_points, d + tube_points
    faces = np.stack([a, b, d, b, c, d], axis=-1).reshape(-1, 3)

    if caps:
        # Close the first and last ring with a fan of triangles. They have to face
        # in opposite directions for both of them to face outwards.
        k = np.arange(1, tube_points - 1)
        fan = np.stack([np.zeros_like(k), k, k + 1], axis=-1)
        front = first[:, None, None] * tube_points + fan
        back = last[:, None, None] * tube_points + fan[:, ::-1]
        faces = np.concatenate([faces, front.reshape(-1, 3), back.reshape(-1, 3)])

    return vertices, faces


def _tube_frames(points, first, last):
    """Calculate normals and binormals for tubes along one or more lines.

    Starts each line with an arbitrary normal and then carries it along, turning
    it by as much as the line itself turns. That keeps the tubes from twisting.

    Based on code from the vispy library.

    Parameters
    ----------
    points :        (N, 3) array
                    Points of all lines, one line after the other.
    first, last :   (M, ) arrays
                    Indices of the first and last point of each line.

    Returns
    -------
    normals, binormals :    (N, 3) arrays

    """
    epsilon = 0.0001

    tangents = np.empty_like(points)
    tangents[1:-1] = points[2:] - points[:-2]
    tangents[first] = points[first + 1] - points[first]
    tangents[last] = points[last] - points[last - 1]

    # Duplicate points and the tips of U-turns have no direction of their own: use that
    # of the closest point before or, failing that, after them on the same line
    known = (tangents != 0).any(axis=1)
    if not known.all():
        ix = np.arange(len(points))
        lengths = last - first + 1
        before = np.maximum.accumulate(np.where(known, ix, -1))
        after = np.minimum.accumulate(np.where(known, ix, len(ix))[::-1])[::-1]
        source = np.where(before >= np.repeat(first, lengths), before, after)
        # all points of the line are the same
        nowhere = source > np.repeat(last, lengths)
        tangents = tangents[np.where(nowhere, 0, source)]
        tangents[nowhere] = (1, 0, 0)
    tangents = _normalize(tangents)

    # Initial normals: perpendicular to the tangent, built from its smallest component
    t0 = tangents[first]
    helper = np.zeros_like(t0)
    helper[np.arange(len(t0)), np.abs(t0).argmin(axis=1)] = 1
    initial = _normalize(np.cross(t0, np.cross(t0, helper)))

    # Axis and angle of the turn from each point to the next
    axes = np.cross(tangents[:-1], tangents[1:])
    sin = np.linalg.norm(axes, axis=1)
    cos = np.sum(tangents[:-1] * tangents[1:], axis=1)
    turns = sin > epsilon
    axes[turns] /= sin[turns, None]

    # Lines that double back on themselves must not turn the tube around: that would
    # connect opposite sides of the rings and pinch it. Keep the rings as they are.
    reversals = np.r_[0, np.cumsum(~turns & (cos < 0))]
    reversals -= np.repeat(reversals[first], last - first + 1)
    sides = np.where(reversals % 2, -1, 1)

    # Each normal depends on the previous one, so this has to be a loop. Plain
    # floats are a lot faster than calling numpy for one vector at a time.
    turns, axes, cos, sin = (a.tolist() for a in (turns, axes, cos, sin))
    normals = []
    for start, end, (nx, ny, nz) in zip(first.tolist(), last.tolist(), initial.tolist()):
        normals.append((nx, ny, nz))
        for i in range(start, end):
            if turns[i]:
                # Rodrigues' rotation formula
                (x, y, z), c, s = axes[i], cos[i], sin[i]
                d = (x * nx + y * ny + z * nz) * (1 - c)
                nx, ny, nz = (
                    nx * c + (y * nz - z * ny) * s + x * d,
                    ny * c + (z * nx - x * nz) * s + y * d,
                    nz * c + (x * ny - y * nx) * s + z * d,
                )
            normals.append((nx, ny, nz))
    normals = np.array(normals)

    return normals, np.cross(tangents, normals) * sides[:, None]
