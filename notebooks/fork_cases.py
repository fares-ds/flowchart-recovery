"""Generate held-out node-localization probes from explicit Graphviz graphs and routes."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import PIL
from PIL import ImageFont

from generated_diagrams import reference_and_png, render_svg


DATA = Path(__file__).resolve().parents[1] / 'data' / 'fork-study'
FEATURES = ('fork', 'merge', 'blank', 'adjacent', 'cycle')
VARIANTS = ('control', 'treatment')
LABELS = 'Plan Draft Proof Pick Pack Ship Scan Seal Stage Hold Sort Load Clear Issue Gate'.split()


def layout(feature, seed, treatment, fork_x, spread):
    """Assign six motif nodes and two scored connectors. Each motif keeps the same focal pairs."""
    if feature in ('fork', 'merge'):
        centers = [(0, 0), (215, -spread), (215, spread), (337, -89), (337, 90), (463, 4)]
        upper = [(fork_x, 0), (fork_x, -spread)]
        lower = [(fork_x, 0), (fork_x, spread)]
        edges = [(0, 1, upper), (0, 2, lower), (1, 3, []), (2, 4, []), (3, 5, []), (4, 5, [])]
        if treatment:
            edges.append((1, 2, []))
        if feature == 'merge':
            edges = [(b, a, bends[::-1]) for a, b, bends in edges]
        probe = [0, 1, 2]
    elif feature == 'blank':
        centers = [(0, 0), (126, 0), (258, -spread), (258, spread), (382, -spread), (382, spread)]
        junction = 182
        edges = [(1, 2, [(junction, 0), (junction, -spread)]),
                 (1, 3, [(junction, 0), (junction, spread)]),
                 (0, 1, []), (2, 4, []), (3, 5, []), (5, 4, [])]
        probe = [1]
    elif feature == 'adjacent':
        # Rotation keeps labels upright. Choose center spacing for the matching box dimension.
        dim = 32 if seed % 2 == 0 else 60
        half = (dim + ((4 + seed * 2) if treatment else 44)) / 2
        centers = [(0, 0), (264, -half), (264, half), (120, 0), (390, -84), (390, 84)]
        edges = [(3, 1, []), (3, 2, []), (0, 3, []), (1, 4, []), (2, 5, []), (4, 5, [])]
        probe = [1, 2]
    elif feature == 'cycle':
        centers = [(0, -72), (224, -72), (224, 88), (0, 88), (110, 7), (365, 8)]
        edges = [(0, 4, []), (4, 2, []), (0, 1, []), (1, 2, []), (2, 3, []), (1, 5, [])]
        if treatment:
            edges.append((3, 0, []))
        probe = [4]
    else:
        raise ValueError(f'Unknown feature {feature}')
    focal = [(a, b) for a, b, _ in edges[:2]]
    # A split/rejoin upstream or downstream of the probe gives every graph ten nodes.
    # Notebook 07's source graphs had at most nine, regardless of their node names.
    ax, ay = centers[0]
    centers += [(ax-332, ay), (ax-228, ay-55), (ax-228, ay+55), (ax-111, ay)]
    context = [(6, 7, []), (6, 8, []), (7, 9, []), (8, 9, []), (9, 0, [])]
    edges.extend((b, a, []) if feature == 'merge' else (a, b, []) for a, b, _ in context)
    return centers, edges, focal, probe


def make_graph(feature, seed, variant):
    if feature not in FEATURES or not 0 <= seed < 4 or variant not in VARIANTS:
        raise ValueError(f'Unknown probe: {feature}, {seed}, {variant}')
    rng = random.Random(49733 + 101 * FEATURES.index(feature) + seed)
    centers, edges, focal, probe = layout(feature, seed, variant == 'treatment',
                                         rng.randint(83, 119), rng.randint(61, 76))
    def orient(p):
        x, y = p
        return ((x, y), (-y, x), (-x, -y), (y, -x))[seed]

    centers = list(map(orient, centers))
    sizes = [(rng.randint(54, 69), rng.randint(29, 38)) for _ in centers]
    if feature == 'adjacent':
        sizes[1] = sizes[2] = (60, 32)
    labels = rng.sample(LABELS, len(centers))
    if feature == 'cycle' or (feature == 'blank' and variant == 'treatment'):
        labels[probe[0]] = ''
    color = ('#263747', '#252729', '#303333', '#262333')[seed]
    fill = ('white', '#edf3f8', '#faf6ed', 'white')[seed]
    pen = (1.05, 1.35, 1.65, 1.2)[seed]
    arrow = (.85, 1.0, .82, 1.08)[seed]
    scale = (1.15, 1.4, 1., 1.22)[seed]
    dot = ['digraph F {', 'graph [pad=0,margin=0,bgcolor=white,outputorder=edgesfirst];',
           f'node [shape=box,style=filled,fixedsize=true,fontname=Aileron,fontsize=11,color="{color}",fillcolor="{fill}"];',
           f'edge [color="{color}",penwidth={pen},arrowsize={arrow},arrowhead=normal];']
    for i, ((x, y), (w, h), label) in enumerate(zip(centers, sizes, labels, strict=True)):
        dot.append(f'n{i} [pos="{x},{-y}!",width={w/72:.6f},height={h/72:.6f},label="{label}"];')
    # Fix extents using the stable surrounding nodes, keeping both pair images registered.
    xs, ys = zip(*centers)
    for i, (x, y) in enumerate(((min(xs)-49, min(ys)-49), (max(xs)+49, max(ys)+49))):
        dot.append(f'frame{i} [style=invis,shape=point,width=0,height=0,label="",pos="{x},{-y}!"];')

    def port(index, neighbor):
        x, y = centers[index]
        w, h = sizes[index]
        dx, dy = neighbor[0] - x, neighbor[1] - y
        unit = 1 / max(abs(dx) / (w/2), abs(dy) / (h/2))
        return x + dx * unit, y + dy * unit

    def pos(point):
        return f'{point[0]:.4f},{-point[1]:.4f}'
    for a, b, bends in edges:
        route = [centers[a], *map(orient, bends), centers[b]]
        route[0], route[-1] = port(a, route[1]), port(b, route[-2])
        tx, ty = route[-1]
        dx, dy = tx-route[-2][0], ty-route[-2][1]
        inset = 10*arrow / math.hypot(dx, dy)
        route[-1] = tx-inset*dx, ty-inset*dy
        points = [route[0]]
        for (sx, sy), (ex, ey) in zip(route, route[1:]):
            points.extend((sx+(ex-sx)*t, sy+(ey-sy)*t) for t in (1/3, 2/3, 1.))
        path = ' '.join(map(pos, points))
        dot.append(f'n{a} -> n{b} [pos="e,{pos((tx, ty))} {path}"];')
    return ('\n'.join(dot + ['}', '']), [f'n{a}->n{b}' for a, b in focal], scale,
            [f'n{i}' for i in probe])


def generate(output, viz_module=None):
    from resvg_py import __version__ as resvg_version

    specs = []
    for feature in FEATURES:
        for seed in range(4):
            for variant in VARIANTS:
                pair = f'fresh-{feature}-{seed:02d}'
                case = dict(id=f'{pair}-{variant}', split='fresh', feature=feature, pair_id=pair, variant=variant)
                specs.append((case, *make_graph(feature, seed, variant)))
    version, svgs = render_svg([dot for _, dot, *_ in specs], viz_module)
    (output/'images').mkdir(parents=True, exist_ok=True)
    cases = []
    with TemporaryDirectory() as tmp:
        font = Path(tmp)/'Aileron.ttf'
        font.write_bytes(ImageFont.load_default().font_bytes)
        for (case, dot, focal, scale, probe), svg in zip(specs, svgs, strict=True):
            png, geometry = reference_and_png(svg, focal, scale, font)
            # A genuinely empty label has no SVG <text> element.
            for node in geometry['nodes']:
                node['label'] = node['label'] or ''
            image = f'images/{case["id"]}.png'
            (output/image).write_bytes(png)
            cases.append(dict(**case, image=image, image_sha256=sha256(png).hexdigest(),
                              dot_sha256=sha256(dot.encode()).hexdigest(), probe_nodes=probe, **geometry))
    manifest = dict(schema_version=1, renderer=dict(graphviz=version, rasterizer=f'resvg-py {resvg_version}',
                    font=f'Pillow {PIL.__version__} bundled Aileron'), cases=cases)
    (output/'manifest.json').write_text(json.dumps(manifest, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DATA)
    parser.add_argument('--viz-module', type=Path, help='path to @viz-js/viz/dist/viz.cjs')
    parser.add_argument('--print-dot', metavar='CASE_ID')
    args = parser.parse_args()
    if args.print_dot:
        split, feature, seed, variant = args.print_dot.split('-')
        if split != 'fresh':
            parser.error('Only fresh probe IDs are available.')
        print(make_graph(feature, int(seed), variant)[0], end='')
    else:
        generate(args.output, args.viz_module)
