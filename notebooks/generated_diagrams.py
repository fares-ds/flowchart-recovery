"""Render controlled, paired arrow experiments from explicit Graphviz DOT graphs.

Only regeneration needs Graphviz and resvg-py. The checked-in PNGs and manifest
can be scored with the usual notebook environment. All reference coordinates
are extracted from the Graphviz SVG that is rasterized to make the input.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
import shutil
import subprocess
import tempfile
from xml.etree import ElementTree as ET

import PIL
from PIL import ImageFont

DATA = Path(__file__).resolve().parents[1] / 'data' / 'generated-arrows'
FEATURES = ('crossing', 'branch', 'dashed')
SPLITS = ('dev', 'test')
VARIANTS = ('control', 'treatment')
PAIRS = 12
LABELS = 'Read Load Check Parse Save Send Store Fetch Build Edit Clean Open Test Print Start End'.split()
SVG = '{http://www.w3.org/2000/svg}'


def make_graph(split, feature, pair, variant):
    """Only the intervention can see variant. Layout, style and node IDs are paired."""
    seed = 104729 * (1 + SPLITS.index(split)) + 257 * FEATURES.index(feature) + pair
    rng = random.Random(seed)
    y = 120 + rng.randrange(-8, 9)
    a = (100, y)
    b = (305 + rng.randrange(-5, 6), y)
    arm = rng.randrange(74, 88)
    if feature == 'crossing':
        x = b[0] - 12
        centers = [a, b, (x, y-112), (x, y+112)]
        detour = x + (arm if variant == 'control' else -arm)
        routes = [(0, 1, [], True), (2, 3, [(x, y-62), (detour, y-62),
                  (detour, y+61), (x, y+61)], True), (0, 2, [(a[0], y-112)], False)]
    elif feature == 'branch':
        centers = [a, (b[0], y-arm), (b[0], y+arm)]
        fork = (rng.randint(165, 215), y)
        routes = [(0, 1, [fork, (fork[0], y-arm)], True), (2, 1, [], False)]
        if variant == 'treatment':
            routes.append((0, 2, [fork, (fork[0], y+arm)], True))
    else:
        # The same dashed intervention on a straight, diagonal, or elbow route.
        dy = (0, 61, 71)[pair % 3]
        centers = [a, (b[0], y+dy), (b[0], y+dy+87)]
        bends = [(b[0]-87, y), (b[0]-87, y+dy)] if pair % 3 == 2 else []
        routes = [(0, 1, bends, True), (1, 2, [], False)]

    # Different graph orders guarantee graph-disjoint splits even up to node relabeling.
    total = (4 if split == 'dev' else 7) + pair % 3
    last = 0
    for i in range(total - len(centers)):
        idx = len(centers)
        centers.append((a[0]-(i+1)*89, y+rng.choice((-26, 0, 26))))
        start, end = (idx, last) if rng.randrange(3) else (last, idx)
        routes.append((start, end, [], False))
        last = idx

    turn = pair % 4
    def orient(p):
        x, y = p
        return ((x, y), (-y, x), (-x, -y), (y, -x))[turn]

    centers = list(map(orient, centers))
    labels = rng.sample(LABELS, len(centers))
    sizes = [(rng.randrange(51, 64), rng.randrange(26, 33)) for _ in centers]
    fill = rng.choice(('#ffffff', '#eff5fa', '#fbf6e9'))
    color = rng.choice(('#202020', '#27394a', '#333333'))
    pen = (1.0, 1.35, 1.7)[pair % 3]
    head_size = (.72, .93, 1.10, .83)[pair % 4]
    scale = (1., 1.25, 1.5)[(pair // 2) % 3]
    lines = ['digraph G {', 'graph [pad=0,margin=0,bgcolor=white,outputorder=edgesfirst];',
             f'node [shape=box,style=filled,fixedsize=true,fontname=Aileron,fontsize=11,color="{color}",fillcolor="{fill}"];',
             f'edge [color="{color}",penwidth={pen},arrowsize={head_size},arrowhead=normal];']
    for i, ((x, y0), (w, h), label) in enumerate(zip(centers, sizes, labels)):
        lines.append(f'n{i} [label="{label}",pos="{x},{-y0}!",width={w/72:.6f},height={h/72:.6f}];')
    # Hold the viewport fixed even when a treatment moves a bend beyond all nodes.
    xs, ys = zip(*centers)
    for i, (x, y0) in enumerate(((min(xs)-115, min(ys)-115), (max(xs)+115, max(ys)+115))):
        lines.append(f'frame{i} [style=invis,shape=point,width=0,height=0,label="",pos="{x},{-y0}!"];')

    def port(i, toward):
        x, y0 = centers[i]
        dx, dy = toward[0]-x, toward[1]-y0
        w, h = sizes[i]
        fraction = 1 / max(abs(dx)/(w/2), abs(dy)/(h/2))
        return (x + fraction*dx, y0 + fraction*dy)

    focal = []
    for src, dst, bends, focus in routes:
        route = [centers[src], *map(orient, bends), centers[dst]]
        route[0], route[-1] = port(src, route[1]), port(dst, route[-2])
        tip = route[-1]
        dx, dy = tip[0]-route[-2][0], tip[1]-route[-2][1]
        length = math.hypot(dx, dy)
        inset = head_size * 10
        route[-1] = (tip[0]-inset*dx/length, tip[1]-inset*dy/length)
        points = [route[0]]
        for (x0, y0), (x1, y1) in zip(route, route[1:]):
            for t in (1/3, 2/3, 1.):
                points.append((x0+(x1-x0)*t, y0+(y1-y0)*t))
        def position(p):
            return f'{p[0]:.3f},{-p[1]:.3f}'
        pos = f'e,{position(tip)} ' + ' '.join(map(position, points))
        stroke = 'dashed' if feature == 'dashed' and variant == 'treatment' and focus else 'solid'
        lines.append(f'n{src} -> n{dst} [pos="{pos}",style={stroke}];')
        if focus:
            focal.append(f'n{src}->n{dst}')
    return '\n'.join(lines + ['}', '']), focal, scale


def render_svg(sources, viz_module):
    if viz_module:
        script = """
          const fs = require('node:fs');
          const viz = require(process.argv[1]);
          viz.instance().then(v => {
            const dots = JSON.parse(fs.readFileSync(0, 'utf8'));
            const svgs = dots.map(s => v.renderString(s, {engine: 'nop2', format: 'svg'}));
            process.stdout.write(JSON.stringify([v.graphvizVersion, svgs]));
          }).catch(e => { console.error(String(e)); process.exit(1); });
        """
        return json.loads(subprocess.check_output(['node', '-e', script, str(viz_module.resolve())],
                                                  input=json.dumps(sources), text=True))
    if not shutil.which('neato'):
        raise SystemExit('Install Graphviz neato or pass --viz-module path/to/@viz-js/viz/dist/viz.cjs.')
    version = subprocess.run(['neato', '-V'], capture_output=True, text=True, check=True).stderr.strip()
    return version, [subprocess.check_output(['neato', '-n2', '-Tsvg'], input=s, text=True) for s in sources]


def reference_and_png(svg, focal, scale, font):
    from resvg_py import svg_to_bytes

    root = ET.fromstring(svg)
    x, y, vw, vh = map(float, root.attrib['viewBox'].split())
    width, height = round(vw*scale), round(vh*scale)
    root.attrib.update(width=str(width), height=str(height), preserveAspectRatio='none')
    group = root.find(SVG+'g')
    transform = re.fullmatch(r'scale\(1 1\) rotate\(0\) translate\(([-.\d]+) ([-.\d]+)\)',
                             group.attrib['transform'])
    if not transform:
        raise ValueError(f'Unsupported Graphviz SVG transform {group.attrib["transform"]!r}')
    ox, oy = map(float, transform.groups())
    def pixel(p):
        return [round((p[0]+ox-x)*width/vw, 2), round((p[1]+oy-y)*height/vh, 2)]
    def points(value):
        return [pixel(tuple(map(float, pair.split(',')))) for pair in value.split()]
    def bounds(coords):
        a, b = zip(*coords)
        return [math.floor(min(a)), math.floor(min(b)), math.ceil(max(a)), math.ceil(max(b))]

    nodes, edges = [], []
    for item in group.findall(SVG+'g'):
        name = item.findtext(SVG+'title')
        polygon = item.find(SVG+'polygon')
        if item.get('class') == 'node':
            nodes.append(dict(id=name, label=item.findtext(SVG+'text'), box=bounds(points(polygon.get('points')))))
        elif item.get('class') == 'edge':
            shaft = item.find(SVG+'path')
            drawing = shaft.get('d')
            if re.findall('[A-Za-z]', drawing) != ['M', 'C']:
                raise ValueError(f'Unsupported Graphviz path {drawing!r}')
            controls = points(drawing.replace('M', '').replace('C', ' '))
            # Each cubic in these DOTs is one straight segment with collinear controls.
            path = controls[::3]
            for i in range(0, len(controls)-1, 3):
                a, b, c, d = controls[i:i+4]
                for q in (b, c):
                    off = abs((d[0]-a[0])*(q[1]-a[1]) - (d[1]-a[1])*(q[0]-a[0]))
                    if off / max(math.dist(a, d), .001) > .12:
                        raise ValueError('Curved reference requires curve sampling')
            head = points(polygon.get('points'))
            a, b = path[-2:]
            tip = max(head, key=lambda p: (p[0]-b[0])*(b[0]-a[0]) + (p[1]-b[1])*(b[1]-a[1]))
            src, dst = name.split('->')
            edges.append(dict(source=src, target=dst, path=path+[tip], head_box=bounds(head),
                              stroke_width=round(float(shaft.get('stroke-width', 1))*width/vw, 3),
                              dashed='stroke-dasharray' in shaft.attrib, changed=name in focal))
    # Pillow bundles the Aileron Regular subset used for all labels. Explicit font
    # loading keeps pixels independent of the fonts installed on the host.
    raw = svg_to_bytes(svg_string=ET.tostring(root, encoding='unicode'), background='white',
                       skip_system_fonts=True, font_files=[str(font)], font_family='Aileron')
    return raw, dict(width=width, height=height, nodes=nodes, edges=edges)


def generate(output, splits, viz_module=None):
    from resvg_py import __version__ as resvg_version

    output.mkdir(parents=True, exist_ok=True)
    (output/'images').mkdir(exist_ok=True)
    specs = []
    for split in splits:
        for feature in FEATURES:
            for pair in range(PAIRS):
                pair_id = f'{split}-{feature}-{pair:02d}'
                for variant in VARIANTS:
                    dot, focal, scale = make_graph(split, feature, pair, variant)
                    case = dict(id=f'{pair_id}-{variant}', split=split, feature=feature, pair_id=pair_id,
                                variant=variant)
                    specs.append((case, dot, focal, scale))
    version, svgs = render_svg([dot for _, dot, _, _ in specs], viz_module)
    renderer = dict(graphviz=version, rasterizer=f'resvg-py {resvg_version}', font=f'Pillow {PIL.__version__} bundled Aileron')
    cases = []
    manifest = output/'manifest.json'
    if manifest.exists() and set(splits) != set(SPLITS):
        prior = json.loads(manifest.read_text())
        if prior['renderer'] != renderer:
            raise ValueError('Use both splits when changing renderers.')
        cases = [c for c in prior['cases'] if c['split'] not in splits]
    with tempfile.TemporaryDirectory() as tmp:
        font = Path(tmp)/'Aileron.ttf'
        font.write_bytes(ImageFont.load_default().font_bytes)
        for (case, dot, focal, scale), svg in zip(specs, svgs, strict=True):
            png, reference = reference_and_png(svg, focal, scale, font)
            image = f'images/{case["id"]}.png'
            (output/image).write_bytes(png)
            cases.append(dict(**case, image=image, image_sha256=sha256(png).hexdigest(),
                              dot_sha256=sha256(dot.encode()).hexdigest(), **reference))
    # Compact one case per line so diffs and per-file size stay manageable.
    cases.sort(key=lambda case: case['id'])
    header = dict(schema_version=1, renderer=renderer, coordinate_system='native PNG pixels from top left',
                  split_design='dev 4-6 nodes; test 7-9 nodes; 12 seeds per feature and split')
    prefix = json.dumps(header, indent=2)[:-2]
    payload = prefix + ',\n  "cases": [\n' + ',\n'.join('    '+json.dumps(c, separators=(',', ':')) for c in cases) + '\n  ]\n}\n'
    manifest.write_text(payload)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DATA)
    parser.add_argument('--viz-module', type=Path, help='local @viz-js/viz dist/viz.cjs, as an alternative to Graphviz neato')
    parser.add_argument('--split', choices=SPLITS, action='append', help='default: regenerate both splits')
    parser.add_argument('--print-dot', metavar='CASE_ID', help='print the exact DOT source for one generated case')
    args = parser.parse_args()
    if args.print_dot:
        split, feature, pair, variant = args.print_dot.split('-')
        if split not in SPLITS or feature not in FEATURES or variant not in VARIANTS or not 0 <= int(pair) < PAIRS:
            parser.error('unknown case ID')
        print(make_graph(split, feature, int(pair), variant)[0], end='')
    else:
        print(f'{len(generate(args.output, args.split or SPLITS, args.viz_module))} cases in {args.output}')


if __name__ == '__main__':
    main()
