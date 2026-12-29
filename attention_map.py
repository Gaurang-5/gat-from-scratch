"""Render one measured neighborhood from train.py using only the Python standard library."""

import argparse
import json
from math import isclose
from pathlib import Path


def draw(report):
    sample = report["first_run_attention"]
    heads = sample["heads"]
    nodes = sample["sources"]
    target = sample["target"]
    seed = report["runs"][0]["seed"]
    width, height = 220 + len(heads) * 110, 171 + 54 * len(nodes)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title">',
        f'<title id="title">First-layer attention received by node {target} on {report["dataset"]}</title>',
        '<rect width="100%" height="100%" rx="18" fill="#f1f6f9"/>',
        '<g font-family="Helvetica Neue,Arial,sans-serif" fill="#142e45">',
        f'<text x="30" y="42" font-size="26" font-weight="bold">{report["dataset"]} '
        f'&#183; Attention received by node {target}</text>',
        f'<text x="{width-30}" y="41" text-anchor="end" font-size="18">Layer 1 &#183; Seed {seed}</text>',
        '<g font-size="19"><text x="30" y="90">Source</text>',
    ]
    for row, node in enumerate(nodes):
        label = f"{node} (self)" if node == target else str(node)
        svg.append(f'<text x="30" y="{134+54*row}" font-weight="bold">{label}</text>')
    for col, scores in enumerate(heads):
        if len(scores) != len(nodes) or not isclose(sum(scores), 1.0, abs_tol=1e-6):
            raise ValueError("Each head must assign unit mass to this neighborhood")
        cx = 243 + 110 * col
        svg.append(f'<text x="{cx}" y="90" text-anchor="middle">Head {col+1}</text>')
        for row, weight in enumerate(scores):
            y = 105 + 54 * row
            ratio = weight * len(nodes)
            # Use a fixed diverging scale centred on uniform attention.
            color = "#009b87" if ratio >= 1 else "#ec9249"
            opacity = 0.08 + min(0.46, 3 * abs(ratio - 1))
            svg += [
                f'<rect x="{cx-52}" y="{y}" rx="6" width="104" height="48" '
                f'fill="{color}" opacity="{opacity:.3f}"/>',
                f'<text x="{cx}" y="{y+31}" text-anchor="middle">{weight:.2%}</text>',
            ]
    svg += [
        '</g>',
        f'<text x="30" y="{height-25}" font-size="17">Uniform weight = {1/len(nodes):.2%}</text>',
        f'<text x="{width-30}" y="{height-25}" text-anchor="end" font-size="17">'
        '<tspan fill="#006659">Teal above uniform</tspan> &#183; '
        '<tspan fill="#974707">Orange below uniform</tspan></text>',
        '</g></svg>',
    ]
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, nargs="?", default=Path("results/cora.json"))
    parser.add_argument("--output", type=Path, default=Path("assets/attention.svg"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(draw(json.loads(args.report.read_text())))
