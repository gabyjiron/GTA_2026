"""Build the final layered SVG.

Layout (one SVG, two panels side by side):

    +---------------------------+   +---------------------------+
    | SOURCE PANEL              |   | F13 ILLUSTRATION PANEL    |
    |  original X-ray (image)   |   |  generated, illustrative  |
    |  tone trace   (vector)    |   |  NOT aligned to patient   |
    |  edges / body / lungs     |   |                           |
    +---------------------------+   +---------------------------+

The F13 artwork is never overlaid on the source geometry: it has no
coordinates tied to the patient, so placing it on top would imply an
alignment that does not exist.
"""

from __future__ import annotations

import base64
import json
import re
import xml.etree.ElementTree as ET
from html import escape

import cv2

from .xray import Layer, XrayImage

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)

UNSAFE_TAGS = {"script", "foreignObject", "iframe", "object", "embed", "audio", "video"}


def sanitize_svg(svg_text: str, id_prefix: str) -> ET.Element:
    """Parse an SVG, strip anything executable or external, and prefix IDs.

    The F13 docs say its SVG has no scripts or external files, but we embed it
    in our own document, so we enforce that rather than trust it. Prefixing IDs
    stops its gradients/clipPaths colliding with ours.
    """
    root = ET.fromstring(svg_text.strip())
    for parent in list(root.iter()):
        for child in list(parent):
            if child.tag.split("}")[-1] in UNSAFE_TAGS:
                parent.remove(child)

    for el in root.iter():
        for attr in list(el.attrib):
            local = attr.split("}")[-1]
            val = el.attrib[attr]
            if local.lower().startswith("on"):
                del el.attrib[attr]
            elif local == "href" and not (val.startswith("#") or val.startswith("data:image/")):
                del el.attrib[attr]
            elif local == "id":
                el.attrib[attr] = f"{id_prefix}{val}"
            elif local == "href" and val.startswith("#"):
                el.attrib[attr] = f"#{id_prefix}{val[1:]}"
            elif "url(#" in val:
                el.attrib[attr] = re.sub(r"url\(#([^)]+)\)", rf"url(#{id_prefix}\1)", val)
        if el.tag.split("}")[-1] == "style" and el.text:
            el.text = re.sub(r"url\(#([^)]+)\)", rf"url(#{id_prefix}\1)", el.text)
            el.text = re.sub(r"#([A-Za-z_][\w-]*)\s*\{", rf"#{id_prefix}\1 {{", el.text)
    return root


def _viewbox(root: ET.Element) -> tuple[float, float, float, float]:
    vb = root.get("viewBox")
    if vb:
        return tuple(float(v) for v in re.split(r"[ ,]+", vb.strip()))  # type: ignore[return-value]
    w = float(re.sub(r"[^\d.]", "", root.get("width", "1024")) or 1024)
    h = float(re.sub(r"[^\d.]", "", root.get("height", "1024")) or 1024)
    return (0.0, 0.0, w, h)


def _layer_xml(layer: Layer, visible: bool = True) -> str:
    attrs = (
        f'id="{layer.id}" data-provenance="{layer.provenance}" '
        f'data-method="{escape(layer.method)}" data-review-status="{layer.review_status}"'
    )
    if not visible:
        attrs += ' style="display:none"'
    out = [f"<g {attrs}><title>{escape(layer.title)} [{layer.provenance}]</title>"]
    for p in layer.paths:
        a = " ".join(f'{k}="{escape(str(v))}"' for k, v in p.items())
        out.append(f"<path {a}/>")
    out.append("</g>")
    return "".join(out)


def _embed_original(x: XrayImage, max_side: int = 1600) -> str:
    img = x.original
    h, w = img.shape
    f = min(1.0, max_side / max(h, w))
    if f < 1:
        img = cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert ok
    b64 = base64.b64encode(buf.tobytes()).decode()
    return (
        f'<image id="original-xray" data-provenance="original" x="0" y="0" width="{x.width}" height="{x.height}" '
        f'preserveAspectRatio="none" href="data:image/jpeg;base64,{b64}"><title>Original image (unmodified pixels, downsampled for embedding)</title></image>'
    )


def source_svg(x: XrayImage, layers: list[Layer], *, embed_original: bool, hidden: set[str] = frozenset()) -> str:
    """Stand-alone SVG of the source panel only, in original pixel coordinates."""
    body = [f'<rect width="{x.width}" height="{x.height}" fill="#000"/>']
    if embed_original:
        body.append(_embed_original(x))
    body += [_layer_xml(l, l.id not in hidden) for l in layers]
    return (
        f'<svg xmlns="{SVG_NS}" xmlns:xlink="{XLINK_NS}" width="{x.width}" height="{x.height}" '
        f'viewBox="0 0 {x.width} {x.height}">{"".join(body)}</svg>'
    )


def compose(
    x: XrayImage,
    layers: list[Layer],
    *,
    f13_svg: str | None,
    f13_prompt: str | None,
    embed_original: bool,
    hidden: set[str] = frozenset(),
    provenance: dict,
) -> str:
    W, H = x.width, x.height
    gap = round(W * 0.04)
    header = round(H * 0.06)
    panel_h = H
    total_w = W * 2 + gap if f13_svg else W
    total_h = panel_h + header
    font = max(16, round(H * 0.022))

    parts = [
        f'<svg xmlns="{SVG_NS}" xmlns:xlink="{XLINK_NS}" width="{total_w}" height="{total_h}" '
        f'viewBox="0 0 {total_w} {total_h}" font-family="Helvetica, Arial, sans-serif">',
        f"<metadata id=\"anatovector-provenance\">{escape(json.dumps(provenance, indent=1))}</metadata>",
        f'<rect width="{total_w}" height="{total_h}" fill="#ffffff"/>',
        # --- source panel
        f'<text x="0" y="{header * 0.65:.0f}" font-size="{font}" fill="#111">Source-derived trace of the input image</text>',
        f'<g id="source-panel" transform="translate(0,{header})">',
        f'<rect width="{W}" height="{H}" fill="#000"/>',
    ]
    if embed_original:
        parts.append(_embed_original(x))
    parts += [_layer_xml(l, l.id not in hidden) for l in layers]
    parts.append("</g>")

    if f13_svg:
        root = sanitize_svg(f13_svg, "f13-")
        vx, vy, vw, vh = _viewbox(root)
        s = min(W / vw, H / vh)
        ox = W + gap + (W - vw * s) / 2
        oy = header + (H - vh * s) / 2
        inner = "".join(ET.tostring(c, encoding="unicode") for c in root)
        parts += [
            f'<text x="{W + gap}" y="{header * 0.65:.0f}" font-size="{font}" fill="#111">'
            f"F13 illustration (generated, illustrative, not patient-specific)</text>",
            f'<rect x="{W + gap}" y="{header}" width="{W}" height="{H}" fill="#fafafa" stroke="#ddd"/>',
            f'<g id="f13-illustration" data-provenance="illustrative" data-prompt="{escape(f13_prompt or "")}" '
            f'transform="translate({ox:.1f},{oy:.1f}) scale({s:.4f}) translate({-vx},{-vy})">{inner}</g>',
        ]
    parts.append("</svg>")
    return "".join(parts)
