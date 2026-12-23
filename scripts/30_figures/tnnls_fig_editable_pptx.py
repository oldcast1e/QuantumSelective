#!/usr/bin/env python
"""Rebuild a TikZ figure PDF as an editable PowerPoint slide made of native shapes and text.

Two interpreters are needed because PyMuPDF and python-pptx live in different environments.

  extract <pdf> <prefix> [px_per_pt]            (PyMuPDF, numpy, Pillow)
      writes <prefix>.json, <prefix>_full.png, <prefix>_text.png
  build <prefix> <out.pptx> [options]           (python-pptx, numpy, Pillow)
      reads <prefix>.json, <prefix>_text.png, <prefix>_corr.json (optional)
      writes the deck and <prefix>_lines.json
      --text-only      text and glyph outlines only (used for the registration render)
      --list           print the text nodes
      --native-arrows  PowerPoint arrowheads instead of the exact TikZ arrow tips
      --font-glyphs    script capitals and big delimiters as font characters instead of exact outlines
  measure <prefix> <ppt_text_png> [--no-update] (numpy, Pillow)
      compares text positions with the PDF and updates <prefix>_corr.json
  compare <prefix> <ppt_png> <out_png> [px_per_pt]
      writes a red/cyan overlay of the PDF raster and the PowerPoint render

The loop build, render with PowerPoint, measure is repeated two or three times; tnnls_fig_editable_run.ps1 does that.
Font choices can be switched through environment variables: FIGPPT_OPS=math (Cambria Math operators instead of
Times New Roman), FIGPPT_GREEK=symbol (Symbol font Greek instead of Times New Roman italic), FIGPPT_SYMBOLS=math
(Cambria Math instead of the Symbol font for signs that Times New Roman lacks).

All coordinates are PDF points with the origin at the top left, which equals PowerPoint points.
"""
import json
import math
import os
import sys
from xml.sax.saxutils import escape

PT = 12700
NSDECL = ('xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
          'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
          'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"')
TNR = "Times New Roman"
MATH = "Cambria Math"
SUB_SCALE = 2.0 / 3.0      # PowerPoint glyph scale for runs with a baseline shift
BIG_SCALE = 1.29           # size of \big delimiters relative to the text size
TOL = 0.10                 # horizontal error (pt) that triggers a spacing correction
SYM = "Symbol"
A_RATIO = {TNR: 0.891, MATH: 0.950, SYM: 1.005}
D_RATIO = {TNR: 0.216, MATH: 0.222, SYM: 0.220}
ARROW = ("stealth", "sm", "sm")
OUTLINE_FONTS = ("rsfs", "CMEX")   # glyphs of these fonts can be drawn as exact outlines


# --------------------------------------------------------------------------------------
# extract (PyMuPDF)
# --------------------------------------------------------------------------------------
def cmd_extract(pdf, prefix, ppp=24.0):
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz
    import numpy as np
    from PIL import Image

    doc = fitz.open(pdf)
    page = doc[0]
    out = {"page": [page.rect.width, page.rect.height], "paths": [], "spans": []}
    for d in page.get_drawings():
        items = []
        for it in d["items"]:
            if it[0] == "l":
                items.append(["l", [it[1].x, it[1].y], [it[2].x, it[2].y]])
            elif it[0] == "c":
                items.append(["c"] + [[p.x, p.y] for p in it[1:5]])
            elif it[0] == "re":
                r = it[1]
                items.append(["re", [r.x0, r.y0, r.x1, r.y1]])
            elif it[0] == "qu":
                q = it[1]
                items.append(["qu", [[q.ul.x, q.ul.y], [q.ur.x, q.ur.y], [q.lr.x, q.lr.y], [q.ll.x, q.ll.y]]])
        out["paths"].append({
            "type": d.get("type"),
            "color": list(d["color"]) if d.get("color") is not None else None,
            "fill": list(d["fill"]) if d.get("fill") is not None else None,
            "width": d.get("width"),
            "dashes": d.get("dashes"),
            "closePath": d.get("closePath"),
            "fill_opacity": d.get("fill_opacity"),
            "stroke_opacity": d.get("stroke_opacity"),
            "items": items,
        })
    for b in page.get_text("rawdict")["blocks"]:
        if b.get("type") != 0:
            continue
        for ln in b["lines"]:
            for s in ln["spans"]:
                out["spans"].append({
                    "font": s["font"], "size": s["size"], "color": int(s["color"]), "dir": list(ln["dir"]),
                    "chars": [[c["c"], c["origin"][0], c["origin"][1], list(c["bbox"])] for c in s["chars"]],
                })
    # poor man's bold (\pmb, \boldsymbol without a bold font): the same glyph printed several times with tiny offsets
    out["pmb"] = []
    for t in page.get_texttrace():
        prev = None
        lim = 0.08 * t["size"]
        for c in t["chars"]:
            if prev is not None and c[0] == prev[0] and abs(c[2][0] - prev[2][0]) < lim and abs(c[2][1] - prev[2][1]) < lim:
                if not out["pmb"] or out["pmb"][-1] != [prev[2][0], prev[2][1]]:
                    out["pmb"].append([prev[2][0], prev[2][1]])
            else:
                prev = c

    # exact outlines of glyphs that no Windows font reproduces (script capitals, wide accents)
    import re
    want = []
    for s in out["spans"]:
        if any(tag in s["font"] for tag in OUTLINE_FONTS):
            want.extend((c[1], c[2]) for c in s["chars"] if c[0] != " ")
    out["glyphs"] = []
    if want:
        svg = page.get_svg_image(text_as_path=True)
        defs = dict(re.findall(r'<path id="(font_[^"]+)" d="([^"]*)"', svg))
        for ref, mtx in re.findall(r'<use[^>]*xlink:href="#(font_[^"]+)"[^>]*transform="matrix\(([^)]*)\)"', svg):
            a, b, c, d, e, f = [float(v) for v in mtx.replace(",", " ").split()]
            if not any(abs(e - x) < 0.03 and abs(f - y) < 0.03 for x, y in want) or ref not in defs:
                continue
            tok = re.findall(r"[MLCHVZmlchvz]|-?\d*\.?\d+(?:[eE][-+]?\d+)?", defs[ref])
            segs, k, cur, cmd = [], 0, (0.0, 0.0), None

            def tr(px, py):
                return [a * px + c * py + e, b * px + d * py + f]

            while k < len(tok):
                if tok[k].isalpha():
                    cmd = tok[k]
                    k += 1
                    if cmd in "Zz":
                        segs.append(["z"])
                        continue
                if cmd == "M" or cmd == "L":
                    cur = (float(tok[k]), float(tok[k + 1]))
                    k += 2
                    segs.append(["m" if cmd == "M" else "l", tr(*cur)])
                    if cmd == "M":
                        cmd = "L"
                elif cmd == "H":
                    cur = (float(tok[k]), cur[1])
                    k += 1
                    segs.append(["l", tr(*cur)])
                elif cmd == "V":
                    cur = (cur[0], float(tok[k]))
                    k += 1
                    segs.append(["l", tr(*cur)])
                elif cmd == "C":
                    v = [float(t) for t in tok[k:k + 6]]
                    k += 6
                    segs.append(["c", tr(v[0], v[1]), tr(v[2], v[3]), tr(v[4], v[5])])
                    cur = (v[4], v[5])
                else:
                    raise ValueError("unsupported SVG path command %r" % cmd)
            out["glyphs"].append({"x": e, "y": f, "size": a, "segs": segs})
    with open(prefix + ".json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False)

    mat = fitz.Matrix(ppp, ppp)
    page.get_pixmap(matrix=mat, alpha=False).save(prefix + "_full.png")
    full = page.get_pixmap(matrix=mat, colorspace=fitz.csGRAY, alpha=False)
    a = np.frombuffer(full.samples, dtype=np.uint8).reshape(full.height, full.stride)[:, :full.width].copy()
    # Text rendering mode 3 (invisible) is inherited by every text object of a pdfTeX page.
    page.clean_contents()
    xref = page.get_contents()[0]
    doc.update_stream(xref, b"3 Tr\n" + doc.xref_stream(xref))
    page = doc.reload_page(page)
    nt = page.get_pixmap(matrix=mat, colorspace=fitz.csGRAY, alpha=False)
    b = np.frombuffer(nt.samples, dtype=np.uint8).reshape(nt.height, nt.stride)[:, :nt.width]
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16)) > 4
    text = np.where(diff, a, 255).astype(np.uint8)
    Image.fromarray(text).save(prefix + "_text.png")
    print("extract: page %.3f x %.3f pt, %d paths, %d spans, %d glyph outlines, %d overprinted bold glyphs, "
          "raster %d x %d, text pixels %d" % (out["page"][0], out["page"][1], len(out["paths"]), len(out["spans"]),
                                              len(out["glyphs"]), len(out["pmb"]), full.width, full.height,
                                              int(diff.sum())))


# --------------------------------------------------------------------------------------
# DrawingML helpers
# --------------------------------------------------------------------------------------
def E(v):
    return int(round(v * PT))


def xfrm(x, y, w, h, rot=0.0, flip_h=False, flip_v=False):
    at = ""
    if rot:
        at += ' rot="%d"' % int(round(rot * 60000))
    if flip_h:
        at += ' flipH="1"'
    if flip_v:
        at += ' flipV="1"'
    return '<a:xfrm%s><a:off x="%d" y="%d"/><a:ext cx="%d" cy="%d"/></a:xfrm>' % (
        at, E(x), E(y), max(E(w), 0), max(E(h), 0))


def fill_xml(color, alpha=None):
    if color is None:
        return "<a:noFill/>"
    if alpha is not None and alpha < 0.999:
        return '<a:solidFill><a:srgbClr val="%s"><a:alpha val="%d"/></a:srgbClr></a:solidFill>' % (
            color, int(round(alpha * 100000)))
    return '<a:solidFill><a:srgbClr val="%s"/></a:solidFill>' % color


def ln_xml(color, width, dash=None, head=None, tail=None, alpha=None):
    """dash: list of (on, off) in points. head/tail: (type, w, len) or None."""
    if color is None or not width:
        return "<a:ln><a:noFill/></a:ln>"
    s = '<a:ln w="%d" cap="flat">' % E(width)
    s += fill_xml(color, alpha)
    if dash:
        s += "<a:custDash>"
        for on, off in dash:
            s += '<a:ds d="%d" sp="%d"/>' % (int(round(on / width * 100000)), int(round(off / width * 100000)))
        s += "</a:custDash>"
    else:
        s += '<a:prstDash val="solid"/>'
    s += '<a:miter lim="800000"/>'
    if head:
        s += '<a:headEnd type="%s" w="%s" len="%s"/>' % head
    if tail:
        s += '<a:tailEnd type="%s" w="%s" len="%s"/>' % tail
    s += "</a:ln>"
    return s


def run_xml(r):
    """r: dict(t, sz, b, i, color, font, baseline (percent), sp (points))."""
    font = r.get("font", TNR)
    at = ' lang="en-US" sz="%d"' % int(round(r["sz"] * 100))
    at += ' b="%d" i="%d" kern="0"' % (1 if r.get("b") else 0, 1 if r.get("i") else 0)
    if r.get("baseline"):
        at += ' baseline="%d"' % int(round(r["baseline"] * 1000))
    if r.get("sp"):
        at += ' spc="%d"' % int(round(r["sp"] * 100))
    at += ' noProof="1" dirty="0"'
    s = "<a:r><a:rPr%s>" % at
    s += fill_xml(r.get("color", "000000"))
    s += '<a:latin typeface="%s"/><a:ea typeface="%s"/><a:cs typeface="%s"/><a:sym typeface="%s"/>' % (
        font, font, font, font)
    s += "</a:rPr><a:t>%s</a:t></a:r>" % escape(r["t"])
    return s


def para_xml(runs, algn, pct, end_sz, shift=0.0):
    """shift: move this line to the right (points) relative to the other lines of the text body."""
    mar_l, mar_r = 0, 0
    if abs(shift) > 0.004:
        k = 2.0 if algn == "ctr" else 1.0
        if shift > 0:
            mar_l = E(k * shift)
        elif algn == "ctr":
            mar_r = E(-k * shift)
    s = '<a:p><a:pPr algn="%s" marL="%d" marR="%d" indent="0">' % (algn, mar_l, mar_r)
    if abs(pct - 1.0) > 1e-6:
        s += '<a:lnSpc><a:spcPct val="%d"/></a:lnSpc>' % int(round(pct * 100000))
    s += '<a:spcBef><a:spcPts val="0"/></a:spcBef><a:spcAft><a:spcPts val="0"/></a:spcAft><a:buNone/>'
    s += "</a:pPr>"
    for r in runs:
        s += run_xml(r)
    s += '<a:endParaRPr lang="en-US" sz="%d" dirty="0"/>' % int(round(end_sz * 100))
    s += "</a:p>"
    return s


def body_xml(paras, anchor="ctr", ins=(0, 0, 0, 0), autofit=False):
    at = ' wrap="none" lIns="%d" tIns="%d" rIns="%d" bIns="%d" anchor="%s" anchorCtr="0" rtlCol="0"' % (
        E(ins[0]), E(ins[1]), E(ins[2]), E(ins[3]), anchor)
    s = "<p:txBody><a:bodyPr%s>%s</a:bodyPr><a:lstStyle/>" % (at, "<a:spAutoFit/>" if autofit else "<a:noAutofit/>")
    if not paras:
        paras = ['<a:p><a:endParaRPr lang="en-US" sz="800" dirty="0"/></a:p>']
    s += "".join(paras)
    s += "</p:txBody>"
    return s


def geom_prst(prst, adj=None):
    s = '<a:prstGeom prst="%s"><a:avLst>' % prst
    for name, val in (adj or {}).items():
        s += '<a:gd name="%s" fmla="val %d"/>' % (name, int(round(val)))
    s += "</a:avLst></a:prstGeom>"
    return s


def geom_cust(w, h, segs, fill=True):
    """segs: ('m', pt), ('l', pt), ('c', p1, p2, p3), ('z',); points relative to the box."""
    W, H = max(E(w), 1), max(E(h), 1)
    s = ('<a:custGeom><a:avLst/><a:gdLst/><a:ahLst/><a:cxnLst/><a:rect l="0" t="0" r="r" b="b"/>'
         '<a:pathLst><a:path w="%d" h="%d"%s>' % (W, H, "" if fill else ' fill="none"'))
    for sg in segs:
        if sg[0] == "m":
            s += '<a:moveTo><a:pt x="%d" y="%d"/></a:moveTo>' % (E(sg[1][0]), E(sg[1][1]))
        elif sg[0] == "l":
            s += '<a:lnTo><a:pt x="%d" y="%d"/></a:lnTo>' % (E(sg[1][0]), E(sg[1][1]))
        elif sg[0] == "c":
            s += "<a:cubicBezTo>" + "".join(
                '<a:pt x="%d" y="%d"/>' % (E(p[0]), E(p[1])) for p in sg[1:4]) + "</a:cubicBezTo>"
        elif sg[0] == "z":
            s += "<a:close/>"
    s += "</a:path></a:pathLst></a:custGeom>"
    return s


def qname(name):
    return escape(name, {'"': "&quot;"})


def sp_xml(sid, name, x, y, w, h, geom, fill=None, ln=None, body=None, rot=0.0, txbox=False):
    s = "<p:sp %s>" % NSDECL
    s += '<p:nvSpPr><p:cNvPr id="%d" name="%s"/><p:cNvSpPr%s/><p:nvPr/></p:nvSpPr>' % (
        sid, qname(name), ' txBox="1"' if txbox else "")
    s += "<p:spPr>" + xfrm(x, y, w, h, rot) + geom + (fill if fill is not None else "<a:noFill/>")
    s += ln if ln is not None else "<a:ln><a:noFill/></a:ln>"
    s += "</p:spPr>"
    s += body if body is not None else body_xml([])
    s += "</p:sp>"
    return s


def line_xml(sid, name, p0, p1, ln):
    x0, y0 = p0
    x1, y1 = p1
    s = "<p:cxnSp %s>" % NSDECL
    s += '<p:nvCxnSpPr><p:cNvPr id="%d" name="%s"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr>' % (sid, qname(name))
    s += "<p:spPr>" + xfrm(min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0), 0.0, x1 < x0, y1 < y0)
    s += geom_prst("line") + ln + "</p:spPr></p:cxnSp>"
    return s


def grp_xml(sid, name, bbox, children):
    x0, y0, x1, y1 = bbox
    s = "<p:grpSp %s>" % NSDECL
    s += '<p:nvGrpSpPr><p:cNvPr id="%d" name="%s"/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>' % (sid, qname(name))
    s += ('<p:grpSpPr><a:xfrm><a:off x="%d" y="%d"/><a:ext cx="%d" cy="%d"/>'
          '<a:chOff x="%d" y="%d"/><a:chExt cx="%d" cy="%d"/></a:xfrm></p:grpSpPr>') % (
        E(x0), E(y0), E(x1 - x0), E(y1 - y0), E(x0), E(y0), E(x1 - x0), E(y1 - y0))
    s += "".join(children) + "</p:grpSp>"
    return s


# --------------------------------------------------------------------------------------
# geometry classification
# --------------------------------------------------------------------------------------
def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def hexc(c):
    if c is None:
        return None
    if isinstance(c, int):
        return "%06X" % c
    return "%02X%02X%02X" % tuple(int(round(max(0.0, min(1.0, v)) * 255)) for v in c[:3])


def parse_dash(s):
    if not s or "[" not in s:
        return None
    vals = [float(v) for v in s[s.find("[") + 1:s.find("]")].split()]
    if not vals:
        return None
    if len(vals) % 2:
        vals = vals * 2
    return [(vals[i], vals[i + 1]) for i in range(0, len(vals), 2)]


def to_subpaths(items):
    subs = []
    cur = None
    for it in items:
        k = it[0]
        if k == "re":
            x0, y0, x1, y1 = it[1]
            subs.append({"start": [x0, y0], "end": [x0, y0], "rect": True,
                         "segs": [("l", [x1, y0]), ("l", [x1, y1]), ("l", [x0, y1]), ("l", [x0, y0])]})
            cur = None
            continue
        if k == "qu":
            q = it[1]
            subs.append({"start": q[0], "end": q[0],
                         "segs": [("l", q[1]), ("l", q[2]), ("l", q[3]), ("l", q[0])]})
            cur = None
            continue
        p0 = it[1]
        if cur is None or dist(cur["end"], p0) > 1e-3:
            cur = {"start": p0, "end": p0, "segs": []}
            subs.append(cur)
        if k == "l":
            cur["segs"].append(("l", it[2]))
            cur["end"] = it[2]
        else:
            cur["segs"].append(("c", it[2], it[3], it[4]))
            cur["end"] = it[4]
    return subs


def all_points(subs):
    pts = []
    for s in subs:
        pts.append(s["start"])
        for sg in s["segs"]:
            pts.extend(sg[1:])
    return pts


def bbox_pts(pts):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def is_closed(sub):
    return len(sub["segs"]) > 1 and dist(sub["start"], sub["end"]) < 1e-3


def classify(p, idx):
    subs = to_subpaths(p["items"])
    typ = p.get("type") or "s"
    pr = {
        "idx": idx, "k": "path", "subs": subs,
        "stroke": hexc(p.get("color")) if "s" in typ else None,
        "fill": hexc(p.get("fill")) if "f" in typ else None,
        "width": p.get("width") or 0.0,
        "dash": parse_dash(p.get("dashes")) if "s" in typ else None,
        "fa": p.get("fill_opacity"), "sa": p.get("stroke_opacity"),
        "head": False, "tail": False,
    }
    pts = all_points(subs)
    if not pts:
        pr["k"] = "empty"
        pr["bbox"] = [0, 0, 0, 0]
        return pr
    pr["bbox"] = bbox_pts(pts)
    x0, y0, x1, y1 = pr["bbox"]
    w, h = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if len(subs) == 1:
        s = subs[0]
        segs = s["segs"]
        kinds = "".join(sg[0] for sg in segs)
        closed = is_closed(s)
        if s.get("rect"):
            pr["k"] = "rect"
            return pr
        if kinds == "l":
            pr["k"] = "line"
            pr["p0"], pr["p1"] = list(s["start"]), list(segs[0][1])
            return pr
        if closed and kinds == "llll":
            v = [s["start"]] + [sg[1] for sg in segs[:3]]
            pr["verts"] = v
            edges = [(v[i], v[(i + 1) % 4]) for i in range(4)]
            if all(abs(a[0] - b[0]) < 1e-3 or abs(a[1] - b[1]) < 1e-3 for a, b in edges):
                pr["k"] = "rect"
            elif all((abs(q[0] - cx) < 0.02 and (abs(q[1] - y0) < 0.02 or abs(q[1] - y1) < 0.02)) or
                     (abs(q[1] - cy) < 0.02 and (abs(q[0] - x0) < 0.02 or abs(q[0] - x1) < 0.02)) for q in v):
                pr["k"] = "diamond"
            else:
                pr["k"] = "poly4"
            return pr
        if closed and kinds in ("lclclclc", "clclclcl"):
            ok = True
            prev = s["start"]
            rad = None
            for sg in segs:
                if sg[0] == "l":
                    if not (abs(prev[0] - sg[1][0]) < 1e-3 or abs(prev[1] - sg[1][1]) < 1e-3):
                        ok = False
                else:
                    r1 = abs(prev[0] - sg[3][0])
                    r2 = abs(prev[1] - sg[3][1])
                    if abs(r1 - r2) > 0.02:
                        ok = False
                    rad = r1 if rad is None else rad
                prev = sg[-1]
            if ok and rad:
                on = [s["start"]] + [sg[-1] for sg in segs]
                pr["bbox"] = bbox_pts(on)
                pr["k"] = "roundrect"
                pr["rad"] = rad
                return pr
        if closed and kinds == "cccc":
            on = [s["start"]] + [sg[-1] for sg in segs[:3]]
            bb = bbox_pts(on)
            bx, by = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
            if all(abs(q[0] - bx) < 0.02 or abs(q[1] - by) < 0.02 for q in on):
                pr["bbox"] = bb
                pr["k"] = "ellipse"
                return pr
        if closed and kinds == "l" * 10:
            v = [s["start"]] + [sg[1] for sg in segs[:9]]
            rr = sorted(dist(q, [cx, y0 + h * 0.5528]) for q in v)
            ri, ro = sum(rr[:5]) / 5, sum(rr[5:]) / 5
            if abs(w / h - 1.0515) < 0.03 and max(rr[5:]) - min(rr[5:]) < 0.05 * ro:
                pr["k"] = "star5"
                pr["adj"] = 50000.0 * ri / ro
                return pr
    if len(subs) == 2 and all(len(s["segs"]) == 1 and s["segs"][0][0] == "l" for s in subs):
        a0, a1 = subs[0]["start"], subs[0]["segs"][0][1]
        b0, b1 = subs[1]["start"], subs[1]["segs"][0][1]
        ma = [(a0[0] + a1[0]) / 2, (a0[1] + a1[1]) / 2]
        mb = [(b0[0] + b1[0]) / 2, (b0[1] + b1[1]) / 2]
        if dist(ma, mb) < 0.02 and abs(dist(a0, a1) - dist(b0, b1)) < 0.02:
            pr["k"] = "cross"
            pr["center"] = ma
            pr["diam"] = dist(a0, a1)
    return pr


def tip_end(prev, tip):
    """Which end of the previous stroke a TikZ arrow tip polygon belongs to: 'tail', 'head' or None."""
    v = tip["verts"]
    if prev["k"] == "line":
        start, end = prev["p0"], prev["p1"]
    elif prev["k"] == "path" and len(prev["subs"]) == 1 and not is_closed(prev["subs"][0]):
        start, end = prev["subs"][0]["start"], prev["subs"][0]["end"]
    else:
        return None
    if not prev["stroke"]:
        return None
    d_end = min(dist(q, end) for q in v)
    d_start = min(dist(q, start) for q in v)
    if min(d_end, d_start) > 1.0:
        return None
    bb = tip["bbox"]
    if max(bb[2] - bb[0], bb[3] - bb[1]) < 1.9:
        return None
    return "tail" if d_end <= d_start else "head"


def attach_tip(prev, tip):
    """Turn a TikZ arrow tip polygon into a native arrowhead on the previous stroke."""
    which = tip_end(prev, tip)
    if which is None:
        return False
    v = tip["verts"]
    if prev["k"] == "line":
        start, end = prev["p0"], prev["p1"]
    else:
        start, end = prev["subs"][0]["start"], prev["subs"][0]["end"]
    anchor = end if which == "tail" else start
    apex = list(max(v, key=lambda q: dist(q, anchor)))
    if prev["k"] == "line":
        if which == "tail":
            prev["p1"] = apex
        else:
            prev["p0"] = apex
    else:
        s = prev["subs"][0]
        if which == "tail":
            if s["segs"][-1][0] == "l":
                s["segs"][-1] = ("l", apex)
            else:
                s["segs"].append(("l", apex))
            s["end"] = apex
        else:
            if s["segs"][0][0] == "l":
                s["start"] = apex
            else:
                s["segs"].insert(0, ("l", list(s["start"])))
                s["start"] = apex
        prev["bbox"] = bbox_pts(all_points(prev["subs"]))
    prev[which] = True
    return True


def build_prims(geom, native_arrows=False):
    """native_arrows: replace TikZ tip polygons by PowerPoint arrowheads (easier to edit, slightly different size)."""
    paths = geom["paths"]
    prims = []
    i = 0
    while i < len(paths):
        pr = classify(paths[i], i)
        if pr["k"] == "empty":
            i += 1
            continue
        if pr["k"] == "roundrect" and pr["dash"]:
            pr["k"] = "path"     # keeps the dash phase of the original outline
            pr["frame"] = True
        if pr["k"] == "poly4" and pr["fill"] and prims:
            bb = pr["bbox"]
            if max(bb[2] - bb[0], bb[3] - bb[1]) < 3.3:
                if native_arrows:
                    if attach_tip(prims[-1], pr):
                        i += 1
                        continue
                elif tip_end(prims[-1], pr):
                    pr["tip_of"] = prims[-1]
        if pr["k"] == "cross" and i + 1 < len(paths):
            nx = classify(paths[i + 1], i + 1)
            if nx["k"] == "ellipse":
                b = nx["bbox"]
                c = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]
                if dist(c, pr["center"]) < 0.03 and abs((b[2] - b[0]) - pr["diam"]) < 0.05:
                    nx["k"] = "or"
                    prims.append(nx)
                    i += 2
                    continue
        prims.append(pr)
        i += 1
    for j, pr in enumerate(prims):
        if pr["k"] == "line":
            pr["bbox"] = bbox_pts([pr["p0"], pr["p1"]])
    return prims


def inside(inner, outer, pad=0.3):
    return (inner[0] >= outer[0] - pad and inner[1] >= outer[1] - pad and
            inner[2] <= outer[2] + pad and inner[3] <= outer[3] + pad)


def find_groups(prims):
    """Group meters (box, arc, needle) and CNOT gates (line, control dot, target)."""
    groups = []
    used = set()
    for j, pr in enumerate(prims):
        if j in used:
            continue
        if pr["k"] == "rect" and j + 1 < len(prims):
            nx = prims[j + 1]
            if (nx["k"] == "path" and len(nx["subs"]) == 1 and not is_closed(nx["subs"][0]) and
                    "".join(sg[0] for sg in nx["subs"][0]["segs"]) == "cc" and inside(nx["bbox"], pr["bbox"])):
                members = [j, j + 1]
                k = j + 2
                while k < len(prims) and k < j + 5 and inside(prims[k]["bbox"], pr["bbox"]) and \
                        prims[k]["k"] in ("line", "poly4", "path"):
                    members.append(k)
                    k += 1
                groups.append(("Meter", members))
                used.update(members)
                continue
        if pr["k"] == "line" and j + 2 < len(prims):
            dot, tgt = prims[j + 1], prims[j + 2]
            if dot["k"] == "ellipse" and dot["fill"] and tgt["k"] == "or":
                dc = [(dot["bbox"][0] + dot["bbox"][2]) / 2, (dot["bbox"][1] + dot["bbox"][3]) / 2]
                tc = [(tgt["bbox"][0] + tgt["bbox"][2]) / 2, (tgt["bbox"][1] + tgt["bbox"][3]) / 2]
                ends = [pr["p0"], pr["p1"]]
                if min(dist(dc, e) for e in ends) < 0.1 and min(dist(tc, e) for e in ends) < 0.1:
                    groups.append(("CNOT", [j, j + 1, j + 2]))
                    used.update([j, j + 1, j + 2])
    # arrows: shaft plus its exact tip polygon(s)
    arrows = {}
    for j, pr in enumerate(prims):
        shaft = pr.get("tip_of")
        if shaft is None or j in used:
            continue
        sj = next(k for k, q in enumerate(prims) if q is shaft)
        if sj in used:
            continue
        arrows.setdefault(sj, [sj]).append(j)
        shaft["shaft"] = True
    for sj in sorted(arrows):
        groups.append(("Arrow", arrows[sj]))
    return groups


# --------------------------------------------------------------------------------------
# fonts
# --------------------------------------------------------------------------------------
class Fonts:
    def __init__(self):
        from PIL import ImageFont
        self.IF = ImageFont
        self.dir = os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts")
        self.cache = {}

    def font(self, face, b, i):
        key = (face, bool(b), bool(i)) if face == TNR else (face, False, False)
        if key not in self.cache:
            enc = ""
            if face == TNR:
                name = {(False, False): "times.ttf", (True, False): "timesbd.ttf",
                        (False, True): "timesi.ttf", (True, True): "timesbi.ttf"}[key[1:]]
                idx = 0
            elif face == SYM:
                name, idx, enc = "symbol.ttf", 0, "symb"
            else:
                name, idx = "cambria.ttc", 1
            self.cache[key] = self.IF.truetype(os.path.join(self.dir, name), 2048, index=idx, encoding=enc,
                                               layout_engine=self.IF.Layout.BASIC)
        return self.cache[key]

    def adv(self, text, face, b, i, size):
        f = self.font(face, b, i)
        return sum(f.getlength(ch) for ch in text) / 2048.0 * size


# --------------------------------------------------------------------------------------
# text model
# --------------------------------------------------------------------------------------
CM_TO_MATH = set("\u27e9\u27e8\u2208\u21d2\u2192\u2190\u2194\u2200\u2203\u221e\u2248\u2260\u2282\u2286\u222a\u2229\u223c\u221d")
CM_MAP = {"\u22c5": "\u00b7", "\u2217": "*", "\u2206": "\u0394"}
# Computer Modern operators are as wide as the Cambria Math ones but as light as the Times New Roman ones, which
# are a quarter narrower; the lighter Times New Roman signs look closer, so Cambria Math is only an option
CM_OPS = set("/=><\u2264\u2265\u2212\u00d7+\u00b7|")
SCRIPT = {"C": "\U0001D49E", "L": "\u2112", "A": "\U0001D49C", "D": "\U0001D49F", "S": "\U0001D4AE"}
SYMBOL_CODE = dict(zip("\u03b1\u03b2\u03c7\u03b4\u03b5\u03c6\u03b3\u03b7\u03b9\u03ba\u03bb\u03bc\u03bd\u03bf\u03c0\u03b8\u03c1"
                       "\u03c3\u03c4\u03c5\u03c9\u03be\u03c8\u03b6",
                       (ord(c) for c in "abcdefghiklmnopqrstuwxyz")))
SYMBOL_CODE.update(zip("\u0391\u0392\u03a7\u0394\u0395\u03a6\u0393\u0397\u0399\u039a\u039b\u039c\u039d\u039f\u03a0\u0398\u03a1"
                       "\u03a3\u03a4\u03a5\u03a9\u039e\u03a8\u0396",
                       (ord(c) for c in "ABCDEFGHIKLMNOPQRSTUWXYZ")))
# signs that Times New Roman lacks, by their code in the Symbol font
SYMBOL_OPS = {"⟩": 0xF1, "⟨": 0xE1, "∈": 0xCE, "⇒": 0xDE, "→": 0xAE, "←": 0xAC,
              "↔": 0xAB, "∀": 0x22, "∃": 0x24, "∞": 0xA5, "≈": 0xBB, "≠": 0xB9,
              "⊂": 0xCC, "⊆": 0xCD, "∪": 0xC8, "∩": 0xC7, "∼": 0x7E, "∝": 0xB5}
SYMBOL_BACK = dict((chr(0xF000 + v), k) for k, v in list(SYMBOL_CODE.items()) + list(SYMBOL_OPS.items()))
LIGA = {"\ufb01": "fi", "\ufb02": "fl", "\ufb00": "ff", "\ufb03": "ffi", "\ufb04": "ffl"}


def map_char(ch, font):
    """Return (text, face, bold, italic, kind, cell_centred)."""
    if "CMEX" in font:
        if ch in "\x00\x01":
            if "--font-glyphs" in sys.argv:
                return "()"[ord(ch)], TNR, False, False, "big", True
            # a blank keeps the place in the text line; the delimiter itself is drawn as an exact outline
            return " ", TNR, False, False, "bigout", False
        if ch == "b":
            return "^", TNR, False, False, "widehat", False
        return ch, TNR, False, False, "n", True
    if "rsfs" in font:
        if "--font-glyphs" in sys.argv:
            return SCRIPT.get(ch, ch), MATH, False, False, "n", True
        # a blank keeps the place in the text line; the glyph itself is drawn as an exact outline
        return " ", TNR, False, False, "outline", False
    if "NimbusRom" in font:
        b = "Medi" in font
        i = "Ital" in font
        if ch == "\u02c6":
            return ch, TNR, False, False, "hat", False
        return LIGA.get(ch, ch), TNR, b, i, "n", False
    if "StandardSymL" in font:
        t = CM_MAP.get(ch, ch)
        if t in SYMBOL_CODE and os.environ.get("FIGPPT_GREEK", "times") == "symbol":
            # the Windows Symbol font has the design of the PostScript Symbol font used by the figure
            return chr(0xF000 + SYMBOL_CODE[t]), SYM, False, "Slant" in font, "n", True
        return t, TNR, False, "Slant" in font, "n", True
    if font.startswith("CM"):
        t = CM_MAP.get(ch, ch)
        if t in SYMBOL_OPS and os.environ.get("FIGPPT_SYMBOLS", "symbol") == "symbol":
            # light strokes like Computer Modern; the Cambria Math signs are visibly heavier
            return chr(0xF000 + SYMBOL_OPS[t]), SYM, False, False, "n", True
        if t in CM_TO_MATH or (t in CM_OPS and os.environ.get("FIGPPT_OPS", "times") == "math"):
            return t, MATH, False, False, "n", True
        return t, TNR, False, font.startswith("CMMI") and t.isalpha(), "n", True
    print("  note: unmapped font %s for %r" % (font, ch))
    return ch, TNR, False, False, "n", False


class Rec(object):
    pass


def collect_recs(geom, prims):
    boxes = [(j, pr) for j, pr in enumerate(prims) if pr["k"] in ("rect", "roundrect", "diamond", "ellipse")]
    recs = []
    for si, sp in enumerate(geom["spans"]):
        d = sp["dir"]
        rot = abs(d[0]) < 0.5
        for c in sp["chars"]:
            ch = c[0]
            if ch in (" ", "\xa0"):
                continue
            bb = c[3]
            if recs and ch in "fil" and recs[-1].si == si and recs[-1].src[-1] == "f" and not rot:
                # MuPDF reports an fi/fl/ff ligature as an "f" spanning the whole glyph plus a phantom letter
                q = recs[-1]
                if q.adv > 0.45 * q.size * len(q.ch) and abs(c[1] - (q.x + q.adv)) < 0.02:
                    q.ch += ch
                    q.src += ch
                    continue
            r = Rec()
            r.si = si
            r.src = ch
            r.ch, r.face, r.b, r.i, r.kind, r.cell = map_char(ch, sp["font"])
            r.size = sp["size"]
            r.color = hexc(sp["color"])
            r.rot = rot
            r.px, r.py, r.bbox = c[1], c[2], bb
            if rot:
                r.x, r.y, r.adv = -c[2], c[1], bb[3] - bb[1]
            else:
                r.x, r.y, r.adv = c[1], c[2], bb[2] - bb[0]
            r.big = r.kind in ("big", "bigout")
            if r.face == TNR and not r.b and any(abs(c[1] - p[0]) < 0.1 * r.size and abs(c[2] - p[1]) < 0.1 * r.size
                                                 for p in geom.get("pmb", [])):
                r.b = True
            r.cont = None
            if not rot:
                qx, qy = r.px + r.adv / 2, r.py - 0.3 * r.size
                best = None
                for j, pr in boxes:
                    x0, y0, x1, y1 = pr["bbox"]
                    if not (x0 <= qx <= x1 and y0 <= qy <= y1):
                        continue
                    if pr["k"] == "diamond":
                        if abs(qx - (x0 + x1) / 2) / ((x1 - x0) / 2) + abs(qy - (y0 + y1) / 2) / ((y1 - y0) / 2) > 1:
                            continue
                    area = (x1 - x0) * (y1 - y0)
                    if best is None or area < best[0]:
                        best = (area, j)
                r.cont = best[1] if best else None
            recs.append(r)
    return recs


def split_lines(recs):
    normal, overlays, pending = [], [], []
    for r in recs:
        if r.kind in ("hat", "widehat"):
            pending.append(r)
            continue
        for h in pending:
            if (h.kind == "hat" and r.ch in ("c", "y") and r.face == TNR and abs(h.y - r.y) < 0.3 and
                    -3.0 < r.x - h.x < 0.8):
                r.ch = {"c": "\u0109", "y": "\u0177"}[r.ch]
            else:
                overlays.append((h, r))
        pending = []
        normal.append(r)
    lines = []
    cur = None
    for r in normal:
        new = cur is None
        if not new:
            prev = cur["recs"][-1]
            if r.rot != prev.rot or r.cont != prev.cont:
                new = True
            elif r.x < prev.x + prev.adv - 1.0:
                new = True
            elif r.x - (prev.x + prev.adv) > 1.15 * max(r.size, prev.size):
                new = True
            elif not r.big:
                if r.size >= 7.5:
                    for q in cur["recs"]:
                        if not q.big and abs(q.size - r.size) < 0.05 and abs(q.y - r.y) > 0.06:
                            new = True
                            break
                if not new and abs(r.y - cur["ymain"]) > 4.6:
                    new = True
        if new:
            cur = {"recs": [], "ymain": r.y, "smain": 0.0}
            lines.append(cur)
        cur["recs"].append(r)
        if not r.big and r.size > cur["smain"] + 0.05:
            cur["smain"] = r.size
            cur["ymain"] = r.y
    return lines, overlays


def line_runs(L, fonts):
    """Lay out one line; returns char-level run dicts and the PowerPoint start and end x."""
    recs = L["recs"]
    s_main, y_main = L["smain"], L["ymain"]
    chars = []
    pen = None
    prev = None
    x_start = 0.0
    for r in recs:
        if r.kind == "bigout":
            eff, nominal, baseline = s_main, s_main, None
        elif r.big:
            eff = BIG_SCALE * r.size
            nominal, baseline = eff, None
        else:
            dy = y_main - r.y
            if abs(dy) > 0.3:
                eff = r.size
                nominal = r.size / SUB_SCALE
                baseline = dy / nominal * 100.0
            else:
                eff, nominal, baseline = r.size, r.size, None
        w = fonts.adv(r.ch, r.face, r.b, r.i, eff)
        tx = r.x + (r.adv - w) / 2 if r.cell else r.x
        if pen is None:
            x_start = tx
        else:
            gap = tx - pen
            tex_gap = r.x - (prev.x + prev.adv)
            if tex_gap >= 0.18 * s_main and baseline is None:
                spw = fonts.adv(" ", TNR, False, False, s_main)
                chars.append({"t": " ", "font": TNR, "b": False, "i": False, "sz": s_main, "baseline": None,
                              "color": r.color, "sp": gap - spw})
            elif abs(gap) > TOL:
                chars[-1]["sp"] = (chars[-1].get("sp") or 0.0) + gap
        base = {"font": r.face, "b": r.b, "i": r.i, "sz": nominal, "baseline": baseline, "color": r.color}
        if len(r.ch) > 1 and not r.cell:
            for k, c1 in enumerate(r.ch):
                chars.append(dict(base, t=c1, sp=(r.adv - w) if k == 0 and abs(r.adv - w) > TOL else None))
            pen = tx + r.adv
        else:
            chars.append(dict(base, t=r.ch, sp=None))
            pen = tx + w
        prev = r
    runs = []
    for c in chars:
        key = (c["font"], c["b"], c["i"], round(c["sz"], 3), c["baseline"], c["color"])
        if runs and runs[-1]["key"] == key and not runs[-1].get("sp") and not c.get("sp"):
            runs[-1]["t"] += c["t"]
        else:
            runs.append(dict(c, key=key))
    smax = max(c["sz"] for c in chars)
    asc = max(A_RATIO[c["font"]] * c["sz"] for c in chars)
    dsc = max(D_RATIO[c["font"]] * c["sz"] for c in chars)
    H = 1.2 * smax
    L["runs"] = runs
    L["x0"], L["x1"] = x_start, pen
    L["H"] = H
    L["base"] = asc + (H - asc - dsc) / 2
    L["smax"] = smax
    L["text"] = "".join(SYMBOL_BACK.get(c["t"], c["t"]) for c in chars)


def make_nodes(lines, prims, fonts):
    for L in lines:
        line_runs(L, fonts)
        rs = L["recs"]
        L["px0"] = rs[0].x
        L["px1"] = rs[-1].x + rs[-1].adv
        L["pcx"] = (L["px0"] + L["px1"]) / 2
        L["rot"] = rs[0].rot
        L["cont"] = rs[0].cont
        L["color0"] = rs[0].color
        L["dots"] = len(rs) == 1 and rs[0].src == "."
    nodes = []
    for L in lines:
        joined = False
        if nodes:
            N = nodes[-1]
            P = N["lines"][-1]
            pitch = L["ymain"] - P["ymain"]
            ok = (not L["rot"] and not P["rot"] and L["cont"] == P["cont"] and L["color0"] == P["color0"])
            if ok and L["dots"] and P["dots"] and abs(L["px0"] - P["px0"]) < 0.05 and 2.0 < pitch < 6.0:
                N["lines"].append(L)
                N["align"] = "l"
                joined = True
            elif ok and 9.3 <= pitch <= 12.2 and not L["dots"] and not P["dots"]:
                F = N["lines"][0]
                c_ok = abs(L["pcx"] - F["pcx"]) < 0.8
                l_ok = abs(L["px0"] - F["px0"]) < 0.35
                want = N.get("align")
                if want is None:
                    if c_ok and (not l_ok or L["cont"] is not None):
                        want = "ctr"
                    elif l_ok:
                        want = "l"
                    elif c_ok:
                        want = "ctr"
                if (want == "ctr" and c_ok) or (want == "l" and l_ok):
                    N["lines"].append(L)
                    N["align"] = want
                    joined = True
        if not joined:
            nodes.append({"lines": [L], "align": None})
    hosted = set()
    for ni, N in enumerate(nodes):
        N["key"] = "n%03d" % ni
        Ls = N["lines"]
        N["rot"] = Ls[0]["rot"]
        N["text"] = " / ".join(L["text"] for L in Ls)
        bb = [min(L["px0"] for L in Ls), Ls[0]["ymain"] - 0.68 * Ls[0]["smain"],
              max(L["px1"] for L in Ls), Ls[-1]["ymain"] + 0.2 * Ls[-1]["smain"]]
        N["pbbox"] = bb
        N["host"] = None
        if N["rot"]:
            N["align"] = "l"
            continue
        j = Ls[0]["cont"]
        if j is not None and j not in hosted and N["align"] in (None, "ctr"):
            b = prims[j]["bbox"]
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            ncx = sum(L["pcx"] for L in Ls) / len(Ls)
            ncy = (bb[1] + bb[3]) / 2
            if abs(ncx - cx) < 1.5 and abs(ncy - cy) < 3.0 and inside(bb, b, 1.0):
                N["host"] = j
                N["align"] = "ctr"
                hosted.add(j)
        if N["align"] is None:
            N["align"] = "l"
    return nodes


def layout_node(N, corr):
    """Vertical layout of a node: line spacing percentages and the top of the text block."""
    Ls = N["lines"]
    n = len(Ls)
    pct = [1.0] * n
    for i in range(1, n):
        P = Ls[i]["ymain"] - Ls[i - 1]["ymain"]
        below = Ls[i - 1]["H"] - Ls[i - 1]["base"]
        pct[i] = 1.0 - (Ls[i]["base"] + below - P) / Ls[i]["H"]
    if n > 1 and abs(Ls[0]["H"] - Ls[1]["H"]) < 0.01:
        pct[0] = pct[1]
    extra = corr.get("pct", [])
    for i in range(n):
        if i < len(extra):
            pct[i] += extra[i]
    N["pct"] = pct
    N["top"] = Ls[0]["ymain"] - (Ls[0]["base"] - (1.0 - pct[0]) * Ls[0]["H"])
    N["blockH"] = sum(pct[i] * Ls[i]["H"] for i in range(n))
    N["W"] = max(L["x1"] - L["x0"] for L in Ls)
    N["cx"] = sum((L["x0"] + L["x1"]) / 2 for L in Ls) / n
    N["left"] = min(L["x0"] for L in Ls)
    lx = corr.get("lx", [])
    N["shift"] = []
    for i, L in enumerate(Ls):
        s = (L["x0"] + L["x1"]) / 2 - N["cx"] if N["align"] == "ctr" else L["x0"] - N["left"]
        N["shift"].append(s + (lx[i] if i < len(lx) else 0.0) if n > 1 else 0.0)


def node_paras(N):
    out = []
    for i, L in enumerate(N["lines"]):
        out.append(para_xml(L["runs"], N["align"], N["pct"][i], L["smax"], N["shift"][i]))
    return out


# --------------------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------------------
class Ids(object):
    def __init__(self):
        self.n = 1

    def next(self):
        self.n += 1
        return self.n


def prim_xml(pr, ids, name, body=None, text_only=False):
    fill = None if text_only else fill_xml(pr["fill"], pr.get("fa"))
    head = ARROW if pr.get("head") else None
    tail = ARROW if pr.get("tail") else None
    ln = None if text_only else ln_xml(pr["stroke"], pr["width"], pr["dash"], head, tail, pr.get("sa"))
    k = pr["k"]
    x0, y0, x1, y1 = pr["bbox"]
    w, h = x1 - x0, y1 - y0
    if k == "line":
        return line_xml(ids.next(), name, pr["p0"], pr["p1"], ln)
    if k == "rect":
        return sp_xml(ids.next(), name, x0, y0, w, h, geom_prst("rect"), fill, ln, body)
    if k == "roundrect":
        adj = min(50000.0, pr["rad"] / min(w, h) * 100000.0)
        return sp_xml(ids.next(), name, x0, y0, w, h, geom_prst("roundRect", {"adj": adj}), fill, ln, body)
    if k == "ellipse":
        return sp_xml(ids.next(), name, x0, y0, w, h, geom_prst("ellipse"), fill, ln, body)
    if k == "diamond":
        return sp_xml(ids.next(), name, x0, y0, w, h, geom_prst("diamond"), fill, ln, body)
    if k == "star5":
        # PowerPoint rejects a star5 whose adjust list lacks the hf and vf scale factors
        star = geom_prst("star5", {"adj": pr["adj"], "hf": 105146, "vf": 110557})
        return sp_xml(ids.next(), name, x0, y0, w, h, star, fill, ln, body)
    if k == "or":
        return sp_xml(ids.next(), name, x0, y0, w, h, geom_prst("flowChartOr"), fill, ln, body)
    segs = []
    any_closed = False
    for s in pr["subs"]:
        segs.append(("m", (s["start"][0] - x0, s["start"][1] - y0)))
        for sg in s["segs"]:
            if sg[0] == "l":
                segs.append(("l", (sg[1][0] - x0, sg[1][1] - y0)))
            else:
                segs.append(("c",) + tuple((q[0] - x0, q[1] - y0) for q in sg[1:4]))
        if is_closed(s):
            segs.append(("z",))
            any_closed = True
    geom = geom_cust(w, h, segs, fill=bool(pr["fill"]) and any_closed)
    return sp_xml(ids.next(), name, x0, y0, w, h, geom, fill, ln, body)


def prim_name(pr, n):
    k = pr["k"]
    if pr.get("tip_of") is not None:
        return "Arrowhead %d" % n
    if pr.get("frame"):
        return "Dashed frame %d" % n
    if k == "line" or (k == "path" and not pr["fill"]):
        if pr.get("head") or pr.get("tail"):
            return "Arrow %d" % n
        if pr.get("shaft"):
            return "Arrow line %d" % n
        return ("Dashed line %d" if pr["dash"] else "Line %d") % n
    return {"rect": "Rectangle %d", "roundrect": "Rounded box %d", "ellipse": "Circle %d", "diamond": "Diamond %d",
            "star5": "Star %d", "or": "CNOT target %d"}.get(k, "Freeform %d") % n


def ink_bbox(img, scale, win):
    import numpy as np
    x0, y0, x1, y1 = [int(round(v * scale)) for v in win]
    sub = 255 - img[max(y0, 0):y1, max(x0, 0):x1].astype(np.int16)
    ys, xs = np.nonzero(sub > 60)
    if len(xs) == 0:
        return None
    return [(max(x0, 0) + xs.min()) / scale, (max(y0, 0) + ys.min()) / scale,
            (max(x0, 0) + xs.max() + 1) / scale, (max(y0, 0) + ys.max() + 1) / scale]


def cmd_build(prefix, out_pptx, text_only=False):
    import numpy as np
    from lxml import etree
    from PIL import Image
    from pptx import Presentation
    from pptx.util import Emu

    Image.MAX_IMAGE_PIXELS = None
    geom = json.load(open(prefix + ".json", encoding="utf-8"))
    W, H = geom["page"]
    corr_all = {}
    if os.path.exists(prefix + "_corr.json"):
        corr_all = json.load(open(prefix + "_corr.json", encoding="utf-8"))
    fonts = Fonts()
    prims = build_prims(geom, native_arrows="--native-arrows" in sys.argv)
    groups = find_groups(prims)
    recs = collect_recs(geom, prims)
    lines, overlays = split_lines(recs)
    nodes = make_nodes(lines, prims, fonts)
    rec_node = {}
    for N in nodes:
        layout_node(N, corr_all.get(N["key"], {}))
        N["over"] = []
        for L in N["lines"]:
            for r in L["recs"]:
                rec_node[id(r)] = N
    ids = Ids()

    # glyphs without a counterpart in the Windows fonts are drawn as exact outlines
    def glyph_shape(r, name):
        for g in geom.get("glyphs", []):
            if abs(g["x"] - r.px) < 0.03 and abs(g["y"] - r.py) < 0.03:
                break
        else:
            return None
        pts = [p for sg in g["segs"] for p in sg[1:]]
        x0, y0, x1, y1 = bbox_pts(pts)
        segs = [(sg[0],) + tuple((p[0] - x0, p[1] - y0) for p in sg[1:]) for sg in g["segs"]]
        xml = sp_xml(ids.next(), name, x0, y0, x1 - x0, y1 - y0, geom_cust(x1 - x0, y1 - y0, segs),
                     fill_xml(r.color), None)
        return ("glyph", xml, [x0, y0, x1, y1])

    n_outline = 0
    for N in nodes:
        for L in N["lines"]:
            for r in L["recs"]:
                if r.kind in ("outline", "bigout"):
                    sh = glyph_shape(r, "Big parenthesis" if r.kind == "bigout" else
                                     "Script letter " + SCRIPT.get(r.src, r.src))
                    if sh is None:
                        print("  note: no outline found for %r at %.2f, %.2f" % (r.src, r.px, r.py))
                        continue
                    N["over"].append(sh)
                    n_outline += 1

    # accents drawn as overlays that travel with their host through a group
    text_img = None
    for h, host in overlays:
        N = rec_node.get(id(host))
        if N is None:
            continue
        if h.kind == "widehat":
            sh = glyph_shape(h, "Wide hat accent")
            if sh is not None:
                N["over"].append(sh)
                n_outline += 1
                continue
        if h.kind == "hat":
            sz = h.size
            body = body_xml([para_xml([{"t": "\u02c6", "sz": sz, "color": h.color, "font": TNR}], "l", 1.0, sz)],
                            anchor="t")
            N["over"].append(("text", sp_xml(ids.next(), "Hat accent", h.x, h.y - 0.9375 * sz,
                                             fonts.adv("\u02c6", TNR, False, False, sz), 1.2 * sz,
                                             geom_prst("rect"), None, None, body, txbox=True),
                              [h.x, h.y - 0.9375 * sz, h.x + 2.7, h.y + 0.27 * sz]))
        else:
            if text_img is None:
                im = Image.open(prefix + "_text.png").convert("L")
                text_img = (np.asarray(im), im.size[0] / W)
            win = [h.x - 0.3, host.y - 1.05 * host.size, h.x + 0.62 * h.size, host.y - 0.72 * host.size]
            bb = ink_bbox(text_img[0], text_img[1], win)
            if bb is None:
                print("  note: widehat ink not found near", win)
                continue
            lw = 0.36
            x0, y0, x1, y1 = bb[0] + lw / 2, bb[1] + lw / 2, bb[2] - lw / 2, bb[3] - lw / 2
            segs = [("m", (0, y1 - y0)), ("l", ((x1 - x0) / 2, 0)), ("l", (x1 - x0, y1 - y0))]
            N["over"].append(("shape", sp_xml(ids.next(), "Wide hat accent", x0, y0, x1 - x0, y1 - y0,
                                              geom_cust(x1 - x0, y1 - y0, segs, fill=False), None,
                                              ln_xml(h.color, lw)), [x0, y0, x1, y1]))
    # thin rules (underline and overline of a symbol) follow the text they decorate
    skip = set()
    for j, pr in enumerate(prims):
        if pr["k"] == "line" and pr["width"] < 0.4 and not pr["dash"] and not pr["head"] and not pr["tail"]:
            if abs(pr["p0"][1] - pr["p1"][1]) < 1e-3 and dist(pr["p0"], pr["p1"]) < 8.0:
                mx, my = (pr["p0"][0] + pr["p1"][0]) / 2, pr["p0"][1]
                for N in nodes:
                    b = N["pbbox"]
                    if b[0] - 1 <= mx <= b[2] + 1 and b[1] - 2.5 <= my <= b[3] + 2.5 and not N["rot"]:
                        N["over"].append(("shape", prim_xml(pr, ids, "Accent bar"), pr["bbox"]))
                        skip.add(j)
                        break

    grp_of = {}
    for gi, (gname, members) in enumerate(groups):
        for m in members:
            grp_of[m] = gi
    host_node = dict((N["host"], N) for N in nodes if N["host"] is not None)

    top = []      # XML strings in z-order
    counters = {}
    emitted_groups = set()

    def one_prim(j):
        pr = prims[j]
        N = host_node.get(j)
        counters[pr["k"]] = counters.get(pr["k"], 0) + 1
        if N is None:
            if text_only:
                return [], pr["bbox"]
            return [prim_xml(pr, ids, prim_name(pr, counters[pr["k"]]))], pr["bbox"]
        b = pr["bbox"]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        c = corr_all.get(N["key"], {})
        dy = N["top"] - (cy - N["blockH"] / 2) + c.get("dy", 0.0)
        dx = N["cx"] - cx + c.get("dx", 0.0)
        ins = (max(0.0, 2 * dx), max(0.0, 2 * dy), max(0.0, -2 * dx), max(0.0, -2 * dy))
        body = body_xml(node_paras(N), anchor="ctr", ins=ins)
        xml = prim_xml(pr, ids, "Box: " + N["text"][:48], body, text_only)
        bb = list(b)
        kids = [xml]
        for kind, oxml, obb in N["over"]:
            if text_only and kind == "shape":
                continue
            kids.append(oxml)
            bb = [min(bb[0], obb[0]), min(bb[1], obb[1]), max(bb[2], obb[2]), max(bb[3], obb[3])]
        if len(kids) > 1 and not text_only:
            return [grp_xml(ids.next(), "Group: " + N["text"][:44], bb, kids)], bb
        return kids, bb

    for j, pr in enumerate(prims):
        if j in skip:
            continue
        gi = grp_of.get(j)
        if gi is None:
            top.extend(one_prim(j)[0])
            continue
        if gi in emitted_groups:
            continue
        emitted_groups.add(gi)
        gname, members = groups[gi]
        kids, bb = [], None
        for m in members:
            xmls, b = one_prim(m)
            kids.extend(xmls)
            bb = list(b) if bb is None else [min(bb[0], b[0]), min(bb[1], b[1]), max(bb[2], b[2]), max(bb[3], b[3])]
        if kids and not text_only:
            top.append(grp_xml(ids.next(), gname, bb, kids))
        else:
            top.extend(kids)

    report = []
    for N in nodes:
        Ls = N["lines"]
        c = corr_all.get(N["key"], {})
        rec = {"key": N["key"], "text": N["text"], "host": N["host"] is not None, "rot": bool(N["rot"]),
               "align": N["align"], "lines": []}
        for L in Ls:
            bbs = [r.bbox for r in L["recs"] if not r.big]
            rec["lines"].append({"bbox": bbox_pts([[b[0], b[1]] for b in bbs] + [[b[2], b[3]] for b in bbs]),
                                 "y": L["ymain"], "H": L["H"]})
        report.append(rec)
        if N["host"] is not None:
            continue
        dx, dy = c.get("dx", 0.0), c.get("dy", 0.0)
        paras = node_paras(N)
        if N["rot"]:
            # transformed frame (x' = -y, y' = x); the box is rotated 90 degrees counter-clockwise
            cxp, cyp = N["left"] + N["W"] / 2, N["top"] + N["blockH"] / 2
            rx, ry = cyp, -cxp
            body = body_xml(paras, anchor="t", autofit=True)
            xml = sp_xml(ids.next(), "Text: " + N["text"][:48], rx - N["W"] / 2 + dx, ry - N["blockH"] / 2 + dy,
                         N["W"], N["blockH"], geom_prst("rect"), None, None, body, rot=270.0, txbox=True)
            top.append(xml)
            continue
        bx = N["left"] if N["align"] == "l" else N["cx"] - N["W"] / 2
        body = body_xml(paras, anchor="t", autofit=True)
        xml = sp_xml(ids.next(), "Text: " + N["text"][:48], bx + dx, N["top"] + dy, N["W"], N["blockH"],
                     geom_prst("rect"), None, None, body, txbox=True)
        bb = [bx, N["top"], bx + N["W"], N["top"] + N["blockH"]]
        kids = [xml]
        for kind, oxml, obb in N["over"]:
            if text_only and kind == "shape":
                continue
            kids.append(oxml)
            bb = [min(bb[0], obb[0]), min(bb[1], obb[1]), max(bb[2], obb[2]), max(bb[3], obb[3])]
        if len(kids) > 1 and not text_only:
            top.append(grp_xml(ids.next(), "Group: " + N["text"][:44], bb, kids))
        else:
            top.extend(kids)

    prs = Presentation()
    prs.slide_width = Emu(E(W))
    prs.slide_height = Emu(E(H))
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    tree = slide.shapes._spTree
    for xml in top:
        tree.append(etree.fromstring(xml))
    prs.save(out_pptx)
    if not text_only:
        with open(prefix + "_lines.json", "w", encoding="utf-8") as fh:
            json.dump({"page": [W, H], "nodes": report}, fh, ensure_ascii=False, indent=1)
        kinds = {}
        for pr in prims:
            kinds[pr["k"]] = kinds.get(pr["k"], 0) + 1
        print("build: %d paths -> %d primitives %s" % (len(geom["paths"]), len(prims), kinds))
        print("       %d text nodes (%d inside shapes), %d accent overlays, %d glyph outlines, %d groups, "
              "%d top-level objects" % (len(nodes), sum(1 for N in nodes if N["host"] is not None), len(overlays),
                                        n_outline, len(groups), len(top)))
        if "--list" in sys.argv:
            for N in nodes:
                print("  %s %-3s %s%s  %s" % (N["key"], N["align"], "S" if N["host"] is not None else "-",
                                              "R" if N["rot"] else " ", N["text"]))


# --------------------------------------------------------------------------------------
# measure and compare
# --------------------------------------------------------------------------------------
def best_shift(a, b, M):
    import numpy as np
    n = len(a)
    a0 = a - a.mean()
    na = float(np.sqrt((a0 * a0).sum()))
    if na <= 0:
        return None
    sc = []
    for s in range(0, 2 * M + 1):
        seg = b[s:s + n]
        s0 = seg - seg.mean()
        nb = float(np.sqrt((s0 * s0).sum()))
        sc.append(float((a0 * s0).sum() / (na * nb)) if nb > 0 else -1.0)
    k = int(np.argmax(sc))
    frac = 0.0
    if 0 < k < len(sc) - 1:
        den = sc[k - 1] - 2 * sc[k] + sc[k + 1]
        if abs(den) > 1e-12:
            frac = 0.5 * (sc[k - 1] - sc[k + 1]) / den
    return k - M + frac, sc[k]


def same_canvas(im, w, h):
    """PowerPoint rounds the slide size to 1/8 pt, so its render can be a pixel larger; keep the origin and crop."""
    import numpy as np
    from PIL import Image
    canvas = Image.new("L", (w, h), 255)
    canvas.paste(im, (0, 0))
    return np.asarray(canvas, dtype=np.float32)


def cmd_measure(prefix, ppt_png, update=True):
    import numpy as np
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    info = json.load(open(prefix + "_lines.json", encoding="utf-8"))
    W, H = info["page"]
    pdf = 255.0 - np.asarray(Image.open(prefix + "_text.png").convert("L"), dtype=np.float32)
    ppt = 255.0 - same_canvas(Image.open(ppt_png).convert("L"), pdf.shape[1], pdf.shape[0])
    sc = pdf.shape[1] / W
    M = int(round(1.6 * sc))
    corr = {}
    if os.path.exists(prefix + "_corr.json"):
        corr = json.load(open(prefix + "_corr.json", encoding="utf-8"))
    worst = []
    for N in info["nodes"]:
        if N["rot"]:
            continue
        res = []
        for L in N["lines"]:
            x0, y0, x1, y1 = L["bbox"]
            c0, r0 = int(round(x0 * sc)), int(round(y0 * sc))
            c1, r1 = int(round(x1 * sc)), int(round(y1 * sc))
            if r0 - M < 0 or c0 - M < 0 or r1 + M > pdf.shape[0] or c1 + M > pdf.shape[1]:
                r0, c0 = max(r0, M), max(c0, M)
                r1, c1 = min(r1, pdf.shape[0] - M), min(c1, pdf.shape[1] - M)
            A = pdf[r0:r1, c0:c1]
            B = ppt[r0 - M:r1 + M, c0 - M:c1 + M]
            if A.size == 0 or A.sum() < 255.0 * 20:
                res.append(None)
                continue
            vy = best_shift(A.sum(axis=1), B.sum(axis=1), M)
            if vy is None:
                res.append(None)
                continue
            k = int(round(vy[0])) + M
            vx = best_shift(A.sum(axis=0), B[k:k + A.shape[0], :].sum(axis=0), M)
            if vx is None:
                res.append(None)
                continue
            res.append((vx[0] / sc, vy[0] / sc, vx[1], vy[1]))
        good = [r for r in res if r is not None and r[3] > 0.45]
        if not good or res[0] is None or res[0][3] <= 0.45:
            worst.append((9.9, N["key"], N["text"][:40], "unmeasured"))
            continue
        c = corr.setdefault(N["key"], {"dx": 0.0, "dy": 0.0, "pct": []})
        mdx = sum(r[0] for r in good) / len(good)
        c["dx"] -= mdx
        if len(res) > 1:
            lx = c.get("lx", [])
            lx += [0.0] * (len(res) - len(lx))
            for i in range(len(res)):
                if res[i] is not None and res[i][3] > 0.45:
                    lx[i] -= res[i][0] - mdx
            c["lx"] = lx
        c["dy"] -= res[0][1]
        pct = c.get("pct", [])
        pct += [0.0] * (len(res) - len(pct))
        prev = res[0][1]
        for i in range(1, len(res)):
            if res[i] is None or res[i][3] <= 0.45:
                continue
            pct[i] -= (res[i][1] - prev) / N["lines"][i]["H"]
            prev = res[i][1]
        c["pct"] = pct
        err = max(max(abs(r[0]), abs(r[1])) for r in good)
        worst.append((err, N["key"], N["text"][:40],
                      " ".join("(%+.2f,%+.2f)" % (r[0], r[1]) if r else "(--)" for r in res)))
    worst.sort(reverse=True)
    meas = [w for w in worst if w[3] != "unmeasured"]
    print("measure: %d nodes, max |error| %.3f pt, mean %.3f pt, unmeasured %d" % (
        len(meas), meas[0][0] if meas else 0.0, sum(w[0] for w in meas) / max(len(meas), 1),
        len(worst) - len(meas)))
    for w in worst[:14]:
        print("   %5.2f %s %-40s %s" % w)
    if update:
        with open(prefix + "_corr.json", "w", encoding="utf-8") as fh:
            json.dump(corr, fh, indent=1)


def cmd_compare(prefix, ppt_png, out_png, ppp=8.0):
    import numpy as np
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    geom = json.load(open(prefix + ".json", encoding="utf-8"))
    W, H = geom["page"]
    size = (int(round(W * ppp)), int(round(H * ppp)))
    pa = Image.open(prefix + "_full.png").convert("L")
    pb = Image.fromarray(same_canvas(Image.open(ppt_png).convert("L"), pa.size[0], pa.size[1]).astype(np.uint8))
    a = np.asarray(pa.resize(size, Image.LANCZOS), dtype=np.int16)
    b = np.asarray(pb.resize(size, Image.LANCZOS), dtype=np.int16)
    rgb = np.stack([a, b, b], axis=2).astype(np.uint8)   # PDF only: cyan, PowerPoint only: red
    Image.fromarray(rgb).save(out_png)
    d = np.abs(a - b)
    print("compare: mean |diff| %.3f, pixels over 64: %.3f%%" % (float(d.mean()), 100.0 * float((d > 64).mean())))


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    cmd = argv[1]
    args = [a for a in argv[2:] if not a.startswith("--")]
    if cmd == "extract":
        cmd_extract(args[0], args[1], float(args[2]) if len(args) > 2 else 24.0)
    elif cmd == "build":
        cmd_build(args[0], args[1], text_only="--text-only" in argv)
    elif cmd == "measure":
        cmd_measure(args[0], args[1], update="--no-update" not in argv)
    elif cmd == "compare":
        cmd_compare(args[0], args[1], args[2], float(args[3]) if len(args) > 3 else 8.0)
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
