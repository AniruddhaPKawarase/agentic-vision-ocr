import fitz
from core.ocr_engine import _run_tile_ocr
from pathlib import Path
from PIL import Image
from collections import defaultdict

pdf = fitz.open("Mechanical/M-101C-MECHANICAL FIRST FLOOR PLAN -NORTHEAST CENTER.pdf")
page = pdf[0]
for p in pdf:
    if p.rotation != 0:
        p.set_rotation(0)

mat = fitz.Matrix(300/72, 300/72)
left_rect = fitz.Rect(0, 0, page.rect.width * 0.35, page.rect.height)
pix = page.get_pixmap(matrix=mat, clip=left_rect, alpha=False)
Path("/tmp/test_tile").mkdir(exist_ok=True)
pix.save("/tmp/test_tile/left.png")

lines = _run_tile_ocr("/tmp/test_tile/left.png", 300)

page_w, page_h = page.rect.width, page.rect.height
tile_w_pt = 0.35 * page_w
img = Image.open("/tmp/test_tile/left.png")
tw, th = img.size
img.close()
sx = tile_w_pt / tw
sy = page_h / th

print(f"Page: {page_w}x{page_h} pt")
print(f"Tile: {tw}x{th} px")
print(f"Scale: sx={sx:.4f} sy={sy:.4f}")

for l in lines:
    l["x0_pt"] = round(l["x0_px"] * sx, 1)
    l["y0_pt"] = round(l["y0_px"] * sy, 1)
    l["x1_pt"] = round(l["x1_px"] * sx, 1)
    l["y1_pt"] = round(l["y1_px"] * sy, 1)
    l["w_pt"] = round(l["x1_pt"] - l["x0_pt"], 1)

widths = sorted(l["w_pt"] for l in lines)
print(f"w_pt: min={widths[0]}, max={widths[-1]}, median={widths[len(widths)//2]}")

# Show all lines with their converted coordinates
for l in lines:
    print(f"  w_pt={l['w_pt']:>6.1f} x0={l['x0_pt']:>6.1f} y0={l['y0_pt']:>6.1f} : {l['text'][:60]}")

pdf.close()
