import fitz
from core.ocr_engine import _run_tile_ocr
from pathlib import Path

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
print(f"Tile: {pix.width}x{pix.height}")
print(f"Page: {page.rect.width}x{page.rect.height} pt")

lines = _run_tile_ocr("/tmp/test_tile/left.png", 300)
print(f"Lines: {len(lines)}")

page_w, page_h = page.rect.width, page.rect.height
tile_w_pt = 0.35 * page_w
sx = tile_w_pt / pix.width
sy = page_h / pix.height
print(f"Scale: sx={sx:.4f} sy={sy:.4f}")

for l in lines[:15]:
    raw_w = l["x1_px"] - l["x0_px"]
    w_page = raw_w * sx
    t = l["text"]
    print(f"  raw_w_px={raw_w:>4d} w_page_pt={w_page:>6.1f} : {t[:70]}")

pdf.close()
