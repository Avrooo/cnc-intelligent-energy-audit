"""Rasterize original vector figures at a 174 mm publication width, 600 dpi RGB."""
from pathlib import Path
import os, fitz
from PIL import Image
root=Path(os.environ.get('CNC_ROOT',Path(__file__).parent)); out=root/'V5_figures'
for pdf in sorted(out.glob('Fig*.pdf')):
 with fitz.open(pdf) as doc:
  page=doc[0];factor=(174/25.4*600)/page.rect.width
  pix=page.get_pixmap(matrix=fitz.Matrix(factor,factor),colorspace=fitz.csRGB,alpha=False)
  im=Image.frombytes('RGB',[pix.width,pix.height],pix.samples)
  im.save(pdf.with_suffix('.tiff'),compression='tiff_lzw',dpi=(600,600))
  print(pdf.stem,im.size,im.mode)
