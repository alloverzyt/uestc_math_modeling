"""Compile the paper with its nine native figures and verify the PDF image pixels."""
from pathlib import Path
from hashlib import sha256
import os
import shutil
import subprocess
import zipfile
import re
import pymupdf
from PIL import Image

root = Path(__file__).resolve().parent
paper = root / 'paper_A'
rendered = root / 'results_A'
if not any(rendered.glob('fig_q*.png')):
    rendered = paper / 'figures'
figures = sorted(rendered.glob('fig_q*.png'))
assert len(figures) == 9
image_hashes = {}
for path in figures:
    destination = paper / 'figures' / path.name
    if destination != path:
        shutil.copy2(path, destination)
    with Image.open(path) as img:
        image_hashes[sha256(img.convert('RGB').tobytes()).digest()] = path.name
main = (paper/'body.tex').read_text(encoding='utf8')
assert set(re.findall(r'figures/([^}]+\.png)', main)) == {p.name for p in figures}
engine = shutil.which('xelatex') or str(Path(os.environ['LOCALAPPDATA'])/'Programs/MiKTeX/miktex/bin/x64/xelatex.exe')
for _ in range(2):
    subprocess.run([engine, '-interaction=nonstopmode','-halt-on-error','-jobname=J022_English_Figures','Problem_A_J022.tex'],cwd=paper, stdout=subprocess.DEVNULL,check=True)
pdfpath = paper/'J022_English_Figures.pdf'
found = {}
with pymupdf.open(pdfpath) as document:
    for no, page in enumerate(document,1):
        for entry in page.get_images(full=True):
            pix = pymupdf.Pixmap(document,entry[0]); digest=sha256(pix.samples).digest()
            if digest in image_hashes:
                found[image_hashes[digest]] = no
    assert len(found)==9,found
    pages = [page.get_text() for page in document]
    ref_pages = [n for n,t in enumerate(pages,1) if 'Soumekh' in t and 'Wiley' in t]
    assert ref_pages and ref_pages[0] <= 25, ref_pages
    print('Total pages',len(document),'counted through references',ref_pages[0],'images verified:',sorted(found.items()))
with zipfile.ZipFile(root/'English_Figures.zip','w',zipfile.ZIP_DEFLATED) as archive:
    for path in figures:
        archive.write(path, path.name)
with zipfile.ZipFile(root/'English_Figures_and_Source.zip','w',zipfile.ZIP_DEFLATED) as archive:
    files = [root/'README.md', root/'requirements.txt', Path(__file__).resolve(), *paper.glob('*.tex'), *paper.glob('*.py'), *paper.glob('declaration.pdf'),*list((paper/'figures').glob('*.png')), *list((root/'src_A').glob('*.py')), *list((root/'results_A').glob('*.npz')), *list((root/'results_A').glob('*.json')), *list((root/'results_A').glob('*.csv'))]
    for p in files: archive.write(p,p.relative_to(root))
