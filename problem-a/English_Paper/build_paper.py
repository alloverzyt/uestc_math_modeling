"""Compile the paper with all ten native English figures and verify PDF layout, TOC, page limit, and image pixels."""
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
assert len(figures) == 10, f"Expected 10 figures, found {len(figures)}: {[p.name for p in figures]}"
image_hashes = {}
for path in figures:
    destination = paper / 'figures' / path.name
    if destination != path:
        shutil.copy2(path, destination)
    with Image.open(path) as img:
        image_hashes[sha256(img.convert('RGB').tobytes()).digest()] = path.name

main = (paper / 'body.tex').read_text(encoding='utf8')
cited_figs = set(re.findall(r'figures/([^}]+\.png)', main))
assert cited_figs == {p.name for p in figures}, f"Mismatch: {cited_figs ^ {p.name for p in figures}}"

engine = shutil.which('xelatex') or str(Path(os.environ['LOCALAPPDATA']) / 'Programs/MiKTeX/miktex/bin/x64/xelatex.exe')
for _ in range(3):
    res = subprocess.run(
        [engine, '-interaction=nonstopmode', '-halt-on-error', '-jobname=J022_English_Figures', 'Problem_A_J022.tex'],
        cwd=paper, capture_output=True, text=True, encoding='utf-8', errors='replace', check=True
    )

log_txt = (paper / 'J022_English_Figures.log').read_text(encoding='utf-8', errors='replace')
overfull = [ln for ln in log_txt.splitlines() if 'Overfull \\hbox' in ln]
print(f"Overfull hbox count: {len(overfull)}")
for ln in overfull[:5]:
    print("  WARN:", ln)

pdfpath = paper / 'J022_English_Figures.pdf'
found = {}
with pymupdf.open(pdfpath) as document:
    for no, page in enumerate(document, 1):
        for entry in page.get_images(full=True):
            pix = pymupdf.Pixmap(document, entry[0])
            digest = sha256(pix.samples).digest()
            if digest in image_hashes:
                found[image_hashes[digest]] = no
    assert len(found) == 10, f"Missing embedded figures: {set(image_hashes.values()) - set(found.keys())}"
    pages = [page.get_text() for page in document]
    ref_pages = [n for n, t in enumerate(pages, 1) if 'Through-the-Wall Radar Imaging' in t]
    assert ref_pages and ref_pages[0] <= 25, f"Counted pages exceeded 25: {ref_pages}"
    # Verify single-page TOC (Contents on page 3, Section 1 starts on page 4)
    assert 'Contents' in pages[2] and 'Problem Restatement' in pages[3], "TOC spilled beyond page 3!"
    print('Total pages:', len(document), '| Counted through References:', ref_pages[0], '(<= 25 OK) | TOC single-page OK | All 10 figures verified:', sorted(found.items()))

with zipfile.ZipFile(root / 'English_Figures.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
    for path in figures:
        archive.write(path, path.name)

with zipfile.ZipFile(root / 'English_Figures_and_Source.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
    files = [
        root / 'README.md', root / 'requirements.txt', Path(__file__).resolve(),
        *paper.glob('*.tex'), *paper.glob('*.py'),
        *list((paper / 'figures').glob('*.png')),
        *list((root / 'src_A').glob('*.py')),
        *list((root / 'results_A').glob('*.npz')),
        *list((root / 'results_A').glob('*.json')),
        *list((root / 'results_A').glob('*.csv')),
    ]
    seen = set()
    for p in files:
        if p.exists() and p not in seen:
            seen.add(p)
            archive.write(p, p.relative_to(root))
