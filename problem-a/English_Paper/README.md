# English figures for Team J022

All nine figures use the original Q1, Q2 and Q3 computations and panel arrangements. English text is defined at the plotting calls. The scripts render curves, heat maps and point clouds onto fresh canvases.

## Installation and compilation

The tested environment uses Python 3.11.9 and MiKTeX 25.12 with XeLaTeX. Install the Python dependencies with `python -m pip install -r requirements.txt`. The TeX document uses the `article` class, `graphicx` and `amsmath`.

With the supplied appendix files, enter `paper_A` and run `xelatex -interaction=nonstopmode -halt-on-error -jobname=J022_English_Figures Problem_A_J022.tex` twice. For a competition copy, supply the team's completed `paper_A/declaration.pdf`. The repository PDF uses a non-identifying cover page. Appendix code and the AI use report follow the counted manuscript.

To regenerate the plots, execute the three `src_A/q*.py` scripts in question order from the workspace containing the organizer's `竞赛题目` data directory. Put this source tree in `English_Paper` under that workspace. The numerical pipeline uses Python, NumPy, pandas, Pillow and OpenCV. The PNG files are written to `English_Paper/results_A`. `build_paper.py` copies those files to the LaTeX project, compiles the PDF, and uses PyMuPDF to compare its embedded image pixels with the generated PNG files.
