"""Generate the typeset code appendix using only the Python standard library."""
from pathlib import Path
import ast
import io
import tokenize

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    ('src_A/radar_io.py', 'Packet reader, array geometry and synchronization'),
    ('src_A/plot_lib.py', 'Curve, section and point-cloud renderers'),
    ('src_A/q1_calibration_ranging.py', 'Channel calibration and range estimation'),
    ('src_A/q2_2d_imaging.py', 'Gain compensation and wall sections'),
    ('src_A/q3_3d_imaging.py', 'Three-dimensional back-projection'),
    ('paper_A/robust.py', 'Metal-target threshold sensitivity'),
    ('paper_A/extra_experiments.py', 'Ablation, gain sensitivity and shadow analysis'),
)


def source_lines(path):
    text = path.read_text(encoding='utf-8-sig')
    tree = ast.parse(text)
    omitted = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and ast.get_docstring(node, clean=False) is not None:
            doc = node.body.pop(0)
            omitted.update(range(doc.lineno, doc.end_lineno + 1))
    lines = text.splitlines()
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.COMMENT:
            i, col = token.start
            lines[i - 1] = lines[i - 1][:col]
    keep = [(n, line.rstrip()) for n, line in enumerate(lines, 1) if n not in omitted and line.strip()]
    # Equality of all executable AST nodes guards against masking actual code.
    stripped = '\n'.join(line for _, line in keep) + '\n'
    assert ast.dump(ast.parse(stripped)) == ast.dump(tree), path
    return keep


def display_rows(text, width=98):
    # Preserve Unicode code points unambiguously on a portable ASCII TeX font.
    pending = text.expandtabs(4).encode('ascii', 'backslashreplace').decode('ascii')
    while len(pending) > width:
        cut = pending.rfind(' ', width // 2, width)
        cut = cut + 1 if cut >= 0 else width
        yield pending[:cut]
        pending = pending[cut:]
    yield pending


def main():
    out = [r'\clearpage\section{Computational source listings}',
           r'The listings give the implementation used for the figures and tables. The left margin shows original source line numbers. A continuation mark (\texttt{>}) identifies a display wrap. Comments, docstrings and blank lines are omitted. Non-ASCII characters in literals are shown as Unicode escape sequences. Use the packaged UTF-8 files to run the analysis.', '']
    for i, (filename, purpose) in enumerate(FILES):
        rows = source_lines(ROOT / filename)
        if i:
            out.append(r'\clearpage')
        out.extend([r'\subsection{' + purpose + '}', r'\noindent\texttt{\detokenize{' + filename + '}}',
                    r'\begingroup\fontsize{8.2}{10}\selectfont\setlength{\parskip}{0pt}\begin{verbatim}'])
        physical = 0
        for lineno, line in rows:
            for part, segment in enumerate(display_rows(line)):
                prefix = f'{lineno:4d}  ' if not part else '   >  '
                out.append(prefix + segment)
                physical += 1
        out.extend([r'\end{verbatim}', r'\endgroup', ''])
        print(f'{filename}: {len(rows)} retained, {physical} display lines, executable AST checked')
    target = Path(__file__).with_name('code_appendix.tex')
    target.write_text('\n'.join(out), encoding='ascii')


if __name__ == '__main__':
    main()
