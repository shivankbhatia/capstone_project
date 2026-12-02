#!/usr/bin/env python3
"""Flatten capstone_report.tex (custom TIET macros) into pandoc-friendly LaTeX.
Usage: python3 to_docx.py  (run in report/ after a pdflatex build, needs capstone_report.aux)
Output: flat.tex ; then pandoc + postprocess (see build_docx.sh)."""
import re, os, subprocess

TEXTW_IN = 6.25  # 450pt text width

aux = open('capstone_report.aux').read()
LAB = {m.group(1): (m.group(2), m.group(3)) for m in re.finditer(r'\\newlabel\{([^}]+)\}\{\{([^}]*)\}\{([^}]*)\}', aux)}

def num(lab):
    return LAB.get(lab, ('??', ''))[0]

def balanced(s, i):
    """s[i]=='{' -> return (content, index after closing brace)."""
    assert s[i] == '{', (s[i:i+40])
    d = 0
    for j in range(i, len(s)):
        c = s[j]
        if c == '\\':
            continue
        if c == '{' and (j == 0 or s[j-1] != '\\'):
            d += 1
        elif c == '}' and s[j-1] != '\\':
            d -= 1
            if d == 0:
                return s[i+1:j], j+1
    raise ValueError('unbalanced at ' + s[i:i+80])

def skipws(s, i):
    while i < len(s) and s[i] in ' \t\n':
        i += 1
    return i

def repl_macro(s, name, nargs, fn, opt=False):
    out, i = [], 0
    pat = re.compile(r'\\' + re.escape(name) + r'(?![A-Za-z])')
    while True:
        m = pat.search(s, i)
        if not m:
            out.append(s[i:]); break
        out.append(s[i:m.start()])
        j = m.end()
        args = []
        if opt:
            j2 = skipws(s, j)
            if j2 < len(s) and s[j2] == '[':
                k = s.index(']', j2); j = k + 1
        ok = True
        for _ in range(nargs):
            j = skipws(s, j)
            if j >= len(s) or s[j] != '{':
                ok = False; break
            a, j = balanced(s, j); args.append(a)
        if not ok:
            out.append(s[m.start():m.end()]); i = m.end(); continue
        out.append(fn(*args)); i = j
    return ''.join(out)

def pdf2png(path):
    if path.endswith('.pdf'):
        png = path[:-4] + '_docx.png'
        if not os.path.exists(png):
            subprocess.run(['pdftoppm', '-png', '-r', '220', '-singlefile', path, png[:-4]], check=True)
        return png
    return path

def width_in(w):
    m = re.match(r'\s*([0-9.]*)\\(linewidth|textwidth|columnwidth)', w)
    if m:
        return min(TEXTW_IN, float(m.group(1) or 1) * TEXTW_IN)
    m = re.match(r'\s*([0-9.]+)pt', w)
    if m:
        return min(TEXTW_IN, float(m.group(1)) / 72)
    return TEXTW_IN

def img(file, w):
    return '\n\n@@IMG@@%.2f@@%s@@\n\n' % (width_in(w), pdf2png(file))

def fcap(lab, cap):
    return '\n\n@@FCAP@@FIGURE %s: %s\n\n' % (num(lab), cap)

# ---------- read & inline
main = open('capstone_report.tex').read()
body = main[main.index('\\begin{document}') + len('\\begin{document}'):main.index('\\end{document}')]
body = re.sub(r'\\input\{([^}]+)\}', lambda m: open(m.group(1) + '.tex').read(), body)
body = re.sub(r'(?<!\\)%.*', '', body)  # comments

# ---------- cover page (tikz) -> centred lines
def cover(m):
    t = m.group(0)
    lines = []
    for nm in re.finditer(r'\\node\[([^\]]*)\][^{]*\{', t):
        j = nm.end() - 1
        c, _ = balanced(t, j)
        if 'IfFileExists' in c:
            lines.append('@@LOGO@@'); continue
        bold = 'bfseries' in nm.group(1)
        for part in re.split(r'\\\\', c):
            part = part.strip()
            if part:
                lines.append(('\\textbf{%s}' % part) if bold else part)
    return '\n\n'.join('@@CENTER@@' + l for l in lines) + '\n\n'
body = re.sub(r'\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}', cover, body, flags=re.S)

# ---------- manual TOC -> Word TOC field; LOT/LOF -> Word TOC fields on caption styles
body = re.sub(r'(\\pghead\{TABLE OF CONTENTS\}).*?(?=\\clearpage\s*%?\s*\n?\s*\\pghead\{LIST OF TABLES\})',
              r'\1\n\n@@TOC@@\n\n', body, flags=re.S)
body = re.sub(r'(\\pghead\{LIST OF TABLES\}[^\n]*\n).*?\\end\{longtable\}', r'\1\n\n@@LOT@@\n\n', body, flags=re.S)
body = re.sub(r'(\\pghead\{LIST OF FIGURES\}[^\n]*\n).*?\\end\{longtable\}', r'\1\n\n@@LOF@@\n\n', body, flags=re.S)

# ---------- algorithms -> numbered plain lines
def algo(m):
    t = m.group(0)
    cap = re.search(r'\\caption\{', t); c, _ = balanced(t, cap.end() - 1)
    lab = re.search(r'\\label\{([^}]+)\}', t).group(1)
    inner = re.search(r'\\begin\{algorithmic\}(\[\d\])?(.*?)\\end\{algorithmic\}', t, re.S).group(2)
    inner = repl_macro(inner, 'Call', 2, lambda a, b: '\\textsc{%s}(%s)' % (a, b))
    inner = repl_macro(inner, 'Comment', 1, lambda a: '\\quad $\\triangleright$ %s' % a)
    toks = re.split(r'(?=\\(?:Require|Ensure|State|For|EndFor|If|ElsIf|Else|EndIf|While|EndWhile|Function|EndFunction|Return)(?![A-Za-z]))', inner)
    out, depth, n = [], 0, 0
    for tk in toks:
        tk = tk.strip()
        if not tk:
            continue
        m2 = re.match(r'\\([A-Za-z]+)', tk); cmd = m2.group(1); rest = tk[m2.end():].strip()
        def arg(r):
            r = r.strip()
            if r.startswith('{'):
                a, k = balanced(r, 0); return a, r[k:].strip()
            return '', r
        pre = depth
        if cmd in ('Require', 'Ensure'):
            line = '\\textbf{%s:} %s' % ('Require' if cmd == 'Require' else 'Ensure', rest)
        elif cmd == 'State':
            line = rest
        elif cmd == 'Return':
            line = '\\textbf{return} ' + rest
        elif cmd in ('For', 'While'):
            a, r = arg(rest); line = '\\textbf{%s} %s \\textbf{do}' % (cmd.lower(), a); depth += 1
        elif cmd == 'If':
            a, r = arg(rest)
            if r:  # inline if ... \EndIf
                line = '\\textbf{if} %s \\textbf{then} %s' % (a, r); depth += 1
            else:
                line = '\\textbf{if} %s \\textbf{then}' % a; depth += 1
        elif cmd in ('Else', 'ElsIf'):
            a, r = arg(rest); pre = depth - 1
            line = '\\textbf{else}' + ((' \\textbf{if} %s \\textbf{then}' % a) if cmd == 'ElsIf' else '')
        elif cmd == 'Function':
            a, r = arg(rest); b, r = arg(r)
            line = '\\textbf{function} \\textsc{%s}(%s)' % (a, b); depth += 1
        elif cmd.startswith('End'):
            depth = max(0, depth - 1); pre = depth
            if out and out[-1][1].startswith('\\textbf{if}') and 'then} ' in out[-1][1] and not out[-1][1].endswith('then}'):
                out[-1] = (out[-1][0], out[-1][1] + ' \\textbf{end if}', out[-1][2]); continue
            line = '\\textbf{end %s}' % cmd[3:].lower()
        else:
            line = tk
        n += 1
        out.append((pre, line, n))
    res = ['\n\n@@ALGCAP@@\\textbf{Algorithm %s:} %s\n' % (num(lab), c)]
    for d, line, k in out:
        res.append('\n@@ALGLINE%d@@%d: %s\n' % (d, k, line))
    return ''.join(res) + '\n\n'
body = re.sub(r'\\begin\{algorithm\}.*?\\end\{algorithm\}', algo, body, flags=re.S)

# ---------- side-by-side panels -> one paragraph, half width each
def panels(m):
    files = re.findall(r'\\includegraphics\[width=\\linewidth\]\{([^}]+)\}', m.group(0))
    return '\n\n' + ' '.join('@@IMG@@2.95@@%s@@' % pdf2png(f) for f in files) + '\n\n'
body = re.sub(r'(\\begin\{minipage\}\[t\]\{0\.48\\linewidth\}\\centering\\includegraphics\[width=\\linewidth\]\{[^}]+\}\\par\\small \([ab]\) [^\\]*\\end\{minipage\}\s*(\\hfill)?\s*)+', panels, body)
# fbox/parbox wrappers -> content
body = re.sub(r'\\fbox\{\\parbox(\[[^\]]*\])*\{[^}]*\}\{', '{{', body)
body = body.replace('E/G replication (dashed: mean; band: 95\\% CI)', 'E/G replication (left: Study E; right: Study G; dashed: mean; band: 95\\% CI)')
# ---------- figures
body = repl_macro(body, 'fig', 4, lambda lab, f, w, cap: img(f, w) + fcap(lab, cap))
body = repl_macro(body, 'handfig', 4, lambda lab, h, cap, bp:
                  '\n\n@@HANDFIG@@\\textbf{[HAND-DRAWN DIAGRAM -- to be inserted]} Blueprint: %s\n\n' % bp + fcap(lab, cap))
body = repl_macro(body, 'fcap', 2, fcap)
body = repl_macro(body, 'includegraphics', 1, lambda f: img(f, '\\linewidth') if 'tiet_logo' not in f else '', opt=False)
# includegraphics with options: handle [width=..]
def inc_opt(m):
    opts, f = m.group(1), m.group(2)
    w = re.search(r'width=([^,\]]+)', opts)
    return img(f, w.group(1) if w else '\\linewidth')
body = re.sub(r'\\includegraphics\[([^\]]*)\]\{([^}]+)\}', inc_opt, body)
# protect the generated (already-processed) includegraphics from being processed again: done since width uses in

# ---------- headings
body = repl_macro(body, 'pghead', 1, lambda t: '\n\n\\section*{%s}\n\n' % t)
body = repl_macro(body, 'sech', 1, lambda t: '\n\n\\subsection*{%s}\n\n' % t)
body = repl_macro(body, 'subh', 1, lambda t: '\n\n\\subsubsection*{%s}\n\n' % t)
body = repl_macro(body, 'subsubh', 1, lambda t: '\n\n\\paragraph*{%s}\n\n' % t)
# appendix headings written by hand
body = re.sub(r'\\noindent\{\\fontsize\{16\}\{18\}\\selectfont\\B\{([^}]*)\}\}', r'\n\n\\section*{\1}\n\n', body)

# ---------- table captions
body = repl_macro(body, 'tcap', 2, lambda lab, cap: '\n\n@@TCAP@@TABLE %s: %s\n\n' % (num(lab), cap))

# ---------- references [n]
def rf(keys):
    ns = [num('ref:' + k.strip()) for k in keys.split(',')]
    return '[' + ', '.join(ns) + ']'
body = repl_macro(body, 'rf', 1, rf)
body = repl_macro(body, 'refrow', 2, lambda k, t: '[%s] & %s\\\\ \\hline' % (num('ref:' + k), t))

# ---------- inline macros
body = repl_macro(body, 'fillin', 1, lambda t: '[FILL IN: %s]' % re.sub(r'\\hspace\{[^}]*\}|~', ' ', t).strip())
body = repl_macro(body, 'todo', 1, lambda t: '[TODO: %s]' % t.strip())  # review notes (\showtodosfalse hides them in the PDF)
body = repl_macro(body, 'B', 1, lambda t: '\\textbf{%s}' % t)
body = repl_macro(body, 'R', 1, lambda t: t)
body = re.sub(r'\\(page)?ref\{([^}]+)\}', lambda m: (LAB.get(m.group(2), ('??', '??'))[1] if m.group(1) else num(m.group(2))), body)
body = re.sub(r'\\eqref\{([^}]+)\}', lambda m: '(%s)' % num(m.group(1)), body)
body = re.sub(r'\\label\{[^}]*\}', '', body)

# ---------- layout noise
noise = [r'\\pagenumbering\{[^}]*\}', r'\\thispagestyle\{[^}]*\}', r'\\newgeometry\{[^}]*\}', r'\\restoregeometry',
         r'\\vspace\*?\{[^}]*\}', r'\\hspace\*?\{[^}]*\}', r'\\fontsize\{[^}]*\}\{[^}]*\}\\selectfont', r'\\selectfont',
         r'\\st(?![A-Za-z])', r'\\normalsize', r'\\small', r'\\footnotesize', r'\\setlength\{[^}]*\}\{[^}]*\}',
         r'\\renewcommand\{\\arraystretch\}\{[^}]*\}', r'\\noindent', r'\\par(?![A-Za-z])', r'\\centering',
         r'\\rule\{[^}]*\}\{[^}]*\}', r'\\raggedleft', r'\\raggedright', r'\\sloppy', r'\\makebox\[[^\]]*\]\[[^\]]*\]',
         r'\\begin\{figure\}(\[[^\]]*\])?', r'\\end\{figure\}', r'\\begin\{minipage\}(\[[^\]]*\])?\{[^}]*\}', r'\\end\{minipage\}',
         r'\\hfill', r'\\linebreak', r'\\strut', r'\\addlinespace', r'\\protect']
for p in noise:
    body = re.sub(p, '', body)
body = body.replace('\\clearpage', '\n\n@@PAGEBREAK@@\n\n').replace('\\newpage', '\n\n@@PAGEBREAK@@\n\n')
body = re.sub(r'\{\\setlength\{[^}]*\}\{[^}]*\}', '{', body)

# ---------- tables: tabularx -> tabular, strip >{...} column decorations
def colspec(spec):
    spec = re.sub(r'>\{[^{}]*(\{[^{}]*\}[^{}]*)*\}', '', spec)
    spec = re.sub(r'<\{[^{}]*\}', '', spec)
    spec = re.sub(r'@\{[^{}]*\}', '', spec)
    spec = re.sub(r'p\{[^}]*\}', 'l', spec)
    spec = spec.replace('X', 'l')
    return spec
def tabx(m):
    s = m.group(0)
    j = s.index('{', len('\\begin{tabularx}')); w, k = balanced(s, j)
    spec, k2 = balanced(s, k)
    return '\\begin{tabular}{%s}' % colspec(spec)
body = re.sub(r'\\begin\{tabularx\}\{[^}]*\}\{', lambda m: m.group(0), body)
out, i = [], 0
for m in re.finditer(r'\\begin\{(tabularx|longtable|tabular)\}', body):
    pass
def fix_tables(s):
    res, i = [], 0
    pat = re.compile(r'\\begin\{(tabularx|longtable|tabular)\}')
    while True:
        m = pat.search(s, i)
        if not m:
            res.append(s[i:]); break
        res.append(s[i:m.start()]); j = m.end()
        if m.group(1) == 'tabularx':
            j = skipws(s, j); _, j = balanced(s, j)
        j = skipws(s, j)
        if s[j] == '[':
            j = s.index(']', j) + 1
        spec, j = balanced(s, j)
        res.append('\\begin{tabular}{%s}' % colspec(spec)); i = j
    s = ''.join(res)
    s = re.sub(r'\\end\{(tabularx|longtable)\}', r'\\end{tabular}', s)
    s = re.sub(r'\\endhead|\\endfirsthead|\\endfoot|\\endlastfoot', '', s)
    s = re.sub(r'\\multirow\{[^}]*\}\{[^}]*\}', '', s)
    s = re.sub(r'\\cline\{[^}]*\}', '', s)
    s = re.sub(r'\\rowcolor\{[^}]*\}(\[[^\]]*\])?', '', s)
    s = re.sub(r'\\cellcolor\{[^}]*\}', '', s)
    return s
body = fix_tables(body)
body = re.sub(r'\\begin\{tabular\}\{c\}(.*?)\\end\{tabular\}', lambda m: m.group(1).replace('\\\\', ' '), body, flags=re.S)
body = re.sub(r'\\begin\{tabular\}\{\}', r'\\begin{tabular}{l}', body)

body = re.sub(r'@@IMG@@([0-9.]+)@@([^@]+)@@', r'\\includegraphics[width=\1in]{\2}', body)
# remove stray empty groups left by layout macros
body = re.sub(r'\n{3,}', '\n\n', body)

pre = r"""\documentclass{article}
\usepackage{amsmath,amssymb,graphicx}
\begin{document}
"""
open('flat.tex', 'w').write(pre + body + '\n\\end{document}\n')
print('flat.tex written', len(body))
