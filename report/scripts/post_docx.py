#!/usr/bin/env python3
"""Post-process pandoc output: markers -> Word formatting, TOC/LOT/LOF fields, table borders,
TIET page setup and fonts. Usage: python3 post_docx.py raw.docx capstone_report.docx"""
import re, sys, zipfile, shutil

src, dst = sys.argv[1], sys.argv[2]
z = zipfile.ZipFile(src)
files = {n: z.read(n) for n in z.namelist()}
doc = files['word/document.xml'].decode()

def set_ppr(p, add, style=None):
    """Insert properties into a paragraph's pPr (replacing pStyle if style given)."""
    m = re.match(r'<w:p(?: [^>]*)?>(<w:pPr>.*?</w:pPr>)?', p, re.S)
    head = p[:m.end()]
    ppr = m.group(1) or '<w:pPr></w:pPr>'
    if style:
        ppr = re.sub(r'<w:pStyle [^>]*/>', '', ppr)
        ppr = ppr.replace('<w:pPr>', '<w:pPr><w:pStyle w:val="%s"/>' % style, 1)
    ppr = ppr.replace('</w:pPr>', add + '</w:pPr>')
    ppr = order_ppr(ppr)
    tag = re.match(r'<w:p(?: [^>]*)?>', p).group(0)
    return tag + ppr + p[m.end():]

ORDER = ['pStyle','keepNext','keepLines','pageBreakBefore','framePr','widowControl','numPr','suppressLineNumbers','pBdr','shd','tabs',
         'suppressAutoHyphens','kinsoku','wordWrap','overflowPunct','topLinePunct','autoSpaceDE','autoSpaceDN','bidi','adjustRightInd',
         'snapToGrid','spacing','ind','contextualSpacing','mirrorIndents','suppressOverlap','jc','textDirection','textAlignment',
         'textboxTightWrap','outlineLvl','divId','cnfStyle','rPr','sectPr','pPrChange']
def order_ppr(ppr):
    inner = ppr[len('<w:pPr>'):-len('</w:pPr>')]
    kids, i = [], 0
    while i < len(inner):
        m = re.match(r'<w:([A-Za-z]+)\b', inner[i:])
        name = m.group(1)
        sc = re.match(r'<w:%s\b[^>]*/>' % name, inner[i:])
        if sc:
            el = sc.group(0)
        else:
            end = inner.index('</w:%s>' % name, i) + len('</w:%s>' % name); el = inner[i:end]
        kids.append((name, el)); i += len(el)
    seen = {}
    for n, el in kids:
        seen[n] = el  # later wins (duplicates)
    return '<w:pPr>' + ''.join(seen[n] for n in sorted(seen, key=lambda n: ORDER.index(n) if n in ORDER else 99)) + '</w:pPr>'

def field(instr, placeholder):
    return ('<w:p><w:r><w:fldChar w:fldCharType="begin" w:dirty="true"/></w:r>'
            '<w:r><w:instrText xml:space="preserve"> %s </w:instrText></w:r>'
            '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
            '<w:r><w:t>%s</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>') % (instr, placeholder)

PLACE = 'Right-click and choose Update Field (or press F9) to build this list.'
BOX = ('<w:pBdr><w:top w:val="single" w:sz="6" w:space="4" w:color="000000"/><w:left w:val="single" w:sz="6" w:space="4" w:color="000000"/>'
       '<w:bottom w:val="single" w:sz="6" w:space="4" w:color="000000"/><w:right w:val="single" w:sz="6" w:space="4" w:color="000000"/></w:pBdr>'
       '<w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/><w:spacing w:before="240" w:after="240"/>')

def para(m):
    p = m.group(0)
    txt = ''.join(re.findall(r'<w:t[^>]*>([^<]*)</w:t>', p))
    def strip(mark):
        return re.sub(r'(<w:t[^>]*>)' + re.escape(mark), r'\1', p, count=1)
    if '@@PAGEBREAK@@' in txt:
        return '<w:p><w:r><w:br w:type="page"/></w:r></w:p>'
    if txt.startswith('@@TOC@@'):
        return field('TOC \\o "1-3" \\h \\z \\u', PLACE)
    if txt.startswith('@@LOT@@'):
        return field('TOC \\h \\z \\t "Table Caption,1"', PLACE)
    if txt.startswith('@@LOF@@'):
        return field('TOC \\h \\z \\t "Image Caption,1"', PLACE)
    if txt.startswith('@@CENTER@@'):
        return set_ppr(strip('@@CENTER@@'), '<w:jc w:val="center"/><w:spacing w:before="60" w:after="60"/>')
    if txt.startswith('@@TCAP@@'):
        return set_ppr(strip('@@TCAP@@'), '<w:keepNext/><w:jc w:val="center"/>', 'TableCaption')
    if txt.startswith('@@FCAP@@'):
        return set_ppr(strip('@@FCAP@@'), '<w:jc w:val="center"/>', 'ImageCaption')
    if txt.startswith('@@ALGCAP@@'):
        return set_ppr(strip('@@ALGCAP@@'), '<w:keepNext/><w:pBdr><w:top w:val="single" w:sz="8" w:space="2" w:color="000000"/><w:bottom w:val="single" w:sz="4" w:space="2" w:color="000000"/></w:pBdr><w:spacing w:before="200" w:after="60"/>', 'Compact')
    m2 = re.match(r'@@ALGLINE(\d+)@@', txt)
    if m2:
        d = int(m2.group(1))
        return set_ppr(strip(m2.group(0)), '<w:keepNext/><w:spacing w:before="0" w:after="0"/><w:ind w:left="%d"/>' % (240 + 400 * d), 'Compact')
    if txt.startswith('@@HANDFIG@@'):
        return set_ppr(strip('@@HANDFIG@@'), BOX)
    if '<w:drawing' in p:
        return set_ppr(p, '<w:keepNext/><w:jc w:val="center"/>')
    return p

doc = re.sub(r'<w:p(?: [^>]*)?>(?:(?!<w:p[ >]).)*?</w:p>', para, doc, flags=re.S)

# table borders + centered tables
BORD = ('<w:tblBorders>' + ''.join('<w:%s w:val="single" w:sz="4" w:space="0" w:color="000000"/>' % e
        for e in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV')) + '</w:tblBorders>')
TEXTW = 9000  # 450pt in twips
def fix_table(m):
    t = m.group(0)
    if '<w:tbl>' in t[6:]:
        return t  # nested: leave
    rows = re.findall(r'<w:tr>.*?</w:tr>', t, re.S)
    ncol = len(re.findall(r'<w:gridCol ', t))
    if ncol == 0:
        return t
    lens = [[] for _ in range(ncol)]
    for r in rows:
        c = 0
        for tc in re.findall(r'<w:tc>.*?</w:tc>', r, re.S):
            span = int((re.search(r'<w:gridSpan w:val="(\d+)"', tc) or [0, 1])[1])
            txt = ''.join(re.findall(r'<(?:w|m):t[^>]*>([^<]*)</(?:w|m):t>', tc))
            if span == 1 and c < ncol:
                longest = max([len(w) for w in txt.split()] + [0])
                lens[c].append((len(txt), longest))
            c += span
    want = []
    for col in lens:
        if not col:
            want.append(4.0); continue
        avg = sum(a for a, _ in col) / len(col); mx = max(a for a, _ in col); word = max(w for _, w in col)
        want.append(max(word * 0.9, min(mx, (avg + mx) / 2 + 2), 3.0))
    tot = sum(want)
    w = [max(500, int(TEXTW * x / tot)) for x in want]
    k = TEXTW / sum(w); w = [int(x * k) for x in w]
    grid = '<w:tblGrid>' + ''.join('<w:gridCol w:w="%d"/>' % x for x in w) + '</w:tblGrid>'
    t = re.sub(r'<w:tblGrid>.*?</w:tblGrid>', grid, t, flags=re.S)
    def cellw(rm):
        r = rm.group(0); c = [0]
        def onecell(cm):
            tc = cm.group(0)
            span = int((re.search(r'<w:gridSpan w:val="(\d+)"', tc) or [0, 1])[1])
            ww = sum(w[c[0]:c[0] + span]); c[0] += span
            tc = re.sub(r'<w:tcW [^>]*/>', '', tc)
            if '<w:tcPr />' in tc[:40] or '<w:tcPr/>' in tc[:40]:
                tc = re.sub(r'<w:tcPr ?/>', '<w:tcPr><w:tcW w:w="%d" w:type="dxa"/></w:tcPr>' % ww, tc, count=1)
            elif '<w:tcPr>' in tc[:20]:
                tc = tc.replace('<w:tcPr>', '<w:tcPr><w:tcW w:w="%d" w:type="dxa"/>' % ww, 1)
            else:
                tc = tc.replace('<w:tc>', '<w:tc><w:tcPr><w:tcW w:w="%d" w:type="dxa"/></w:tcPr>' % ww, 1)
            return tc
        return re.sub(r'<w:tc>.*?</w:tc>', onecell, r, flags=re.S)
    t = re.sub(r'<w:tr>.*?</w:tr>', cellw, t, flags=re.S)
    look = (re.search(r'<w:tblLook [^>]*/>', t) or [''])[0]
    pr = ('<w:tblPr><w:tblStyle w:val="Table"/><w:tblW w:w="%d" w:type="dxa"/><w:jc w:val="center"/>' % TEXTW + BORD +
          '<w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="70" w:type="dxa"/><w:right w:w="70" w:type="dxa"/></w:tblCellMar>' + look + '</w:tblPr>')
    t = re.sub(r'<w:tblPr>.*?</w:tblPr>', pr, t, count=1, flags=re.S)
    return t
doc = re.sub(r'<w:tbl>.*?</w:tbl>', fix_table, doc, flags=re.S)

# page setup: US Letter, TIET margins (left 95pt, right 67pt, top/bottom 72pt), page numbers in footer
sect = ('<w:sectPr><w:footerReference w:type="default" r:id="rIdFtr1"/><w:pgSz w:w="12240" w:h="15840"/>'
        '<w:pgMar w:top="1440" w:right="1340" w:bottom="1440" w:left="1900" w:header="720" w:footer="720" w:gutter="0"/></w:sectPr>')
doc = re.sub(r'<w:sectPr\s*/>|<w:sectPr>.*?</w:sectPr>', sect, doc, flags=re.S)
if 'xmlns:r=' not in doc[:2000]:
    doc = doc.replace('<w:document ', '<w:document xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" ', 1)
files['word/document.xml'] = doc.encode()

files['word/footer1.xml'] = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:pPr><w:jc w:val="center"/></w:pPr>'
    '<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>'
    '<w:r><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:t>1</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r></w:p></w:ftr>').encode()
rels = files['word/_rels/document.xml.rels'].decode()
rels = rels.replace('</Relationships>', '<Relationship Id="rIdFtr1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/></Relationships>')
files['word/_rels/document.xml.rels'] = rels.encode()
ct = files['[Content_Types].xml'].decode()
if 'Extension="png"' not in ct:
    ct = ct.replace('</Types>', '<Default Extension="png" ContentType="image/png"/></Types>')
ct = ct.replace('</Types>', '<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/></Types>')
files['[Content_Types].xml'] = ct.encode()

# styles: Times New Roman 12 body, black bold headings, caption sizes
st = files['word/styles.xml'].decode()
st = re.sub(r'<w:rFonts [^>]*/>', '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="Times New Roman" w:cs="Times New Roman"/>', st)
st = re.sub(r'(<w:docDefaults>.*?<w:sz w:val=")\d+(")', r'\g<1>24\2', st, flags=re.S)
st = re.sub(r'<w:color w:val="[0-9A-Fa-f]{6}"\s*/>', '<w:color w:val="000000"/>', st)
st = re.sub(r'<w:color [^>]*/>', '<w:color w:val="000000"/>', st)
FONT = '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="Times New Roman" w:cs="Times New Roman"/>'
def restyle(sid, sz, bold=False, align=None):
    global st
    m = re.search(r'<w:style [^>]*w:styleId="%s".*?</w:style>' % sid, st, re.S)
    if not m:
        return
    x = m.group(0)
    rpr = '<w:rPr>' + FONT + ('<w:b/><w:bCs/>' if bold else '<w:b w:val="0"/><w:i w:val="0"/><w:iCs w:val="0"/>') + '<w:color w:val="000000"/><w:sz w:val="%d"/><w:szCs w:val="%d"/></w:rPr>' % (sz, sz)
    x = re.sub(r'<w:rPr>.*?</w:rPr>', '', x, flags=re.S)
    if align:
        if '<w:pPr>' in x:
            x = re.sub(r'<w:pPr>.*?</w:pPr>', lambda mm: order_ppr(re.sub(r'\s+(?=<)', '', mm.group(0)).replace('</w:pPr>', '<w:jc w:val="%s"/></w:pPr>' % align)), x, flags=re.S)
        else:
            x = x.replace('</w:style>', '<w:pPr><w:jc w:val="%s"/></w:pPr></w:style>' % align)
    x = x.replace('</w:style>', rpr + '</w:style>')
    st = st.replace(m.group(0), x)
restyle('Heading1', 32, True, 'right'); restyle('Heading2', 28, True, 'center'); restyle('Heading3', 24, True); restyle('Heading4', 24, True)
restyle('Caption', 20); restyle('TableCaption', 20); restyle('ImageCaption', 20); restyle('Compact', 20)
st = st.replace('/>&gt;', '/>')
files['word/styles.xml'] = st.encode()

# ask Word to refresh TOC/LOT/LOF on open
se = files['word/settings.xml'].decode()
if 'updateFields' not in se:
    for t in ['<w:hdrShapeDefaults','<w:footnotePr','<w:endnotePr','<w:compat','<w:docVars','<w:rsids','<m:mathPr','<w:themeFontLang','<w:clrSchemeMapping','<w:decimalSymbol','</w:settings>']:
        if t in se:
            se = se.replace(t, '<w:updateFields w:val="true"/>' + t, 1); break
files['word/settings.xml'] = se.encode()

with zipfile.ZipFile(dst, 'w', zipfile.ZIP_DEFLATED) as out:
    for n, b in files.items():
        if not n.endswith('/'):
            out.writestr(n, b)
print('wrote', dst)
