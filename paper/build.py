"""Typeset manuscript.md and its data figures. Install paper/requirements.txt first."""
from html import escape
from importlib.resources import files
import os
import re

from reportlab.graphics import renderPDF
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle

from tables import HERE, ROOT, check
from figures import build, INK, TEAL, LINE, GRAY, WIDTH

pdfmetrics.registerFont(TTFont('Vera','Vera.ttf'))
pdfmetrics.registerFont(TTFont('VeraBold','VeraBd.ttf'))
pdfmetrics.registerFontFamily('Vera',normal='Vera',bold='VeraBold')
fonts=files('matplotlib')/'mpl-data/fonts/ttf'
pdfmetrics.registerFont(TTFont('DejaVuSerif',str(fonts/'DejaVuSerif.ttf')))
pdfmetrics.registerFont(TTFont('DejaVuSerifBold',str(fonts/'DejaVuSerif-Bold.ttf')))
pdfmetrics.registerFontFamily('DejaVuSerif',normal='DejaVuSerif',bold='DejaVuSerifBold')
W,H = A4
X = (W-WIDTH)/2
PAPER = ROOT/'output/pdf/steepest.pdf'
TITLE = 'Preconditioning Muon at the SVD limit'
GRAYBG = colors.HexColor('#EFF5F5')


def inline(s):
    s=escape(s)
    s=re.sub(r'\[([^\]]+)\]\((https://[^)]+)\)',r'<link href="\2" color="#006D68">\1</link>',s)
    s=re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',s)
    s=re.sub(r'`([^`]+)`',r'<font name="Courier" size="10">\1</font>',s)
    return s


def table(block):
    data = [[v.strip() for v in row.strip('|').split('|')] for row in block.splitlines()]
    del data[1]
    cols = { 'Change': [116,28,73,69,156,48] if len(data[0])==6 else [139,94,87,170],
             'Rate': [50,70,70,81,67,152], 'Iterations': [90,200,200] }[data[0][0]]
    t=Table(data,colWidths=cols,rowHeights=18)
    t.setStyle(TableStyle([
        ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),
        ('FONTNAME',(0,1),(-1,-1),'Helvetica'),
        ('FONTSIZE',(0,0),(-1,-1),9.5),
        ('ALIGN',(1,0),(-1,-1),'RIGHT'),
        ('TEXTCOLOR',(0,0),(-1,0),TEAL),
        ('TEXTCOLOR',(0,1),(-1,-1),INK),
        ('BACKGROUND',(0,0),(-1,0),GRAYBG),
        ('LINEBELOW',(0,0),(-1,-1),.45,LINE),
        ('VALIGN',(0,0),(-1,-1),'MIDDLE'),
        ('TOPPADDING',(0,0),(-1,-1),2),
        ('BOTTOMPADDING',(0,0),(-1,-1),1),
    ]))
    for row in data:
        for col,word in zip(cols,row):
            if pdfmetrics.stringWidth(word,'Helvetica-Bold',9.5)>col-10:
                raise ValueError('table cell too wide: '+word)
    return t


def block(s, figures):
    """Return the flowable, whitespace before/after, and PDF outline heading."""
    def para(body,face,size,leading,color,before,after,heading=None):
        style=ParagraphStyle('paper',fontName=face,fontSize=size,leading=leading,textColor=color)
        return Paragraph(inline(body),style),before,after,heading
    if s.startswith('# '):
        return para(s[2:],'VeraBold',22.2,27,INK,0,6,s[2:])
    if s.startswith('**Chris Caruso'):
        return para(s,'Helvetica',10.8,13,GRAY,0,9)
    if s.startswith('## '):
        return para(s[3:],'VeraBold',15 if s!='## Abstract' else 11.5,20,INK,6,6,s[3:])
    if s.startswith('### '):
        return para(s[4:],'Helvetica-Bold',12.5,15,TEAL,5,4)
    if s.startswith('> '):
        return para(s[2:],'DejaVuSerifBold',13.5,18,INK,1,6)
    if s.startswith('|'):
        return table(s),4,6,None
    if s.startswith('!['):
        name=re.search(r'figures/(\w+)\.svg',s)[1]
        return figures[name],3,6,None
    if s.startswith('*') and not s.startswith('**'):
        return para(s[1:-1],'Helvetica',9.3,12,GRAY,0,9)
    if re.match(r'^\[\d+\]',s):
        return para(s,'Helvetica',9.2,12,INK,0,4)
    return para(s,'DejaVuSerif',10.6,15.4,INK,0,9)


def page(c, source, number, figures):
    c.setFillColor(TEAL)
    c.setFont('VeraBold',9.3)
    c.drawString(X,H-37,'STEEPEST')
    c.setFont('Helvetica',9)
    c.setFillColor(GRAY)
    c.drawRightString(W-X,H-37,'OPTIMIZER GEOMETRY     /     RESEARCH NOTE')
    c.setLineWidth(.6)
    c.setStrokeColor(LINE)
    c.line(X,H-46,W-X,H-46)
    c.line(X,47,W-X,47)
    c.setFont('Helvetica',9)
    c.drawString(X,30,'Chris Caruso     /     December 2026')
    c.drawRightString(W-X,30,f'{number:02d}')
    source = re.sub(r'<!--.*?-->','',source,flags=re.S).strip()
    y=H-63
    for s in re.split(r'\n\s*\n',source):
        f,before,after,header = block(s.strip(), figures)
        if header:
            key=f'heading-{number}-{int(y)}'
            c.bookmarkPage(key,fit='FitH',top=y+12)
            c.addOutlineEntry(header,key,level=0)
        w,h=f.wrap(WIDTH, H)
        y-=before+h
        f.drawOn(c,X,y)
        y-=after
    print(f'Page {number} ends at {y:.1f} pt')
    if y<49:
        raise ValueError(f'page {number} would overflow')
    c.showPage()


def main():
    report=check()
    figures=build(report)
    pages=(HERE/'manuscript.md').read_text(encoding='utf-8').split('<!-- page -->')
    PAPER.parent.mkdir(exist_ok=True,parents=True)
    os.environ.setdefault('SOURCE_DATE_EPOCH','1797984000')  # 2026-12-23 UTC
    c=Canvas(str(PAPER),pagesize=A4,pageCompression=1,invariant=1)
    c.setTitle(TITLE)
    c.setAuthor('Chris Caruso')
    c.setSubject('Paired text8 experiments and an interval proof for the Muon quintic')
    for i,source in enumerate(pages,1):
        page(c,source,i,figures)
    c.save()
    print(PAPER.relative_to(ROOT))


if __name__=='__main__':
    main()
