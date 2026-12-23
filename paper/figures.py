"""Vector figures shared by the PDF and the GitHub manuscript."""
import math
from reportlab.graphics import renderSVG
from reportlab.graphics.shapes import Circle, Drawing, Line, Polygon, PolyLine, Rect, String
from reportlab.lib.colors import HexColor, white

from tables import HERE, POLAR, cycle

INK = HexColor('#142D40')
GRAY = HexColor('#465C69')
LINE = HexColor('#D5E0E5')
TEAL = HexColor('#006D68')
PALE = HexColor('#87B9B7')
RUST = HexColor('#A54722')
WIDTH = 490


def panel(height):
    d = Drawing(WIDTH, height)
    d.add(Rect(0, 0, WIDTH, height, fillColor=white, strokeColor=None))
    return d


def label(d, x, y, txt, size=9, color=GRAY, align='start', bold=False):
    d.add(String(x, y, txt, fontName='Helvetica-Bold' if bold else 'Helvetica',
                 fontSize=size, fillColor=color, textAnchor=align))


def line(d, x, y, u, v, color=LINE, w=.6):
    d.add(Line(x,y,u,v,strokeWidth=w,strokeColor=color))


def dot(d, x, y, r, color, edge=white):
    d.add(Circle(x,y,r,fillColor=color,strokeColor=edge,strokeWidth=.65))


def diamond(d, x, y, color):
    d.add(Polygon([x-5,y,x,y+5,x+5,y,x,y-5],fillColor=color,
                  strokeColor=white,strokeWidth=.7))


def polar(rows):
    d = panel(164)
    def x(v):
        return 128 + (v+.03)*8040
    label(d,5,148,'Change',9,INK,bold=True)
    label(d,128,148,'Paired change in loss (nats per character)',9,INK,bold=True)
    label(d,484,148,'Mean',9,INK,'end',True)
    line(d,4,140,486,140)
    for i in (-30,-25,-20,-15,-10,-5,0,5):
        pos = x(i/1000)
        line(d,pos,24,pos,139,GRAY if i==0 else LINE,1 if i==0 else .55)
        label(d,pos,10,'0' if i==0 else f'{i/1000:+.3f}',8.4,GRAY,'middle')
    for j,(name,key) in enumerate(POLAR):
        s = rows[key]['statistics']
        y = 119 - j*38
        color = TEAL if j==1 else INK
        label(d,5,y+1,name,10,color,bold=True)
        label(d,5,y-11,f"{s['n']} pairs",8.6)
        label(d,484,y-3,f"{s['mean']:+.6f}",9.6,color,'end',True)
        a,b = [x(v) for v in s['ci95']]
        line(d,a,y,b,y,color,2)
        for v in (a,b):
            line(d,v,y-3,v,y+3,color,1.3)
        # Pack nearly coincident x values on separate lanes. No x jitter.
        occupied = []
        for v in sorted(s['differences']):
            xi = x(v)
            lane = next(i for i in [9,-9,15,-15] if
                        all(abs(xi-u)>6 or abs(i-h)>5.5 for u,h in occupied))
            occupied.append((xi,lane))
            dot(d,xi,y+lane,2.9,RUST)
        diamond(d,x(s['mean']),y,color)
    return d


def memory(rows):
    d = panel(167)
    data = [r for k,r in rows.items() if k.startswith('H71-')]
    xs = [51 + 389*math.log(r['arm_a']['lr']/.003,4) for r in data]
    def y(v):
        return 86 + 17200*v
    label(d,4,153,'EMA minus instantaneous loss (nats per character)',9,INK,bold=True)
    line(d,331,156,349,156,PALE,1.3)
    label(d,353,153,'One seed',8.6)
    line(d,410,156,428,156,TEAL,2.3)
    label(d,432,153,'Mean',8.6)
    for i in [-3,-2,-1,0,1,2,3]:
        v=i/1000
        label(d,37,y(v)-3,'0' if i==0 else f'{v:+.3f}',8.5,GRAY,'end')
        line(d,44,y(v),451,y(v),GRAY if i==0 else LINE,1 if i==0 else .55)
    for x,r in zip(xs,data):
        label(d,x,17,f"{r['arm_a']['lr']:g}",9,INK,'middle')
    label(d,245,2,'Peak matrix learning rate',9,GRAY,'middle')
    lines=list(zip(*(r['statistics']['differences'] for r in data),strict=True))
    lines.append([r['statistics']['mean'] for r in data])
    for i,series in enumerate(lines):
        main=i==len(lines)-1
        color = TEAL if main else PALE
        points=[(x,y(v)) for x,v in zip(xs,series)]
        d.add(PolyLine([z for p in points for z in p],strokeColor=color,
                       strokeWidth=2.3 if main else 1))
        for x,yy in points:
            if main:
                diamond(d,x,yy,color)
            else:
                dot(d,x,yy,2.4,white,color)
    return d


def quintic():
    d = panel(151)
    a,b,c = map(float,cycle.coefficients())
    def p(x):
        return x*(a+x*x*(b+x*x*c))
    def y(v):
        return 31+v*80
    label(d,5,138,'After five iterations',9.5,INK,bold=True)
    label(d,305,138,'The attracting cycle',9.5,INK,bold=True)
    for h in [0,.5,1]:
        label(d,24,y(h)-3,f'{h:g}',8.7,GRAY,'end')
        line(d,31,y(h),266,y(h))
    pts=[]
    for i in range(1201):
        v=10**(-4+i/300)
        for _ in range(5):
            v=p(v)
        pts.extend([31+i*235/1200,y(v)])
    d.add(PolyLine(pts,strokeColor=TEAL,strokeWidth=1.7))
    for i,tick in enumerate(['0.0001','0.001','0.01','0.1','1']):
        label(d,31+i*235/4,17,tick,8.6,GRAY,'middle')
    label(d,148,2,'Normalized input singular value',9,GRAY,'middle')
    line(d,288,9,288,143)
    boxes,_,_=cycle.certify()
    for v in [.7,.9,1.1]:
        yy=34+(v-.65)*173
        label(d,319,yy-3,f'{v:g}',8.7,GRAY,'end')
        line(d,326,yy,483,yy)
    coords = [(331+21*i, 34+(float(sum(boxes[i%4])/2)-.65)*173) for i in range(8)]
    for (x1,y1),(x2,y2) in zip(coords,coords[1:]):
        line(d,x1,y1,x2,y2,INK,1.2)
    for i,(x,yy) in enumerate(coords):
        dot(d,x,yy,3.6,RUST if i%4==0 else TEAL)
        label(d,x,17,str(i%4+1),8.7,GRAY,'middle')
    label(d,405,2,'Position in cycle',9,GRAY,'middle')
    return d


def build(report):
    rows = {r['id']:r for r in report['comparisons']}
    drawings={'polar':polar(rows),'memory':memory(rows),'quintic':quintic()}
    target=HERE/'figures'
    target.mkdir(exist_ok=True)
    for key,d in drawings.items():
        svg=renderSVG.drawToString(d)
        # Strip the obsolete external DTD. Use a portable sans-serif fallback.
        svg=svg[svg.index('<svg '):].replace('font-family: Helvetica;',
                                            'font-family: Helvetica,Arial,sans-serif;')
        svg=svg.replace('<title>...</title>',f'<title>Steepest | {key}</title>')
        svg=svg.replace('font-family: Helvetica-Bold;',
                        'font-family: Helvetica,Arial,sans-serif; font-weight: bold;')
        svg=svg.replace('\t<desc>...</desc>\n','').replace(' transform=""','')
        svg=svg.replace(f'width="{WIDTH}" height="{d.height}"',
                        f'width="{2*WIDTH}" height="{2*d.height}"',1)
        (target/f'{key}.svg').write_text(svg,encoding='utf-8',newline='\n')
    return drawings
