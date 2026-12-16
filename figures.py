import numpy as np
import pandas as pd
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from study import OUT, network, choose

ROOT = OUT.parent
data = pd.read_csv(OUT / 'users.csv')
main = data[data.case == 'B4']
colors = {'Power':'#344566','Near':'#bd5229','Ratio':'#86519d','Swap':'#007e72'}


def chart():
    canvas = Canvas(str(ROOT / 'rates.pdf'), pagesize=(350,195))
    canvas.setFont('Helvetica',10)
    for tick in range(6):
        level = 31 + 27*tick
        canvas.setStrokeColor(HexColor('#d5dbe2'))
        canvas.line(32,level,336,level)
        canvas.drawRightString(26,level-3,f'{tick/5:.1f}')
        canvas.drawCentredString(32+60.8*tick,17,str(tick))
    canvas.drawCentredString(184,3,'Per-user spectral efficiency bound (bit/s/Hz)')
    canvas.drawString(4,177,'CDF')
    for idx,(name,color) in enumerate(colors.items()):
        values = np.sort(main[main.method == name].bound)
        canvas.setStrokeColor(HexColor(color))
        canvas.setLineWidth(1.9)
        canvas.setDash([[],[4,2],[1,2],[7,2,1,2]][idx])
        start = 37+76*idx
        canvas.line(start,181,start+17,181)
        canvas.drawString(start+20,177,name)
        path = canvas.beginPath()
        path.moveTo(32,31)
        for rank,value in enumerate(values,1):
            if value > 5:
                break
            path.lineTo(32+60.8*value,31+135*rank/len(values))
        canvas.drawPath(path)
    canvas.save()


def topology():
    pos,dist,gain = network(0,80,8)
    methods = dict(choose(pos,dist,gain,4))
    rng = np.random.default_rng([261215,0,32])
    rng.uniform(0,500,(32,2))
    users = rng.uniform(0,500,(12,2))
    canvas = Canvas(str(ROOT / 'map.pdf'),pagesize=(528,207))
    for idx,name in enumerate(['Near','Power','Swap']):
        canvas.saveState()
        canvas.translate(6+176*idx,21)
        canvas.setStrokeColor(HexColor('#ccd6df'))
        canvas.rect(0,0,164,164)
        canvas.setFont('Helvetica-Bold',12)
        canvas.drawCentredString(82,171,name)
        canvas.setStrokeColor(HexColor(colors[name]))
        canvas.setLineWidth(1.8)
        for pick in methods[name][0]:
            canvas.line(*(users[0]*.328),*(pos[pick,:2]*.328))
        for ap,point in enumerate(pos[:,:2]*.328):
            canvas.setFillColor(HexColor('#233953' if ap<24 else '#dd7828'))
            if ap<24:
                canvas.circle(*point,2.6,fill=1,stroke=0)
            else:
                canvas.rect(*(point-3.2),6.4,6.4,fill=1,stroke=0)
        canvas.setFillColor(HexColor('#007e72'))
        canvas.circle(*(users[0]*.328),4.2,fill=1,stroke=0)
        canvas.restoreState()
    canvas.setFont('Helvetica',11)
    canvas.drawCentredString(264,4,'Navy circles: ground APs     /     Orange squares: aerial APs     /     Green dot: target user')
    canvas.save()


def tradeoff():
    table = pd.read_csv(OUT/'paired.csv')
    table = table[table.case=='B4'].set_index('method')
    canvas = Canvas(str(ROOT/'tradeoff.pdf'),pagesize=(346,154))
    for column,(metric,title,extent) in enumerate([('bound','Statistical bound',0.6),('instant','Coherent SE',2.0)]):
        center = 120+column*149
        canvas.setFont('Helvetica-Bold',10)
        canvas.drawCentredString(center,141,title)
        canvas.setFont('Helvetica',9)
        for step in (-1,0,1):
            xpos = center + step*53
            canvas.setStrokeColor(HexColor('#8593a1' if not step else '#dfe5eb'))
            canvas.line(xpos,29,xpos,132)
            canvas.drawCentredString(xpos,17,f'{extent*step:g}')
        for rank,name in enumerate(['Greedy','Swap','Thin','Screen','Proxy']):
            level = 122-21*rank
            if not column:
                canvas.drawString(3,level-3,name)
            delta,low,high = [center+table.loc[name,metric+suffix]*53/extent for suffix in ['_diff','_low','_high']]
            color = HexColor('#007568' if low>center else '#af4624' if high<center else '#273c57')
            canvas.setStrokeColor(color)
            canvas.setFillColor(color)
            canvas.setLineWidth(1.4)
            canvas.line(low,level,high,level)
            canvas.circle(delta,level,2.9,fill=1,stroke=0)
            canvas.setFillColor(HexColor('#162e45'))
    canvas.drawCentredString(173,2,'Guard minus comparator (bit/s/Hz); positive favors Guard')
    canvas.save()


chart()
topology()
tradeoff()
summary = pd.read_csv(OUT/'summary.csv').set_index(['case','method'])
if len(summary)!=43 or not summary.index.is_unique:
    raise ValueError('Missing or duplicated scenario rows')
with (ROOT/'matrix.tex').open('w') as stream:
    for name in ['Near','Power','Ratio','Greedy','Swap','All','Exact']:
        fields = [name]
        for case in ['B2','B4','B8','H40','H120','Ground','Small']:
            fields.append(f"{summary.loc[(case,name),'sum']:.3f}" if (case,name) in summary.index else '--')
        print(' & '.join(fields)+r' \\',file=stream)
