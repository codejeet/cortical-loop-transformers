"""Build the architecture and cortical plates from original SVG paths and Cajal's 1899 plate.

Run in publication/ with Python 3, CairoSVG and Pillow. The Cajal scan is bundled in figures/.
Source: https://commons.wikimedia.org/wiki/File:Cajal_cortex_drawings.png
"""
import base64
import html
import math
from pathlib import Path
import random
from xml.etree import ElementTree as ET

import cairosvg

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
CREAM, INK, GRAY, BORDER = "#faf6e9", "#17363a", "#506263", "#c8c8b8"
INPUT, PEER, OUTPUT = "#386798", "#087860", "#ab4d35"
LOBE_COLORS = ["#007a64", "#2c78a0", "#7862a0", "#974e78", "#ac573b", "#9c762a", "#608341", "#486697"]
SANS, SERIF = "DejaVu Sans", "DejaVu Serif"
def el(tag,content="",**attrs):
    items=" ".join(f'{k.replace("_","-")}="{html.escape(str(v),quote=True)}"' for k,v in attrs.items())
    return f"<{tag} {items}>{content}</{tag}>"
def txt(x,y,value,size=16,color=INK,bold=False,align="start",family=SANS,**attrs):
    return el("text",html.escape(value),x=x,y=y,fill=color,font_size=size,font_weight="bold" if bold else "normal",
              font_family=family,text_anchor=align,**attrs)
def p(d,col,width=1.3,fill="none",**attrs):
    return el("path",d=d,fill=fill,stroke=col,stroke_width=width,stroke_linecap="round",stroke_linejoin="round",**attrs)
def rect(x,y,w,h,fill,stroke="none",radius=0,**attrs):
    return el("rect",x=x,y=y,width=w,height=h,fill=fill,stroke=stroke,rx=radius,**attrs)
def dot(x,y,r,fill,**attrs):
    return el("circle",cx=x,cy=y,r=r,fill=fill,**attrs)
def group(items,**attrs):return el("g","".join(items),**attrs)
def svg(w,h,items,title):
    return el("svg",el("title",html.escape(title))+"".join(items),xmlns="http://www.w3.org/2000/svg",
              width=w,height=h,viewBox=f"0 0 {w} {h}",role="img",aria_label=title)
def triangle(x,y,col,angle=0,size=4):
    return p(f"M {-size},-{size*.65} L {size},0 L {-size},{size*.65} Z",col,.3,col,transform=f"translate({x} {y}) rotate({angle})")
def token(x,y,n,col):
    return dot(x,y,10,col)+txt(x,y+4,str(n),12,"#ffffff",True,"middle")
def motif(n,items):
    return group(items,data_motif=n)

def hub():
    a=[rect(0,0,500,320,CREAM),txt(21,23,"FOUNDING LLM HUB",12,GRAY,True,letter_spacing=1.4)]
    a.extend([rect(116,34,251,34,"#e4edf1",INPUT,5),txt(241,57,"Shared residual input",17,INK,True,"middle")])
    xcols=[95,182,269,356]
    drive=[token(90,51,1,INPUT)]
    for x in xcols:
        drive.extend([p(f"M241 68 C241 79 {x} 73 {x} 94",INPUT,1.5),triangle(x,94,INPUT,90)])
    a.append(motif(1,drive))
    for j,x in enumerate(xcols):
        a.extend([rect(x-32,100,64,54,"#f0ede1","#a5b4a7",4),txt(x,122,f"C{j}",18,INK,True,"middle"),
                  txt(x,143,("1 step" if j<2 else "2 steps"),13,GRAY,False,"middle")])
    exchange=[token(78,188,2,PEER),rect(104,172,243,31,"#dcebdc",PEER,5),
              txt(225,193,"Per-token lateral mixer",15,PEER,True,"middle")]
    for x in xcols:
        join=max(115,min(x,339))
        exchange.extend([p(f"M{x} 154 C{x} 165 {join} 163 {join} 169",PEER,1.4),triangle(join,169,PEER,90,3)])
    exchange.extend([p("M104 187 H41 V90 H338",PEER,1.3,stroke_dasharray="3 3"),
                     txt(25,220,"Next tick",13,PEER,True),txt(25,237,"memory +",12,GRAY),txt(25,252,"feedback",12,GRAY)])
    for x in xcols:
        exchange.extend([p(f"M{x-18} 90 V97",PEER,.95),triangle(x-18,97,PEER,90,2.6)])
    a.append(motif(2,exchange))
    gate=[token(137,231,3,OUTPUT),p("M225 203 V213",OUTPUT,1.6),triangle(225,213,OUTPUT,90),
          rect(153,217,145,29,"#f6e3d8",OUTPUT,5),txt(225,237,"Gated writeback",15,OUTPUT,True,"middle"),
          p("M225 246 V264",OUTPUT,1.8),triangle(225,264,OUTPUT,90),txt(311,238,"after T ticks",13,GRAY)]
    a.append(motif(3,gate))
    a.extend([p("M367 50 H447 V279 H248","#7c8d89",1.3),triangle(248,279,"#7c8d89",180),
              dot(225,279,10,INK),txt(225,284,"+",16,"#fff",True,"middle"),p("M225 290 V300",INK,1.4),
              txt(225,316,"Updated residual stream",14,INK,True,"middle")])
    return svg(500,320,a,"Four-column LLM hub with residual drive, one or two local updates, recurrent mixing and gated output.")

def arbor(x,y,top,width,col,rng):
    """Draw an illustrative pyramidal soma with apical tuft and basal dendrites."""
    def jitter(k): return rng.uniform(-k,k)
    a=[]
    b=x+jitter(7)
    a.append(p(f"M{x:.1f} {y:.1f} Q{x+jitter(8):.1f} {(y+top)/2:.1f} {b:.1f} {top+9:.1f}",col,1.65))
    for side in [-1,1]:
        for j in range(5):
            t=(j+1)/6
            sx=b+(x-b)*t;sy=top+10+(y-top-13)*t
            endx=sx+side*(width*(.5+.65*rng.random())); endy=sy-(7+22*rng.random())
            midx=(sx+endx)/2; midy=(sy+endy)/2-2
            a.append(p(f"M{sx:.1f} {sy:.1f} Q{midx:.1f} {midy:.1f} {endx:.1f} {endy:.1f}",col,.83))
            a.append(p(f"M{midx:.1f} {midy:.1f} q{side*5} -3 {side*10} -10",col,.62))
        for j in range(5):
            ex=b+side*(8+j*width*.21+jitter(2));ey=top-4+abs(j-2)*1.4+jitter(3)
            a.append(p(f"M{b:.1f} {top+10:.1f} Q{(b+ex)/2:.1f} {ey+jitter(4):.1f} {ex:.1f} {ey:.1f}",col,.9))
        for j in range(4):
            ex=x+side*(13+j*width*.23);ey=y+j*4+jitter(7)
            a.append(p(f"M{x:.1f} {y:.1f} q{side*9} 5 {ex-x:.1f} {ey-y:.1f} m{-side*7} -2 l{side*9} 6",col,.82))
    a.append(p(f"M{x-4:.1f} {y+2:.1f} Q{x-1:.1f} {y-4:.1f} {x:.1f} {y-9:.1f} Q{x+1:.1f} {y-4:.1f} {x+4:.1f} {y+2:.1f} Q{x:.1f} {y+5:.1f} {x-4:.1f} {y+2:.1f}Z",col,.8,col))
    return a

def cortex():
    rng=random.Random(1457)
    a=[rect(0,0,500,320,CREAM),txt(18,23,"SENSORY NEOCORTEX",12,GRAY,True,letter_spacing=1.4)]
    bands=[(39,66,"I","#f2eddf"),(66,128,"II/III","#eae9d7"),(128,164,"IV","#e2e6d8"),(164,214,"V","#f1e5d4"),(214,260,"VI","#e9e3d6")]
    for top,bot,l,fc in bands:
        a.append(p(f"M48 {top} Q155 {top-9} 294 {top+1} L294 {bot+1} Q155 {bot-9} 48 {bot}Z","#c5c2b1",.6,fc))
        a.append(txt(42,(top+bot)/2+4,l,12,GRAY,False,"end"))
        for i in range(24 if l=="IV" else 10):
            x=rng.uniform(52,289);y=rng.uniform(top+4,bot-6)
            a.append(el("ellipse",cx=f"{x:.1f}",cy=f"{y:.1f}",rx=1.1 if l=="IV" else .9,ry=1.7,fill="#b0ac99",opacity=".58"))
    for x,y,top,w in [(90,194,56,20),(267,193,57,19),(113,235,162,15),(180,232,153,19),(202,108,58,15),(270,108,58,14),(75,112,65,15)]:
        a.extend(arbor(x,y,top,w,"#8c9280",rng))
    for x in [90,115,151,188,229,254]:
        for j in range(6):
            ang=j*math.pi/3+rng.uniform(-.3,.3)
            dx=math.cos(ang)*7;dy=math.sin(ang)*7
            a.append(p(f"M{x} 146 l{dx:.1f} {dy:.1f} l{dx*.4+1:.1f} {dy*.3:.1f}","#536c61",.75))
        a.append(dot(x,146,2.3,"#536c61"))
    a.extend(arbor(225,194,51,26,"#445d53",rng))
    lateral=arbor(145,108,54,17,PEER,rng)
    lateral.extend([p("M145 112 C146 122 163 120 176 108 S206 93 224 100 Q234 104 250 97",PEER,1.8),
                    p("M192 99 Q205 104 215 106 M220 100 Q238 88 245 89",PEER,1.05),triangle(250,97,PEER,-20,3.5)])
    a.append(motif(2,lateral))
    feed=[p("M77 268 C68 238 74 204 82 183 Q88 164 112 148",INPUT,2.0),
          p("M82 183 C101 168 126 157 151 150 M85 179 C75 158 78 153 90 148",INPUT,1.3),
          triangle(112,148,INPUT,-34),triangle(151,150,INPUT,-18,3),txt(52,290,"Thalamic input",13,INPUT,True)]
    a.append(motif(1,feed))
    a.append(motif(3,[p("M225 198 C227 208 213 227 221 240 Q229 251 226 268",OUTPUT,2),
                      triangle(226,269,OUTPUT,96),txt(185,290,"Deep output",13,OUTPUT,True)]))
    for n,y,col,anchor,words in [(2,89,PEER,(242,99),("Local","exchange")),(1,149,INPUT,(152,150),("Layer IV","input")),(3,215,OUTPUT,(227,203),("Layer V","projection"))]:
        ax,ay=anchor
        a.append(motif(n,[p(f"M{ax} {ay} L279 {ay} L299 {y} H319",col,.85,stroke_dasharray="2 3"),
                          token(330,y,n,col),txt(348,y-1,words[0],15,col,True),txt(348,y+17,words[1],14,col)]))
    scan = base64.b64encode((FIG/"cajal-cortex.png").read_bytes()).decode()
    original = el("image", x=0,y=0,width=672,height=777, **{"xmlns:xlink":"http://www.w3.org/1999/xlink","xlink:href":"data:image/png;base64,"+scan})
    a.append(el("svg",original,x=431,y=40,width=62,height=219,viewBox="411 0 261 777",preserveAspectRatio="xMidYMid slice",overflow="hidden"))
    a.append(txt(463,277,"Cajal",12,GRAY,True,"middle"))
    a.append(txt(463,292,"1899",12,GRAY,False,"middle"))
    a.append(txt(18,313,"Sensory circuit schematic with a historical cortex drawing.",12,GRAY))
    return svg(500,320,a,"Schematic sensory neocortex. Thalamic input reaches layer IV, local circuits exchange signals, and selected layer V pyramidal neurons project outward.")

def geometry(w,h,doc,x,y,width,height):
    data=ET.fromstring(doc)
    inner=''.join(ET.tostring(n,encoding="unicode") for n in data)
    return el("svg",inner,x=x,y=y,width=width,height=height,viewBox=f"0 0 {w} {h}")

def atlas():
    a=[rect(0,0,620,340,CREAM)]
    a.append(txt(22,26,"FROZEN DECODER",13,GRAY,True,letter_spacing=1.5))
    a.append(txt(191,26,"GRAFTED LOBES",13,GRAY,True,letter_spacing=1.5))
    for i in range(8):
        a.append(group([txt(202+i*51,51,chr(65+i),14,LOBE_COLORS[i],True,"middle")],data_stage=i))
    a.append(p("M38 48 V291",INK,2));a.append(triangle(38,291,INK,90,5))
    for r,layer in enumerate([11,23,35]):
        y=86+r*79
        a.extend([dot(38,y,5,INK),txt(53,y+5,f"Layer {layer}",16,INK,True),p(f"M124 {y} H165",GRAY,1.3),
                  triangle(163,y,GRAY),p(f"M166 {y+18} Q163 {y+25} 145 {y+25} H44",GRAY,1.15),triangle(44,y+25,GRAY,180,3.5),
                  rect(168,y-24,422,47,"#eeeddf","#bcc4b6",5)])
        for j,c in enumerate(LOBE_COLORS):
            x=182+j*51
            strands=[rect(x-3,y-18,44,35,"#faf7ee","#d2cfbd",4)]
            for b in range(4):
                xx=x+3+b*9.2
                strands.extend([p(f"M{xx} {y+12} C{xx-4} {y+5} {xx+3} {y-2} {xx+1} {y-12}",c,1.2),
                          dot(xx,y+1,2.15,c)])
            a.append(group(strands,data_stage=j))
    a.append(txt(168,309,"Each bundle contains four independent columns.",16,INK))
    return svg(620,340,a,"Stage H. Three decoder depths each hold eight groups of four separately weighted columns.")

def main():
    FIG.mkdir(exist_ok=True)
    model,tissue,hubs=hub(),cortex(),atlas()
    for name,art in [('hub-detail',model),('sensory-circuit',tissue),('growth-architecture',hubs)]:
        (FIG/(name+".svg")).write_text(art)
    paired=svg(1012,332,[rect(0,0,1012,332,CREAM),geometry(500,320,model,0,6,500,320),
                          p("M506 14 V316",BORDER,.8),geometry(500,320,tissue,512,6,500,320)],"A four-column language-model hub alongside its sensory-cortex inspiration.")
    cairosvg.svg2pdf(bytestring=paired.encode(),write_to=str(FIG/"cortical-comparison.pdf"))
    cairosvg.svg2pdf(bytestring=hubs.encode(),write_to=str(FIG/"three-hubs.pdf"))
    render_social(model,tissue,hubs)

def render_social(model,tissue,hubs):
    # These are complementary, ordered social figures. Both quote the same archive as the paper.
    w,h=1500,900
    bg=[rect(0,0,w,h,CREAM),txt(64,53,"CORTICAL LOOP LAB",20,PEER,True,letter_spacing=2.1),p("M64 76 H1436",BORDER,1.4)]
    def emit(filename,parts):
        doc=svg(w,h,bg+parts,filename)
        cairosvg.svg2png(bytestring=doc.encode(),write_to=str(ROOT/filename))
    emit("x-architecture.png",[txt(1435,53,"ARCHITECTURE  /  1 OF 2",19,GRAY,True,"end"),
          txt(62,167,"Cortical Loop Transformers:",69,INK,False,family=SERIF),
          txt(66,218,"A Novel Multi-Lobe Architecture for Large Language Models",32,GRAY),
          geometry(620,340,hubs,57,259,830,450),p("M918 275 V691",BORDER,1.2),
          txt(959,317,"Inside each hub",41,INK,False,family=SERIF),
          txt(961,382,"32 columns",34,PEER,True),txt(961,420,"Eight groups of four.",25,INK),
          txt(961,489,"1, 1, 2, 2",34,PEER,True),txt(961,528,"Local updates per column",25,INK),txt(961,559,"in each group, per tick.",25,INK),
          txt(961,620,"A → H",34,PEER,True),txt(961,657,"New groups can read earlier ones.",23,INK),
          rect(0,738,w,162,"#18373b"),txt(64,789,"GRID LOBE OFF",19,"#a5daca",True,letter_spacing=1.3),
          txt(64,848,"Spatial QA rose from 80 to 99 correct.",35,"#fff7e9",False,family=SERIF),
          txt(780,789,"SPATIAL LOBE OFF",19,"#f1bd9f",True,letter_spacing=1.3),
          txt(780,848,"Analogies fell from 72 to 11 correct.",35,"#fff7e9",False,family=SERIF),
          txt(1435,882,"128 questions per task · Stage H · Four ticks",17,"#d0d9ce",False,"end")])
    emit("x-card.png",[txt(1435,53,"CORTICAL INSPIRATION  /  2 OF 2",19,GRAY,True,"end"),
          txt(62,163,"What the model borrows from cortex",63,INK,False,family=SERIF),
          txt(66,217,"Follow the matching numbers across the two circuits.",27,GRAY),
          geometry(500,320,model,54,253,681,436),p("M748 269 V682",BORDER,1.4),
          geometry(500,320,tissue,767,253,680,435),
          rect(0,734,w,166,"#18373b"),
          txt(64,792,"1   Distribute input",31,"#adcaea",True),txt(532,792,"2   Exchange signals",31,"#a5daca",True),
          txt(1030,792,"3   Send output",31,"#f0bba1",True),
          txt(64,852,"Gates and clocked ticks are engineering choices. Cortex drawing detail by Santiago Ramón y Cajal, 1899.",23,"#f4efdf")])
if __name__=="__main__":main()
