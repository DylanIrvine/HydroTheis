import re, numpy as np
from scipy.special import exp1
from scipy.optimize import brentq
src=open('../../StreamDepletion/logo/HydroCAPTURE_hex.svg').read()
head=src.split('<g\n     id="layer-rim"')[0]
head=head.replace('HydroCAPTURE_hex.svg','HydroTHEIS_hex.svg')
rim='''  <g
     id="layer-rim"
     inkscape:groupmode="layer"
     inkscape:label="Rim">
    <polygon
       id="rim"
       points="433.0,12.0 855.6,256.0 855.6,744.0 433.0,988.0 10.4,744.0 10.4,256.0"
       fill="none"
       stroke="#C9CED6"
       style="stroke-width:5" />
  </g>
'''
# Theis cones: s = A W((r/R)^2), drawn either side of the bore
x0=433.0; wt=455.0      # bore axis and pre-pumping water table (y)
def cone(A,R,rmax=300,rmin=14,n=60):
    r=np.geomspace(rmin,rmax,n)
    s=A*exp1((r/R)**2)
    left=[(x0-ri, wt+si) for ri,si in zip(r[::-1],s[::-1])]
    right=[(x0+ri, wt+si) for ri,si in zip(r,s)]
    return left,right
def path(pts):
    return 'M '+' L '.join(f'{x:.1f},{y:.1f}' for x,y in pts)
# central: 230 px below the water table at the casing
A=230/exp1((14/220)**2)
curves=[('central',A,220,'stroke-width:11'),
        ('low',A*0.62,150,'stroke-width:6;stroke-dasharray:14,10;stroke-opacity:0.85'),
        ('high',A*1.30,330,'stroke-width:6;stroke-dasharray:14,10;stroke-opacity:0.85')]
icon=['  <g\n     id="layer-icon"\n     inkscape:groupmode="layer"\n     inkscape:label="Icon">']
# ground surface and the water table before pumping
icon.append(f'    <path id="ground" style="fill:none;stroke:#ffffff;stroke-width:8;stroke-linecap:round" d="M 128,385 H 738" />')
icon.append(f'    <path id="watertable" style="fill:none;stroke:#ffffff;stroke-width:5;stroke-dasharray:4,12;stroke-linecap:round;stroke-opacity:0.8" d="M 128,{wt} H 738" />')
# water-table triangle marker
icon.append(f'    <path id="wt_marker" style="fill:none;stroke:#ffffff;stroke-width:4;stroke-linejoin:round;stroke-opacity:0.9" d="M 650,{wt-26} L 680,{wt-26} L 665,{wt-6} Z" />')
for name,a,R,st in curves:
    l,r=cone(a,R)
    for side,pts in (('l',l),('r',r)):
        icon.append(f'    <path id="cone_{name}_{side}" style="fill:none;stroke:#ffffff;{st};stroke-linecap:round;stroke-linejoin:round" d="{path(pts)}" />')
# the bore: casing from above the ground to depth, with a screen
icon.append(f'    <path id="casing" style="fill:none;stroke:#ffffff;stroke-width:8;stroke-linejoin:round" d="M {x0-12},360 V 815 M {x0+12},360 V 815" />')
icon.append(f'    <path id="screen" style="fill:none;stroke:#ffffff;stroke-width:5" d="M {x0-12},735 H {x0+12} M {x0-12},755 H {x0+12} M {x0-12},775 H {x0+12} M {x0-12},795 H {x0+12} M {x0-12},815 H {x0+12}" />')
icon.append(f'    <path id="headworks" style="fill:none;stroke:#ffffff;stroke-width:8;stroke-linecap:round;stroke-linejoin:round" d="M {x0-24},360 H {x0+24} M {x0},360 V 335 H {x0+70} V 350" />')
icon.append('  </g>')
text='''  <g
     id="layer-text"
     inkscape:groupmode="layer"
     inkscape:label="Text">
    <text
       id="title"
       x="433.0"
       y="285.0"
       text-anchor="middle"
       font-family="'Titillium Web', sans-serif"
       font-weight="400"
       font-size="97"
       fill="#F2F4F7">HydroTHEIS</text>
  </g>
</svg>
'''
logo=head+rim+'\n'.join(icon)+'\n'+text
open('./HydroTHEIS_hex.svg','w').write(logo)
# icon version: no title, the drawing moved up to the centre
ic='\n'.join(icon).replace('inkscape:label="Icon">','inkscape:label="Icon"\n     transform="translate(0,-90)">',1)
open('./HydroTHEIS_icon.svg','w').write(head+rim+ic+'\n</svg>\n')
