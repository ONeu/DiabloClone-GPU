"""DiabloClone GPU prototype v0.9.20.1. Python 3.10+, pyglet 2, moderngl, numpy.
Install: python -m pip install pyglet moderngl numpy
Start: python diabloclone_gpu_v092.py
Standalone GPU renderer. Procedural terrain, deterministic props, mouse A*.
"""
import math
import time
import heapq
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import queue
from collections import OrderedDict, deque
import json
import os
from datetime import datetime
from pathlib import Path
from functools import lru_cache

try:
    import numpy as np
    import pyglet
    from pyglet.window import key, mouse
    import moderngl
except ImportError as exc:
    raise SystemExit('Fehlendes Paket: python -m pip install pyglet moderngl numpy') from exc

SEED = 14721
CHUNK = 96
STEP = 6
NAV = 6
CHUNK_MARGIN = 1
SCENE_R = 75.0
HEX_DIRS=((1,0),(0,1),(-1,1),(-1,0),(0,-1),(1,-1))


def fade(t): return t*t*(3-2*t)
def hsh(i,j):
    n=(i*374761393+j*668265263+SEED*1442695041)&0xffffffff
    n=((n^(n>>13))*1274126177)&0xffffffff
    return ((n^(n>>16))&0xffffffff)/0xffffffff

def noise(x,y):
    i,j=math.floor(x),math.floor(y)
    u,v=fade(x-i),fade(y-j)
    a=hsh(i,j)*(1-u)+hsh(i+1,j)*u
    b=hsh(i,j+1)*(1-u)+hsh(i+1,j+1)*u
    return a*(1-v)+b*v

def clamp(v,lo=0.,hi=1.):
    return max(lo,min(hi,v))


def ridge(x,y):
    """Broad continuous mountain chains, domain-warped to avoid straight bands."""
    warp_x=(noise(x/410+13,y/410-7)-.5)*120
    warp_y=(noise(x/390-8,y/390+21)-.5)*120
    a=noise((x+warp_x)/520+5,(y+warp_y)/520-4)
    b=noise((x+warp_x)/240-7,(y+warp_y)/240+8)
    r=1-abs(2*b-1)
    return clamp((a-.43)*2.8)*r*r


def river_center(x):
    return -160+65*math.sin(x/290+.8)+23*math.sin(x/91-1.2)


def river_distance(x,y):
    return abs(y-river_center(x))


def scene_world(q,r):
    return SCENE_R*math.sqrt(3)*(q+r/2),SCENE_R*1.5*r


def scene_axial(x,y):
    rf=y/(1.5*SCENE_R)
    qf=x/(math.sqrt(3)*SCENE_R)-rf/2
    xx,zz=qf,rf;yy=-xx-zz
    rx,ry,rz=round(xx),round(yy),round(zz)
    dx,dy,dz=abs(rx-xx),abs(ry-yy),abs(rz-zz)
    if dx>dy and dx>dz:rx=-ry-rz
    elif dy>dz:ry=-rx-rz
    else:rz=-rx-ry
    return int(rx),int(rz)


def shared_edge(q,r,d):
    """Canonical edge: identical port for both physical neighbors.

    Existing river and road corridors determine primary connectors;
    occasional deterministic branches extend the road network.
    """
    dq,dr=HEX_DIRS[d]
    a,b=sorted(((q,r),(q+dq,r+dr)))
    ax,ay=scene_world(*a);bx,by=scene_world(*b)
    mx,my=(ax+bx)*.5,(ay+by)*.5
    if abs(my-river_center(mx))<24:return 'river'
    if abs(my-path_center(mx))<22:return 'road'
    return 'road' if hsh(a[0]*31+b[0]*7,a[1]*17+b[1]*23)<.10 else 'wild'


def scenario_ports(q,r):
    return tuple(shared_edge(q,r,d) for d in range(6))


def load_scenarios():
    """Read editor v0.1/v0.2 JSON files; skip invalid entries safely."""
    folder=Path(__file__).with_name('scenarios')
    templates=[]
    if not folder.is_dir():return ()
    for path in sorted(folder.glob('*.json')):
        try:
            obj=json.loads(path.read_text(encoding='utf-8-sig'))
            if obj.get('format')!='DiabloCloneHexScenario' or obj.get('version')!=1:continue
            ports=obj['ports'];corners=obj['corner_heights'];objects=obj['objects']
            if len(ports)!=6 or len(corners)!=6 or obj['biome'] not in ('forest','meadow','rock'):continue
            if any(port not in ('wild','road','river','cliff') for port in ports):continue
            if len(objects)>300:continue
            cleaned=[]
            for item in objects:
                if item.get('type') not in ('tree','rock','bush'):continue
                x,y,size=float(item['x']),float(item['y']),float(item['size'])
                if math.isfinite(x+y+size) and x*x+y*y<=1.01 and .3<=size<=3:
                    cleaned.append((item['type'],x,y,size))
            templates.append((obj['biome'],tuple(ports),float(obj['center_height']),
                              tuple(float(v) for v in corners),tuple(cleaned),path.stem))
        except (OSError,ValueError,TypeError,KeyError):continue
    return tuple(templates)


SCENARIOS=load_scenarios()


@lru_cache(maxsize=6000)
def scenario_for(q,r):
    if not SCENARIOS:return None
    ports=scenario_ports(q,r)
    cx,cy=scene_world(q,r)
    wet=noise(cx/310+41,cy/310-17)
    biome='rock' if ridge(cx,cy)>.55 else 'forest' if wet>.52 else 'meadow'
    # Only exact six-edge matches are used. No invalid connections.
    options=[t for t in SCENARIOS if t[0]==biome and t[1]==ports]
    if not options:return None
    return options[min(len(options)-1,int(hsh(q+19,r-7)*len(options)))]


def scene_height_offset(x,y):
    if not SCENARIOS:return 0.0
    q,r=scene_axial(x,y)
    template=scenario_for(q,r)
    if template is None:return 0.0
    cx,cy=scene_world(q,r)
    dx,dy=(x-cx)/SCENE_R,(y-cy)/SCENE_R
    radius=math.hypot(dx,dy)
    # Local editor heights blend to zero at the hex edge, so neighbors
    # share the original heightfield exactly and no cracks appear.
    if radius>=.85:return 0.0
    theta=math.atan2(dy,dx)%(math.tau)
    sector=int(theta/(math.pi/3))%6
    fraction=(theta/(math.pi/3))-sector
    corner=template[3][sector]*(1-fraction)+template[3][(sector+1)%6]*fraction
    local=template[2]*(1-radius)+corner*radius
    fade=1.0 if radius<=.55 else 1.0-((radius-.55)/.30)
    return local*fade


@lru_cache(maxsize=10000)
def hex_connection_segments(q,r):
    """Cached gently curved center-to-edge polylines.

    Endpoints are the same canonical shared edge midpoints on both sides.
    The sine-squared offset vanishes with zero derivative at both ends.
    """
    cx,cy=scene_world(q,r)
    ports=hex_debug_ports(q,r) if 'hex_debug_ports' in globals() else scenario_ports(q,r)
    segments=[]
    for d,port in enumerate(ports):
        if port not in ('road','river'):continue
        dq,dr=HEX_DIRS[d]
        nx,ny=scene_world(q+dq,r+dr)
        ex,ey=(cx+nx)*.5,(cy+ny)*.5
        vx,vy=ex-cx,ey-cy
        length=math.hypot(vx,vy)
        if length<1e-6:continue
        side=1 if hsh(q*23+d*17,r*31-d*13)>.5 else -1
        bend=side*(7.0 if port=='river' else 4.0)
        points=[]
        for k in range(7):
            t=k/6
            offset=bend*math.sin(math.pi*t)**2
            points.append((cx+vx*t-vy/length*offset,
                           cy+vy*t+vx/length*offset))
        for (ax,ay),(bx,by) in zip(points,points[1:]):
            dx,dy=bx-ax,by-ay
            segments.append((port,ax,ay,dx,dy,1./max(1e-9,dx*dx+dy*dy)))
    return tuple(segments)


@lru_cache(maxsize=50000)
def connection_distance(x,y,kind):
    q,r=scene_axial(x,y)
    best=1e9
    for sq,sr in ((q,r),)+tuple((q+dq,r+dr) for dq,dr in HEX_DIRS):
        for port,ax,ay,dx,dy,inv in hex_connection_segments(sq,sr):
            if port!=kind:continue
            t=max(0.,min(1.,((x-ax)*dx+(y-ay)*dy)*inv))
            px=x-ax-t*dx;py=y-ay-t*dy
            best=min(best,px*px+py*py)
    return math.sqrt(best) if best<1e9 else 1e6


def is_ford(x,y):
    """Simple shallow crossing where road and river corridors overlap."""
    return (connection_distance(x,y,'road')<8.0 and
            connection_distance(x,y,'river')<10.0)


def lake_center(x):
    return (x+40,290+25*math.sin(x/240))


def water_kind(x,y):
    river=connection_distance(x,y,'river')<8.5
    lx,ly=90.0,290.0
    lake=((x-lx)/90)**2+((y-ly)/54)**2<1
    return 'lake' if lake else 'ford' if river and is_ford(x,y) else 'river' if river else None


@lru_cache(maxsize=150000)
def height(x,y):
    # All features are evaluated in absolute world coordinates, keeping
    # adjacent GPU chunks seamless and A* consistent with rendering.
    base=(noise(x/390+2,y/390-5)-.5)*27
    hills=(noise(x/155+9,y/155-5)-.5)*21
    details=(noise(x/47-3,y/47+7)-.5)*5
    mountains=35*ridge(x,y)
    z=base+hills+details+mountains
    # Gently carve a broad river valley. No discontinuous cliff at the bank.
    dist=connection_distance(x,y,'river')
    valley=clamp((105-dist)/85)
    valley=valley*valley*(3-2*valley)
    z=z*(1-.55*valley)-10*valley
    # Keep the existing winding walking path reasonably accessible.
    path=connection_distance(x,y,'road')
    flatten=clamp((16-path)/12)
    return z*(1-.23*flatten)+scene_height_offset(x,y)


def path_center(x):
    return 28*math.sin(x/130)+15*math.sin(x/49+.4)


@lru_cache(maxsize=150000)
def biome_color(x,y):
    z=height(x,y)
    moisture=noise(x/310+41,y/310-17)*.72+noise(x/125-11,y/125+7)*.28
    slope=math.hypot(height(x+4,y)-height(x-4,y),height(x,y+4)-height(x,y-4))/8
    rocky=clamp((z-11)/24+slope*.85)
    forest=clamp((moisture-.39)*3.0)*(1-rocky*.8)
    grass=(.33,.54,.23)
    woodland=(.20,.39,.17)
    stone=(.48,.49,.47)
    earth=(.51,.40,.27)
    color=[grass[i]*(1-forest*.68)+woodland[i]*forest*.68 for i in range(3)]
    color=[color[i]*(1-rocky)+stone[i]*rocky for i in range(3)]
    # Wet valley banks and a visible blue-green river channel.
    river_dist=connection_distance(x,y,'river')
    wet=clamp((26-river_dist)/18)
    water=clamp((9-river_dist)/3)
    bank=(.32,.41,.28)
    stream=(.13,.34,.40)
    color=[color[i]*(1-wet*.72)+bank[i]*wet*.72 for i in range(3)]
    color=[color[i]*(1-water)+stream[i]*water for i in range(3)]
    if is_ford(x,y):
        ford=(.46,.39,.28)
        color=[color[i]*.25+ford[i]*.75 for i in range(3)]
    road=clamp((9-connection_distance(x,y,'road'))/5)
    color=[color[i]*(1-road)+earth[i]*road for i in range(3)]
    grain=(noise(x/23+4,y/23-9)-.5)*.055
    return tuple(clamp(v+grain) for v in color)


@lru_cache(maxsize=35000)
def object_cell(i,j):
    x=(i+.18+hsh(i+101,j+19)*.64)*23
    y=(j+.18+hsh(i-71,j+91)*.64)*23
    if (x*x+y*y<900 or connection_distance(x,y,'road')<10 or
        connection_distance(x,y,'river')<15 or water_kind(x,y) in ('river','lake')):return None
    z=height(x,y)
    wet=noise(x/310+41,y/310-17)
    slope=math.hypot(height(x+3,y)-height(x-3,y),height(x,y+3)-height(x,y-3))/6
    rocky=clamp((z-11)/24+slope*.85)
    forest=clamp((wet-.40)*3.1)*(1-rocky*.85)
    chance=hsh(i*7+19,j*11-23)
    tree=(.08+.76*forest*(1-rocky))*.75
    rock=.06+.64*rocky
    bush=.05+.12*(1-rocky)*(1-forest)
    kind='tree' if chance<tree else 'rock' if chance<tree+rock else 'bush' if chance<tree+rock+bush else None
    if kind is None:return None
    size=.8+hsh(i+41,j-61)*.55
    radius={'tree':3.5,'rock':4.3,'bush':2.9}[kind]*size
    return kind,x,y,radius,size

def nearby(x,y,reach=8):
    for i in range(math.floor((x-reach)/23),math.floor((x+reach)/23)+1):
        for j in range(math.floor((y-reach)/23),math.floor((y+reach)/23)+1):
            obj=object_cell(i,j)
            if obj:yield obj

def walkable(x,y):
    if any((x-ox)**2+(y-oy)**2<(r+2.5)**2 for _,ox,oy,r,_ in nearby(x,y)):
        return False
    return math.hypot(height(x+2,y)-height(x-2,y),height(x,y+2)-height(x,y-2))/4<=.8

def segment_ok(a,b):
    length=math.dist(a,b)
    n=max(1,math.ceil(length/2))
    prev=a
    for k in range(1,n+1):
        t=k/n;p=(a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t)
        if not walkable(*p) or abs(height(*p)-height(*prev))>math.dist(prev,p)*.8:return False
        prev=p
    return True


def closest_nav_points(point, grid=6., reach=24., count=12):
    """Find reachable grid anchors near an arbitrary non-grid world point."""
    i0=round(point[0]/grid);j0=round(point[1]/grid)
    radius=math.ceil(reach/grid)
    result=[]
    for i in range(i0-radius,i0+radius+1):
        for j in range(j0-radius,j0+radius+1):
            xy=(i*grid,j*grid)
            d=math.dist(point,xy)
            if d<=reach and walkable(*xy) and segment_ok(point,xy):
                result.append((d,(i,j)))
    result.sort(key=lambda item:item[0])
    return [node for _,node in result[:count]]


def route_diagnostic(start,goal,grid=6.,limit=15000,stats=None):
    """A* with valid start/goal connectors and optional finer grid retry."""
    if not walkable(*start):return [],'Startposition blockiert'
    if not walkable(*goal):return [],'Zielposition blockiert'
    if math.dist(start,goal)<1.0:return [goal],'Ziel erreicht'
    if segment_ok(start,goal):return [goal],'Direkter Weg'
    starts=closest_nav_points(start,grid,reach=max(18,grid*3),count=16)
    goals=closest_nav_points(goal,grid,reach=max(24,grid*4),count=24)
    if not starts:return [],'Kein begehbarer Rasteranschluss am Start'
    if not goals:return [],'Kein begehbarer Rasteranschluss am Ziel'
    goalset=set(goals)
    heap=[];cost={};parent={};closed=set();seq=0
    for node in starts:
        d=math.dist(start,(node[0]*grid,node[1]*grid))
        cost[node]=d
        heuristic=min(math.dist((node[0]*grid,node[1]*grid),(g[0]*grid,g[1]*grid)) for g in goals)
        heapq.heappush(heap,(d+heuristic,seq,node));seq+=1
    reached=None
    while heap and len(closed)<limit:
        _,_,u=heapq.heappop(heap)
        if u in closed:continue
        closed.add(u)
        if stats is not None:stats['expanded']+=1
        if u in goalset:
            reached=u;break
        a=(u[0]*grid,u[1]*grid)
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                if not (dx or dy):continue
                v=(u[0]+dx,u[1]+dy)
                if v in closed:continue
                b=(v[0]*grid,v[1]*grid)
                if not segment_ok(a,b):continue
                if dx and dy and (not segment_ok(a,(b[0],a[1])) or not segment_ok(a,(a[0],b[1]))):continue
                d=math.dist(a,b)+max(0,height(*b)-height(*a))*1.5
                nc=cost[u]+d
                if nc<cost.get(v,float('inf')):
                    cost[v]=nc;parent[v]=u
                    heuristic=min(math.dist(b,(g[0]*grid,g[1]*grid)) for g in goals)
                    heapq.heappush(heap,(nc+heuristic,seq,v));seq+=1
    if reached is None:
        return [],('Suchlimit erreicht' if len(closed)>=limit else 'Keine Verbindung im Navigationsraster')
    nodes=[reached]
    while nodes[-1] in parent:nodes.append(parent[nodes[-1]])
    nodes.reverse()
    points=[start]+[(i*grid,j*grid) for i,j in nodes]+[goal]
    # Greedy line-of-sight smoothing with a bounded lookahead to avoid
    # quadratic work on very long routes.
    smooth_started=time.perf_counter()
    output=[points[0]];i=0
    while i<len(points)-1:
        j=min(len(points)-1,i+45)
        while j>i+1 and not segment_ok(points[i],points[j]):j-=1
        if not segment_ok(points[i],points[j]):return [],'Routenglättung blockiert'
        output.append(points[j]);i=j
    return output[1:],'Route gefunden'


def route(start,goal,limit=15000):
    """Compatibility wrapper for the previous route interface."""
    result,_=route_diagnostic(start,goal,6.,limit)
    if not result:
        result,_=route_diagnostic(start,goal,3.,limit*2)
    return result


def hex_distance(a,b):
    dq=a[0]-b[0];dr=a[1]-b[1]
    return (abs(dq)+abs(dr)+abs(dq+dr))//2


def coarse_hex_route(start,goal,max_hexes=450):
    """Fast top-level A* over hex centers; edges are shared and deterministic.

    Wild transitions remain possible. Roads are preferred and rivers penalized,
    but actual fine navigation validates all movement.
    """
    source=scene_axial(*start);target=scene_axial(*goal)
    if source==target:return [source]
    heap=[(hex_distance(source,target),0,source)]
    best={source:0.};parent={};closed=set();seq=0
    while heap and len(closed)<max_hexes:
        _,_,node=heapq.heappop(heap)
        if node in closed:continue
        closed.add(node)
        if node==target:
            path=[node]
            while node in parent:node=parent[node];path.append(node)
            return list(reversed(path))
        ports=hex_debug_ports(*node)
        for d,(dq,dr) in enumerate(HEX_DIRS):
            nxt=(node[0]+dq,node[1]+dr)
            if nxt in closed:continue
            kind=ports[d]
            step=1.0 if kind=='road' else 1.25 if kind=='wild' else 1.55 if kind=='river' else 2.5
            new_cost=best[node]+step
            if new_cost<best.get(nxt,float('inf')):
                best[nxt]=new_cost;parent[nxt]=node;seq+=1
                heapq.heappush(heap,(new_cost+hex_distance(nxt,target),seq,nxt))
    return []


def corridor_hexes(path,padding):
    allowed=set(path)
    frontier=set(path)
    for _ in range(padding):
        new={(q+dq,r+dr) for q,r in frontier for dq,dr in HEX_DIRS}
        new-=allowed
        allowed.update(new);frontier=new
    return allowed


def optimized_route_diagnostic(start,goal,grid=6.,limit=15000,stats=None,allowed_hexes=None):
    """A* with local terrain/edge caches and admissible goal heuristic.

    The collision and slope rules remain the same as the previous version.
    """
    if stats is None:stats={'expanded':0}
    walk_cache={}
    height_cache={}
    edge_cache={}
    object_cache={}

    def hz(x,y):
        p=(x,y)
        if p not in height_cache:height_cache[p]=height(x,y)
        return height_cache[p]

    def cell_object(i,j):
        p=(i,j)
        if p not in object_cache:object_cache[p]=object_cell(i,j)
        return object_cache[p]

    hex_cache={}
    def within_corridor(p):
        if allowed_hexes is None:return True
        if p not in hex_cache:hex_cache[p]=scene_axial(*p) in allowed_hexes
        return hex_cache[p]

    def can_walk(p):
        if p in walk_cache:return walk_cache[p]
        if not within_corridor(p):
            walk_cache[p]=False
            return False
        x,y=p
        # Same nearby() candidate cell coverage as the original walkable().
        for i in range(math.floor((x-8)/23),math.floor((x+8)/23)+1):
            for j in range(math.floor((y-8)/23),math.floor((y+8)/23)+1):
                obj=cell_object(i,j)
                if obj is not None:
                    _,ox,oy,r,_=obj
                    if (x-ox)**2+(y-oy)**2<(r+2.5)**2:
                        walk_cache[p]=False
                        return False
        slope=math.hypot(hz(x+2,y)-hz(x-2,y),hz(x,y+2)-hz(x,y-2))/4
        ok=slope<=.8
        walk_cache[p]=ok
        return ok

    def edge(a,b):
        key=(a,b) if a<=b else (b,a)
        if key in edge_cache:return edge_cache[key]
        length=math.dist(a,b)
        count=max(1,math.ceil(length/2))
        prev=a
        ok=True
        for k in range(1,count+1):
            t=k/count
            p=(a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t)
            if not can_walk(p) or abs(hz(*p)-hz(*prev))>math.dist(prev,p)*.8:
                ok=False;break
            prev=p
        edge_cache[key]=ok
        return ok

    if not can_walk(start):return [],'Startposition blockiert'
    if not can_walk(goal):return [],'Zielposition blockiert'
    if math.dist(start,goal)<1:return [goal],'Ziel erreicht'
    if edge(start,goal):return [goal],'Direkter Weg'

    def connectors(point,reach,count):
        i0=round(point[0]/grid);j0=round(point[1]/grid)
        rad=math.ceil(reach/grid);result=[]
        for i in range(i0-rad,i0+rad+1):
            for j in range(j0-rad,j0+rad+1):
                p=(i*grid,j*grid);d=math.dist(point,p)
                if d<=reach and can_walk(p) and edge(point,p):result.append((d,(i,j)))
        result.sort(key=lambda x:x[0])
        return [n for _,n in result[:count]]

    starts=connectors(start,max(18,grid*3),16)
    goals=connectors(goal,max(24,grid*4),24)
    if not starts:return [],'Kein begehbarer Rasteranschluss am Start'
    if not goals:return [],'Kein begehbarer Rasteranschluss am Ziel'
    goalset=set(goals)
    # Minimum distance to goal anchors, cached per node. Unlike the old
    # algorithm this is computed once per node, not for every edge relaxation.
    heur_cache={}
    goalpoints=[(i*grid,j*grid) for i,j in goals]
    def heuristic(node):
        if node not in heur_cache:
            x,y=node[0]*grid,node[1]*grid
            heur_cache[node]=min(math.hypot(x-gx,y-gy) for gx,gy in goalpoints)
        return heur_cache[node]

    heap=[];cost={};parent={};closed=set();seq=0
    for node in starts:
        d=math.dist(start,(node[0]*grid,node[1]*grid))
        cost[node]=d
        heapq.heappush(heap,(d+heuristic(node),seq,node));seq+=1
    reached=None
    directions=((-1,0),(0,-1),(0,1),(1,0),(-1,-1),(-1,1),(1,-1),(1,1))
    while heap and len(closed)<limit:
        _,_,u=heapq.heappop(heap)
        if u in closed:continue
        closed.add(u);stats['expanded']+=1
        if u in goalset:reached=u;break
        a=(u[0]*grid,u[1]*grid)
        for dx,dy in directions:
            v=(u[0]+dx,u[1]+dy)
            if v in closed:continue
            b=(v[0]*grid,v[1]*grid)
            if not edge(a,b):continue
            if dx and dy and (not edge(a,(b[0],a[1])) or not edge(a,(a[0],b[1]))):continue
            nc=cost[u]+math.hypot(dx,dy)*grid+max(0,hz(*b)-hz(*a))*1.5
            if nc<cost.get(v,float('inf')):
                cost[v]=nc;parent[v]=u
                heapq.heappush(heap,(nc+heuristic(v),seq,v));seq+=1
    if reached is None:
        return [],'Suchlimit erreicht' if len(closed)>=limit else 'Keine Verbindung im Navigationsraster'
    nodes=[reached]
    while nodes[-1] in parent:nodes.append(parent[nodes[-1]])
    nodes.reverse()
    points=[start]+[(i*grid,j*grid) for i,j in nodes]+[goal]
    smooth_started=time.perf_counter()
    output=[points[0]];i=0
    while i<len(points)-1:
        # Bounded smoothing: avoid many long, expensive terrain ray tests.
        j=min(len(points)-1,i+12)
        while j>i+1 and not edge(points[i],points[j]):j-=1
        if not edge(points[i],points[j]):return [],'Routenglättung blockiert'
        output.append(points[j]);i=j
    stats['smooth_ms']=stats.get('smooth_ms',0.0)+(time.perf_counter()-smooth_started)*1000
    return output[1:],'Route gefunden'


# Worker-local segment cache. Each ProcessPool worker keeps it across requests.
_SEGMENT_CACHE={}
_SEGMENT_CACHE_MAX=128


def navigation_job(payload):
    """Plan one short segment; return its continuation waypoints to the game.

    The main process may start walking immediately after segment 1.
    No GPU or Pyglet operations occur in this worker.
    """
    request_id,start,goal,remaining=payload
    began=time.perf_counter()
    stats={'expanded':0}
    hex_ms=local_ms=smooth_ms=0.0
    if remaining is None:
        t=time.perf_counter()
        coarse=coarse_hex_route(start,goal)
        hex_ms=(time.perf_counter()-t)*1000
        # Coarse hexes are guidance, never assumed collision-free.
        # Use intermediate centers roughly one hex apart.
        waypoints=[scene_world(*h) for h in coarse[1:-1]] if coarse else []
        remaining=waypoints+[goal]
    if not remaining:remaining=[goal]
    # Skip nearby coarse centers if a straight, collision-free shortcut exists.
    target=remaining[0]
    if len(remaining)>1 and math.dist(start,target)<25:
        target=remaining[1]
        remaining=remaining[1:]
    # Avoid A* if the segment itself is traversable.
    t=time.perf_counter()
    if segment_ok(start,target):
        path=[target];reason='Direkter Abschnitt'
    else:
        cache_key=(start,target)
        cached=_SEGMENT_CACHE.get(cache_key)
        if cached is not None and segment_ok(start,cached[0]):
            path=list(cached);reason='Abschnitt aus Cache'
        else:
            path,reason=optimized_route_diagnostic(start,target,6.,6500,stats)
            if not path and reason not in ('Startposition blockiert','Zielposition blockiert'):
                path,reason=optimized_route_diagnostic(start,target,3.,12000,stats)
            if path:
                if len(_SEGMENT_CACHE)>=_SEGMENT_CACHE_MAX:_SEGMENT_CACHE.pop(next(iter(_SEGMENT_CACHE)))
                _SEGMENT_CACHE[cache_key]=tuple(path)
    local_ms=(time.perf_counter()-t)*1000
    if not path and len(remaining)>1:
        # Hex center may be blocked: try next guidance point directly.
        target=remaining[1]
        remaining=remaining[1:]
        t=time.perf_counter()
        path,reason=optimized_route_diagnostic(start,target,6.,10000,stats)
        local_ms+=(time.perf_counter()-t)*1000
    if not path and target!=goal:
        # Last resort: preserve old reliable full search to final goal.
        t=time.perf_counter()
        path,reason=optimized_route_diagnostic(start,goal,6.,15000,stats)
        if not path and reason not in ('Startposition blockiert','Zielposition blockiert'):
            path,reason=optimized_route_diagnostic(start,goal,3.,30000,stats)
        local_ms+=(time.perf_counter()-t)*1000
        remaining=[]
    elif path:
        remaining=remaining[1:]
    smooth_ms=stats.get('smooth_ms',0.0)
    local_ms=max(0.0,local_ms-smooth_ms)
    total=(time.perf_counter()-began)*1000
    return (request_id,start,goal,path,reason,total,stats['expanded'],
            remaining,hex_ms,local_ms,smooth_ms)


def ortho(l,r,b,t,n,f):
    a=np.eye(4,dtype=np.float32)
    a[0,0]=2/(r-l);a[1,1]=2/(t-b);a[2,2]=-2/(f-n)
    a[0,3]=-(r+l)/(r-l);a[1,3]=-(t+b)/(t-b);a[2,3]=-(f+n)/(f-n)
    return a

def look_at(eye,target,up):
    f=target-eye;f=f/np.linalg.norm(f)
    side=np.cross(f,up);side=side/np.linalg.norm(side)
    u=np.cross(side,f)
    out=np.eye(4,dtype=np.float32)
    out[0,:3]=side;out[1,:3]=u;out[2,:3]=-f
    out[:3,3]=-out[:3,:3]@eye
    return out

VERT='''#version 330
in vec3 in_pos;
in vec3 in_color;
uniform mat4 mvp;
uniform float sprite_yaw;
out vec3 color;
out vec3 worldpos;
void main(){
 vec3 p=in_pos;
 if(in_color.r < -0.5){
   float m=floor(-in_color.r);
   float scale=fract(-in_color.r)*8.0;
   float width=(m<2.5 ? 78.0 : (m<3.5 ? 38.0 : 17.0))*scale;
   vec2 right=vec2(-sin(sprite_yaw),cos(sprite_yaw));
   // Character UVs are atlas coordinates; geometry must use local quad coordinates.
   float local_u = in_color.g;
   if(m >= 4.5){
       int corner = gl_VertexID % 6;
       local_u = (corner == 1 || corner == 2 || corner == 4) ? 1.0 : 0.0;
       width = 17.0 * scale;
   }
   p.xy+=right*(local_u-0.5)*width;
 }
 gl_Position=mvp*vec4(p,1.0);color=in_color;worldpos=p;
}
'''
FRAG='''#version 330
in vec3 color;
in vec3 worldpos;
out vec4 frag;
uniform float daylight;
uniform float day_brightness;
uniform float night_brightness;
uniform vec3 sun_direction;
uniform float world_seconds;
uniform vec2 player_light_pos;
uniform vec2 player_light_dir;
uniform float player_light_range;
uniform float player_light_cos_half;
uniform int use_terrain_tiles;
uniform sampler2D tile_grass;
uniform sampler2D tile_dirt;
uniform sampler2D tile_stone;
uniform sampler2D tile_shore;
uniform sampler2D tile_riverbed;
uniform sampler2D sprite_pine;
uniform sampler2D sprite_oak;
uniform sampler2D sprite_rock;
uniform sampler2D sprite_bush;
uniform sampler2D sprite_hero;

void main(){
 float brightness_mix=smoothstep(0.08,0.52,daylight);
 float brightness_scale=mix(0.25+1.5*night_brightness,0.25+1.5*day_brightness,brightness_mix);
 if(color.r < -0.5){
     vec2 uv=vec2(color.g,color.b);
     float m=floor(-color.r);
     vec4 texel=m>=4.5 ? texture(sprite_hero,uv) :
                 m<1.5 ? texture(sprite_pine,uv) :
                 m<2.5 ? texture(sprite_oak,uv) :
                 m<3.5 ? texture(sprite_rock,uv) : texture(sprite_bush,uv);
     if(texel.a < 0.45) discard;
     // Opaque cutout: prevent partially transparent armor and clothing.
     frag=vec4(clamp(texel.rgb*(0.40+0.60*daylight)*brightness_scale,0.0,1.0),1.0);
     return;
 }
 vec3 dx=dFdx(worldpos), dy=dFdy(worldpos);
 vec3 normal=normalize(cross(dx,dy));
 if(normal.z<0.0) normal=-normal;
 vec3 sun=normalize(sun_direction);
 float diffuse=max(dot(normal,sun),0.0);
 float light=(0.24+0.36*daylight)+(0.10+0.30*daylight)*diffuse;
 // Blue-biased water colors are treated as a reflective material.
 float water=step(color.r+0.11,color.b)*step(color.g+0.03,color.b);
 float ripples=0.5+0.5*sin(worldpos.x*0.28+worldpos.y*0.19+world_seconds*1.6);
 float watergrain=texture(tile_shore,worldpos.xy/35.0+vec2(world_seconds*.003,-world_seconds*.002)).r;
 ripples=clamp(ripples*.58+watergrain*.42,0.0,1.0);
 float specular=pow(max(dot(reflect(-sun,normal),normalize(vec3(0.2,-0.4,1.0))),0.0),18.0);
 // Shallow clear-water material: the riverbed is visible through the surface.
 // No extra geometry or alpha sorting: bed and water are composed in one GPU pass.
 if(water>0.5 && use_terrain_tiles==1){
     // Direction comes from the closest river-centerline segment (per chunk mesh).
     vec2 flow=vec2((color.r-.17)/.07,(color.g-.32)/.07);
     flow=length(flow)>0.05 ? normalize(flow) : vec2(1.0,0.0);
     vec2 across=vec2(-flow.y,flow.x);
     float alongCoord=dot(worldpos.xy,flow);
     float crossCoord=dot(worldpos.xy,across);
     // Align pebble patterns and the riverbed's fine structure with the banks.
     vec2 bedUV=vec2(alongCoord,crossCoord)/8.0;
     vec3 gravel=texture(tile_riverbed,bedUV).rgb;
     vec3 sand=texture(tile_shore,vec2(alongCoord,crossCoord)/13.0).rgb;
     float pebble=texture(tile_riverbed,vec2(alongCoord,crossCoord)/3.7).r;
     vec3 bed=mix(sand,gravel,clamp(0.22+0.57*pebble,0.0,1.0));
     bed*=vec3(0.93,0.94,0.87);
     // Animate waves downstream along the local river tangent, not world X.
     float waveA=sin(alongCoord*.31+crossCoord*.08-world_seconds*.85);
     float waveB=sin(alongCoord*.47-crossCoord*.11-world_seconds*.58);
     float wave=waveA*.5+waveB*.5;
     vec3 clearWater=vec3(0.12,0.27,0.23);
     float tint=0.14+0.045*wave;
     vec3 bedThroughWater=mix(bed,clearWater,tint);
     float sparkle=pow(max(0.0,0.5+0.5*wave),18.0)*0.055*daylight;
     vec3 finalWater=bedThroughWater*(0.32+0.68*daylight)+vec3(sparkle);
     frag=vec4(clamp(finalWater*brightness_scale,0.0,1.0),1.0);
     return;
 }
 // World-space UVs preserve seamless continuity across streamed chunks.
 vec3 surface=color;
 if(use_terrain_tiles==1 && water<0.5 && normal.z>0.68){
     vec2 uv=worldpos.xy/22.0;
     vec3 grass=texture(tile_grass,uv).rgb;
     vec3 dirt=texture(tile_dirt,uv).rgb;
     vec3 stone=texture(tile_stone,uv).rgb;
     vec3 shore=texture(tile_shore,uv).rgb;
     float rock=smoothstep(0.37,0.52,color.r)*smoothstep(0.38,0.49,color.g);
     float road=smoothstep(0.43,0.51,color.r)*(1.0-smoothstep(0.43,0.53,color.g));
     float bank=smoothstep(0.28,0.38,color.r)*(1.0-smoothstep(0.43,0.51,color.g))*(1.0-road);
     surface=mix(grass,shore,clamp(bank*0.65,0.0,1.0));
     surface=mix(surface,dirt,clamp(road,0.0,1.0));
     surface=mix(surface,stone,clamp(rock,0.0,1.0));
     // Keep terrain variation from the original biome system.
     surface*=clamp(vec3(0.82)+color*0.36,0.72,1.14);
 }
 vec3 lit=surface*light;
 lit+=water*(vec3(0.015,0.045,0.065)*ripples+vec3(0.14,0.16,0.14)*specular*daylight);
 // Gentle directional ambient color shift for more depth at dusk.
 lit*=mix(vec3(0.77,0.85,1.06),vec3(1.0,0.98,0.94),daylight);
 // Soft night visibility cone around the player. Daylight suppresses it.
 vec2 to_frag=worldpos.xy-player_light_pos;
 float dist=length(to_frag);
 vec2 ray=to_frag/max(dist,0.001);
 float angular=dot(ray,normalize(player_light_dir));
 float cone=smoothstep(player_light_cos_half-0.12,player_light_cos_half+0.08,angular);
 float falloff=1.0-smoothstep(player_light_range*0.72,player_light_range,dist);
 float near_player=1.0-smoothstep(0.0,12.0,dist);
 float night=1.0-smoothstep(0.08,0.52,daylight);
 float visibility=night*max(cone,near_player)*falloff;
 lit+=color*visibility*0.42;
 frag=vec4(clamp(lit*brightness_scale,0.0,1.0),1.0);
}
'''

def build_chunk_data(coord):
    cx,cy=coord
    vertices=[]
    def emit(x,y):
        z=height(x,y);c=biome_color(x,y)
        vertices.extend((x,y,z,float(c[0]),float(c[1]),float(c[2])))
    for i in range(CHUNK//STEP):
        for j in range(CHUNK//STEP):
            x=cx*CHUNK+i*STEP;y=cy*CHUNK+j*STEP
            emit(x,y);emit(x+STEP,y);emit(x+STEP,y+STEP)
            emit(x,y);emit(x+STEP,y+STEP);emit(x,y+STEP)
    # Sprite billboards: retain original object positions and collision logic.
    # Negative material IDs in color.r, UV coordinates in color.g/b.
    def sprite(x,y,z,kind,size,variant=0):
        # A single quad: shader rotates it towards the camera every frame.
        # Encode sprite scale in the fractional material ID; no extra VBO attributes.
        material={'tree':1 if variant==0 else 2,'rock':3,'bush':4}[kind]
        scale=max(.1,min(3.9,size))
        marker=-(material+scale/8.0)
        # Consistent visual scale: player height 29 world units = 2 m.
        # Tree mean 10 m = 145 units. Other objects scale proportionally.
        # Deterministic size variation is retained, without changing collision sizes.
        height={'tree':145.,'rock':29.,'bush':14.5}[kind]*scale
        # Ground shadow is geometry, independent of camera rotation.
        shadow_r={'tree':5.,'rock':4.,'bush':3.}[kind]*scale
        for k in range(8):
            a=k*math.tau/8;b=(k+1)*math.tau/8
            tri((x,y,z+.06),(x+shadow_r*math.cos(a),y+shadow_r*math.sin(a),z+.06),
                (x+shadow_r*math.cos(b),y+shadow_r*math.sin(b),z+.06),(.095,.105,.075))
        for u,v in ((0.,0.),(1.,0.),(1.,1.),(0.,0.),(1.,1.),(0.,1.)):
            vertices.extend((x,y,z+v*height,marker,u,v))
    # Low-poly tree / rock / shrub meshes share the terrain vertex format.
    def tri(a,b,c,color):
        for xx,yy,zz in (a,b,c):
            vertices.extend((xx,yy,zz,*color))
    def ring(x,y,z,r,top,color,sides=8):
        for k in range(sides):
            a=k*math.tau/sides;b=(k+1)*math.tau/sides
            tri((x+r*math.cos(a),y+r*math.sin(a),z),
                (x+r*math.cos(b),y+r*math.sin(b),z),(x,y,top),color)

    def roof_hut(x,y,z,scale=1.0):
        # Watertight pitched roof: two rectangular slopes and closed gables.
        w=9*scale;d=7*scale;h=12*scale;rise=7*scale
        wall=(.44,.30,.18);roof=(.30,.20,.15)
        for a,b in (((-w,-d),(w,-d)),((w,-d),(w,d)),((w,d),(-w,d)),((-w,d),(-w,-d))):
            p1=(x+a[0],y+a[1],z);p2=(x+b[0],y+b[1],z)
            p3=(p2[0],p2[1],z+h);p4=(p1[0],p1[1],z+h)
            tri(p1,p2,p3,wall);tri(p1,p3,p4,wall)
        # Ridge is parallel to X, not a single central apex.
        for side in (-1,1):
            e1=(x-w-1*scale,y+side*(d+1*scale),z+h)
            e2=(x+w+1*scale,y+side*(d+1*scale),z+h)
            r1=(x-w-1*scale,y,z+h+rise)
            r2=(x+w+1*scale,y,z+h+rise)
            tri(e1,e2,r2,roof);tri(e1,r2,r1,roof)
        for side in (-1,1):
            xx=x+side*w
            tri((xx,y-d,z+h),(xx,y+d,z+h),(xx,y,z+h+rise),wall)
        ring(x+w*.4,y,z+h+4*scale,1.3*scale,z+h+10*scale,(.37,.36,.35),4)

    for i in range(math.floor(cx*CHUNK/23)-1,math.ceil((cx+1)*CHUNK/23)+1):
        for j in range(math.floor(cy*CHUNK/23)-1,math.ceil((cy+1)*CHUNK/23)+1):
            obj=object_cell(i,j)
            if obj is None:continue
            kind,x,y,radius,size=obj
            if not (cx*CHUNK<=x<(cx+1)*CHUNK and cy*CHUNK<=y<(cy+1)*CHUNK):continue
            z=height(x,y)
            sprite(x,y,z,kind,size,1 if kind=='tree' and hsh(i*13+7,j*17-3)>=.56 else 0)
    # Sparse low-cost grass tufts, deterministic and no collisions.
    for i in range(math.floor(cx*CHUNK/17),math.ceil((cx+1)*CHUNK/17)):
        for j in range(math.floor(cy*CHUNK/17),math.ceil((cy+1)*CHUNK/17)):
            if hsh(i*13+8,j*19-4)>.23:continue
            gx=(i+.5)*17;gy=(j+.5)*17
            if not (cx*CHUNK<=gx<(cx+1)*CHUNK and cy*CHUNK<=gy<(cy+1)*CHUNK):continue
            if water_kind(gx,gy) or connection_distance(gx,gy,'road')<8:continue
            gz=height(gx,gy)
            tri((gx-1,gy,gz),(gx+1,gy,gz),(gx,gy,gz+3),(.27,.48,.18))
    # Clipped shoreline geometry, not square-cell water tiles.
    # Each small triangle is clipped against the smooth distance field.
    water_step=3
    def water_level(px,py):
        if is_ford(px,py):return -1.0
        lake=((px-90.)/90.)**2+((py-290.)/54.)**2
        river=(8.5-connection_distance(px,py,'river'))/8.5
        return max(1.-lake,river)

    water_level=lru_cache(maxsize=2048)(water_level)

    def clipped_triangle(triangle):
        # Sutherland-Hodgman clipping to positive water scalar field.
        output=[]
        for a,b in zip(triangle,triangle[1:]+triangle[:1]):
            va=water_level(*a);vb=water_level(*b)
            if va>=0:output.append(a)
            if (va>=0)!=(vb>=0):
                t=va/(va-vb)
                output.append((a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t))
        return output

    def river_flow_at(px,py):
        # Use exactly the same curved hex connections as connection_distance().
        q,r=scene_axial(px,py)
        best=1e30
        direction=(1.0,0.0)
        for sq,sr in ((q,r),)+tuple((q+dq,r+dr) for dq,dr in HEX_DIRS):
            for port,ax,ay,dx,dy,inv in hex_connection_segments(sq,sr):
                if port!='river':continue
                t=max(0.,min(1.,((px-ax)*dx+(py-ay)*dy)*inv))
                ex=px-ax-t*dx;ey=py-ay-t*dy
                dist=ex*ex+ey*ey
                if dist<best:
                    best=dist
                    length=math.hypot(dx,dy)
                    if length>1e-6:
                        fx,fy=dx/length,dy/length
                        # Stable sign across opposite-oriented segments.
                        if fx<-.15 or (abs(fx)<=.15 and fy<0):fx,fy=-fx,-fy
                        direction=(fx,fy)
        return direction

    for i in range(CHUNK//water_step):
        for j in range(CHUNK//water_step):
            x=cx*CHUNK+i*water_step;y=cy*CHUNK+j*water_step
            a=(x,y);b=(x+water_step,y);c=(x+water_step,y+water_step);d=(x,y+water_step)
            for triangle in ((a,b,c),(a,c,d)):
                poly=clipped_triangle(list(triangle))
                if len(poly)<3:continue
                points=[(px,py,height(px,py)+.70) for px,py in poly]
                # Encode local river tangent in the water material's RGB vertex data.
                # B remains high to preserve the existing water-material detection.
                midx=sum(p[0] for p in poly)/len(poly)
                midy=sum(p[1] for p in poly)/len(poly)
                if connection_distance(midx,midy,'river')<8.5:
                    fx,fy=river_flow_at(midx,midy)
                else:
                    fx,fy=1.0,0.0
                color=(.17+.07*fx,.32+.07*fy,.55)
                for k in range(1,len(points)-1):
                    tri(points[0],points[k],points[k+1],color)

    # Shallow fords use narrow gravel strips clipped to the road/river overlap.
    # This replaces the previous large rectangular plates.
    for i in range(CHUNK//3):
        for j in range(CHUNK//3):
            x=cx*CHUNK+i*3;y=cy*CHUNK+j*3
            if not is_ford(x+1.5,y+1.5):continue
            # Small irregular stones at the crossing, resting on the terrain.
            px=x+1.5;py=y+1.5;pz=height(px,py)+.78
            tri((px-1.0,py-.65,pz),(px+1.0,py-.5,pz),(px+.3,py+1.0,pz),(.48,.42,.33))
    # Built-in small settlements, plus custom editor scenario props.
    q0,r0=scene_axial(cx*CHUNK+CHUNK/2,cy*CHUNK+CHUNK/2)
    for q in range(q0-2,q0+3):
        for r in range(r0-2,r0+3):
            wx,wy=scene_world(q,r)
            center_in_chunk=(cx*CHUNK<=wx<(cx+1)*CHUNK and cy*CHUNK<=wy<(cy+1)*CHUNK)
            template=scenario_for(q,r)
            # Reproducible small wooden huts in some meadow scenarios.
            hut=center_in_chunk and template is None and hsh(q*37+7,r*41-3)<.10
            if hut and water_kind(wx,wy) not in ('river','lake'):
                roof_hut(wx,wy,height(wx,wy),.85+hsh(q+11,r-7)*.3)
            if template:
                for kind,lx,ly,size in template[4]:
                    ox=wx+lx*SCENE_R;oy=wy+ly*SCENE_R
                    if not (cx*CHUNK<=ox<(cx+1)*CHUNK and cy*CHUNK<=oy<(cy+1)*CHUNK):continue
                    if water_kind(ox,oy) in ('river','lake'):
                        continue
                    z=height(ox,oy)
                    top={'tree':28.,'rock':7.,'bush':6.}[kind]*size
                    radius={'tree':5.,'rock':4.,'bush':3.}[kind]*size
                    color={'tree':(.16,.42,.23),'rock':(.50,.51,.49),'bush':(.31,.55,.27)}[kind]
                    sprite(ox,oy,z,kind,size)
    data=np.asarray(vertices,dtype='f4')
    return coord,data.tobytes(),len(vertices)//6

def build_vision_obstacles(x,y,reach):
    result={};ci=math.floor(x/23);cj=math.floor(y/23)
    cells=math.ceil((reach+8)/23)
    for i in range(ci-cells,ci+cells+1):
        for j in range(cj-cells,cj+cells+1):
            obj=object_cell(i,j)
            if obj is None:continue
            kind,ox,oy,r,size=obj
            if (ox-x)**2+(oy-y)**2>(reach+r+3)**2:continue
            z=height(ox,oy)
            result[(i,j)]=(ox,oy,r*r,z,z+{'tree':34.,'rock':7.,'bush':7.}[kind]*size)
    return result


def vision_ray_distance(px,py,heading,max_distance,eye_height=12.0,step=3.0,obstacles=None):
    sx,sy=px,py
    ex=sx+math.cos(heading)*max_distance;ey=sy+math.sin(heading)*max_distance
    z0=height(sx,sy)+eye_height;z1=height(ex,ey)+2.0
    if obstacles is None:obstacles=build_vision_obstacles(sx,sy,max_distance)
    samples=max(1,math.ceil(max_distance/step))
    for k in range(1,samples+1):
        t=k/samples;x=sx+(ex-sx)*t;y=sy+(ey-sy)*t
        line_z=z0+(z1-z0)*t
        if height(x,y)>line_z:return max_distance*t
        ci=math.floor(x/23);cj=math.floor(y/23)
        for di in (-1,0,1):
            for dj in (-1,0,1):
                obj=obstacles.get((ci+di,cj+dj))
                if obj is None:continue
                ox,oy,r2,bottom,top=obj
                if bottom<line_z<top and (x-ox)**2+(y-oy)**2<=r2:
                    return max_distance*t
    return max_distance


def sound_audibility(listener,source,loudness,hearing_range):
    """Audibility from distance and terrain/prop occlusion, 0..1."""
    distance=math.dist(listener,source)
    effective_range=max(0.0,hearing_range)*max(0.0,loudness)
    if effective_range<=0 or distance>effective_range:return 0.0
    value=max(0.0,1-distance/effective_range)
    # Coarse obstruction test; sound is attenuated, not fully blocked.
    samples=max(1,math.ceil(distance/8))
    z0=height(*listener)+9
    z1=height(*source)+4
    blocked=False
    for k in range(1,samples):
        t=k/samples
        x=listener[0]+(source[0]-listener[0])*t
        y=listener[1]+(source[1]-listener[1])*t
        if height(x,y)>z0+(z1-z0)*t:
            blocked=True;break
    if blocked:value*=.45
    return value


def perception_job(task):
    """CPU-only worker; safe with Windows spawn and no OpenGL access."""
    kind,payload=task
    started=time.perf_counter()
    if kind=='vision':
        x,y,heading,reach,angle,count=payload
        half=math.radians(angle)/2
        obstacles=build_vision_obstacles(x,y,reach)
        rays=[]
        for k in range(count):
            theta=heading-half+2*half*k/max(1,count-1)
            rays.append((theta,vision_ray_distance(x,y,theta,reach,obstacles=obstacles)))
        return ('vision',payload,rays,(time.perf_counter()-started)*1000)
    if kind=='sound':
        listener,source,loudness,reach,ident=payload
        heard=sound_audibility(listener,source,loudness,reach)
        return ('sound',ident,heard,(time.perf_counter()-started)*1000)
    raise ValueError('Unknown perception job')


def object_identity(x,y):
    """Stable ID from the procedural object cell, independent of camera."""
    return (math.floor(x/23),math.floor(y/23))


def sound_identity(kind,x,y):
    """Source identity independent of when or how often it is heard."""
    return (str(kind),round(x/10),round(y/10))


def world_sound_sources(x,y,reach=210):
    """Deterministic environmental sound emitters (no audio playback)."""
    sources=[]
    for i in range(math.floor((x-reach)/120),math.floor((x+reach)/120)+1):
        for j in range(math.floor((y-reach)/120),math.floor((y+reach)/120)+1):
            if hsh(i*31+5,j*47-9)>.32:continue
            sx=(i+.25+hsh(i+9,j-5)*.5)*120
            sy=(j+.25+hsh(i-8,j+7)*.5)*120
            if math.hypot(sx-x,sy-y)>reach:continue
            kind=('Wind','Wasser','Rascheln')[int(hsh(i+2,j+11)*3)]
            sources.append((kind,sx,sy,.75+0.5*hsh(i-5,j+3)))
    return sources


def visible_world_objects(x,y,heading,reach,angle,ray_cache):
    """Return visible objects, including per-object occlusion check."""
    result=[];half=math.radians(angle)/2
    for obj in nearby(x,y,reach):
        kind,ox,oy,r,size=obj
        distance=math.hypot(ox-x,oy-y)
        if distance<.01:continue
        theta=math.atan2(oy-y,ox-x)
        diff=(theta-heading+math.pi)%math.tau-math.pi
        if abs(diff)>half:continue
        if ray_cache:
            # Interpolate a coarse angular mask before exact check.
            closest=min(ray_cache,key=lambda ray:abs((ray[0]-theta+math.pi)%math.tau-math.pi))
            if distance>closest[1]+6:continue
        if vision_ray_distance(x,y,theta,max(1.,distance-2))>=distance-2.1:
            result.append((kind,round(distance,1)))
    return result


def sound_reaction(heard,kind,notice=0.10,turn=0.30,active_priority=-1):
    """Return conscious detection, whether to turn, and event priority."""
    priorities={'Wind':0,'Wasser':1,'Rascheln':3,'Testgeraeusch':3,'Unbekannt':2}
    priority=priorities.get(kind,2)
    conscious=heard>=notice
    should_turn=(conscious and heard>=turn and priority>=2
                 and priority>=active_priority)
    return conscious,should_turn,priority


def debug_window_process(status_q,command_q,settings):
    """Separate Tk process: never touches the GPU or game state directly."""
    import tkinter as tk
    from tkinter import ttk
    root=tk.Tk()
    root.title('DiabloClone | Debug-Monitor 0.9.19.1')
    root.geometry('650x820')
    root.minsize(460,480)
    tabs=ttk.Notebook(root)
    tabs.pack(fill='both',expand=True,padx=10,pady=10)
    labels={}
    for section,fields in {
        'Performance':['FPS','CPU ms','Upload ms','Draw ms'],
        'Streaming':['Chunks','Worker','GPU Queue','Mesh Cache','Cache Treffer'],
        'Navigation':['Position','Ziel','A* Status','NavigationWorker','A* ms','Hex-Planung ms','Lokales A* ms','Glaettung ms','Abschnitte','Untersuchte Knoten','Wegpunkte'],
        'Wahrnehmung':['Sichtweite','Sichtwinkel','Hoerweite','Sichtstrahlen','Freie Sicht','Geraeusch','Lautstaerke','Blickwinkel','Worker Status','Worker ms','Sichtbare Objekte','Geraeuschquelle','Quelle bekannt'],
        'System':['Status','Version','Spielstand','Tageszeit','Szenariovorlagen','Hexagon','Hex-Anschluesse','Kantenfehler','Aktive Wege','Aktive Fluesse','Furt in Naehe']}.items():
        frame=ttk.Frame(tabs,padding=12)
        tabs.add(frame,text=section)
        for row,name in enumerate(fields):
            ttk.Label(frame,text=name+':').grid(row=row,column=0,sticky='w',pady=7)
            label=ttk.Label(frame,text='-',wraplength=290)
            label.grid(row=row,column=1,sticky='w',padx=14)
            labels[name]=label
    # Separate scrollable event log, independent of the 3D viewport.
    log_frame=ttk.Frame(tabs,padding=8)
    tabs.add(log_frame,text='Ereignisse')
    log_frame.rowconfigure(0,weight=1)
    log_frame.columnconfigure(0,weight=1)
    event_text=tk.Text(log_frame,wrap='word',state='disabled',font=('Consolas',10),height=16)
    event_text.grid(row=0,column=0,sticky='nsew')
    scroll=ttk.Scrollbar(log_frame,orient='vertical',command=event_text.yview)
    scroll.grid(row=0,column=1,sticky='ns')
    event_text.configure(yscrollcommand=scroll.set)
    event_rows=[]
    last_seq=0
    def append_events(items):
        nonlocal last_seq
        if not items:return
        event_text.configure(state='normal')
        for entry in items:
            seq=entry.get('seq',0)
            if seq<=last_seq:continue
            last_seq=seq
            line=f"{entry['time']} | {entry['type']:<12} | {entry['text']}"
            event_rows.append(line)
            event_text.insert('end',line+'\n')
        if len(event_rows)>500:
            excess=len(event_rows)-500
            del event_rows[:excess]
            event_text.delete('1.0',f'{excess+1}.0')
        event_text.configure(state='disabled')
        event_text.see('end')
    def save_log():
        from tkinter import filedialog, messagebox
        target=filedialog.asksaveasfilename(defaultextension='.txt',
            filetypes=[('Textdatei','*.txt')],initialfile='DiabloClone_Ereignisse.txt')
        if not target:return
        try:
            Path(target).write_text('\n'.join(event_rows)+'\n',encoding='utf-8')
        except OSError as exc:messagebox.showerror('Speichern fehlgeschlagen',str(exc))
    def clear_log():
        event_rows.clear()
        event_text.configure(state='normal')
        event_text.delete('1.0','end')
        event_text.configure(state='disabled')
        command_q.put(('log_clear',))
    buttons=ttk.Frame(log_frame)
    buttons.grid(row=1,column=0,sticky='w',pady=7)
    ttk.Button(buttons,text='Als TXT speichern',command=save_log).pack(side='left',padx=4)
    ttk.Button(buttons,text='Protokoll leeren',command=clear_log).pack(side='left',padx=4)
    aspect_frame=ttk.LabelFrame(root,text='Fensterformat',padding=8)
    aspect_frame.pack(fill='x',padx=10,pady=3)
    ttk.Label(aspect_frame,text='Seitenverhaeltnis:').pack(side='left',padx=5)
    aspect_var=tk.StringVar(value='21:9')
    aspect_combo=ttk.Combobox(aspect_frame,textvariable=aspect_var,
                             values=('21:9','16:9','3:2','4:3'),state='readonly',width=10)
    aspect_combo.pack(side='left',padx=8)
    def change_aspect(event=None):
        value=aspect_var.get()
        if value in ('21:9','16:9','3:2','4:3'):
            command_q.put(('aspect_ratio',value))
    aspect_combo.bind('<<ComboboxSelected>>',change_aspect)
    lighting_frame=ttk.LabelFrame(root,text='Beleuchtung',padding=8)
    lighting_frame.pack(fill='x',padx=10,pady=3)
    brightness_vars={}
    brightness_scales={}
    brightness_syncing=[False]
    brightness_last_sent={}
    for idx,(label,key) in enumerate((('Taghelligkeit','day_brightness'),
                                      ('Nachthelligkeit','night_brightness'))):
        ttk.Label(lighting_frame,text=label).grid(row=idx,column=0,sticky='w',padx=5)
        var=tk.DoubleVar(value=50.0)
        brightness_vars[key]=var
        value_label=ttk.Label(lighting_frame,text='50 %',width=6)
        value_label.grid(row=idx,column=2,padx=6)
        def on_brightness(value,k=key,v=var,display=value_label):
            number=max(0,min(100,round(float(value))))
            display.configure(text=f'{number} %')
            if brightness_syncing[0]:
                return
            if brightness_last_sent.get(k)==number:
                return
            brightness_last_sent[k]=number
            command_q.put(('brightness',k,number))
        scale=ttk.Scale(lighting_frame,from_=0,to=100,variable=var,
                        command=on_brightness)
        scale.grid(row=idx,column=1,sticky='ew',padx=6,pady=4)
        brightness_scales[key]=(scale,value_label)
    lighting_frame.columnconfigure(1,weight=1)
    options=ttk.Frame(root,padding=10)
    options.pack(fill='x')
    ttk.Label(options,text='Debug-Ansichten (in der Spielwelt)',font=('Arial',11,'bold')).pack(anchor='w')
    flags={}
    choices=[('Chunk-Grenzen','chunks'),('Hex-Kanten / Anschluesse','hex_edges'),('Wireframe','wireframe'),('Kollisionsbereiche','collisions'),
             ('Routing-Spur','route'),('Zielpunkt','target'),('Koordinaten','coords'),
             ('Sichtbereich rot','vision'),('Hoerbereich blau','hearing'),('FPS-Overlay','fps')]
    grid=ttk.Frame(options);grid.pack(fill='x')
    for idx,(text,name) in enumerate(choices):
        var=tk.BooleanVar(value=bool(settings.get(name,False)))
        flags[name]=var
        ttk.Checkbutton(grid,text=text,variable=var,
            command=lambda n=name,v=var:command_q.put(('flag',n,bool(v.get())))).grid(
                row=idx//3,column=idx%3,sticky='w',padx=5,pady=4)
    actions=ttk.Frame(options);actions.pack(fill='x',pady=8)
    for text,action in [('Kamera reset','reset_camera'),('Sichtweite +','vision_more'),
                        ('Sichtweite -','vision_less'),('Sichtwinkel +','angle_more'),
                        ('Sichtwinkel -','angle_less'),('Hoerweite +','hearing_more'),
                        ('Hoerweite -','hearing_less')]:
        ttk.Button(actions,text=text,command=lambda a=action:command_q.put(('action',a))).grid(
            row=[a for _,a in [('Kamera reset','reset_camera'),('Sichtweite +','vision_more'),('Sichtweite -','vision_less'),('Sichtwinkel +','angle_more'),('Sichtwinkel -','angle_less'),('Hoerweite +','hearing_more'),('Hoerweite -','hearing_less')]].index(action)//3,
            column=[a for _,a in [('Kamera reset','reset_camera'),('Sichtweite +','vision_more'),('Sichtweite -','vision_less'),('Sichtwinkel +','angle_more'),('Sichtwinkel -','angle_less'),('Hoerweite +','hearing_more'),('Hoerweite -','hearing_less')]].index(action)%3,padx=3,pady=3,sticky='ew')
    perception_controls=ttk.LabelFrame(root,text='Wahrnehmungsschwellen',padding=8)
    perception_controls.pack(fill='x',padx=10,pady=5)
    ttk.Label(perception_controls,text='Bewusst wahrnehmen').grid(row=0,column=0,sticky='w')
    ttk.Label(perception_controls,text='Blickreaktion').grid(row=1,column=0,sticky='w')
    notice_var=tk.StringVar(value='0.10')
    turn_var=tk.StringVar(value='0.30')
    notice_entry=ttk.Entry(perception_controls,textvariable=notice_var,width=8)
    notice_entry.grid(row=0,column=1,padx=6)
    turn_entry=ttk.Entry(perception_controls,textvariable=turn_var,width=8)
    turn_entry.grid(row=1,column=1,padx=6)
    def apply_thresholds():
        from tkinter import messagebox
        try:
            notice=float(notice_var.get().replace(',','.'))
            turn=float(turn_var.get().replace(',','.'))
            if not (0.01<=notice<=turn<=1.0):raise ValueError()
        except ValueError:
            messagebox.showerror('Ungueltige Schwellen','Erlaubt: 0.01 <= Wahrnehmung <= Blickreaktion <= 1.00')
            return
        command_q.put(('thresholds',notice,turn))
    ttk.Button(perception_controls,text='Uebernehmen',command=apply_thresholds).grid(row=0,column=2,rowspan=2,padx=8)
    sounds=ttk.LabelFrame(root,text='Testgeraeusche und Weltquellen',padding=8)
    sounds.pack(fill='x',padx=10,pady=5)
    for idx,(label,angle) in enumerate((('Vorne',0),('Rechts',-90),('Hinten',180),('Links',90))):
        ttk.Button(sounds,text=label,command=lambda a=angle:command_q.put(('sound',a,1.0))).grid(
            row=0,column=idx,padx=4,pady=4,sticky='ew')
    ttk.Button(sounds,text='Naechste Weltquelle testen',command=lambda:command_q.put(('world_sound',))).grid(row=2,column=0,columnspan=4,pady=5)
    ttk.Label(sounds,text='Testquelle relativ zur aktuellen Blickrichtung, Entfernung 65').grid(
        row=1,column=0,columnspan=4,sticky='w')
    def poll():
        latest=None
        try:
            while True:
                packet=status_q.get_nowait()
                append_events(packet.get('_events',[]))
                latest=packet
        except queue.Empty:pass
        if latest:
            saved_aspect=latest.get('_aspect_ratio')
            if saved_aspect in ('21:9','16:9','3:2','4:3') and aspect_var.get()!=saved_aspect:
                aspect_var.set(saved_aspect)
            lighting=latest.get('_brightness')
            if lighting and root.focus_get() not in tuple(v[0] for v in brightness_scales.values()):
                for key,val in zip(('day_brightness','night_brightness'),lighting):
                    if abs(brightness_vars[key].get()-val)>0.5:
                        brightness_syncing[0]=True
                        try:
                            brightness_vars[key].set(val)
                            brightness_scales[key][1].configure(text=f'{round(val)} %')
                            brightness_last_sent[key]=round(val)
                        finally:
                            brightness_syncing[0]=False
            thresholds=latest.get('_thresholds')
            if thresholds and root.focus_get() not in (notice_entry,turn_entry):
                new_notice=f'{thresholds[0]:.2f}'
                new_turn=f'{thresholds[1]:.2f}'
                if notice_var.get()!=new_notice:notice_var.set(new_notice)
                if turn_var.get()!=new_turn:turn_var.set(new_turn)
            for name,value in latest.items():
                if name in labels:labels[name].configure(text=str(value))
            for name,val in latest.get('_flags',{}).items():
                if name in flags and flags[name].get()!=val:flags[name].set(val)
        root.after(250,poll)
    def close():
        command_q.put(('closed',))
        root.destroy()
    root.bind('<F12>',lambda event:close())
    root.protocol('WM_DELETE_WINDOW',close)
    root.after(250,poll)
    root.mainloop()


def enemy_spawn(i,j):
    """Deterministic sparse enemy locations in 110-unit cells."""
    if hsh(i*19+7,j*31-3)>.22:return None
    x=(i+.3+hsh(i+9,j-5)*.4)*110
    y=(j+.3+hsh(i-6,j+8)*.4)*110
    if x*x+y*y<3600 or not walkable(x,y) or water_kind(x,y):return None
    return x,y


# RPG item catalog. Items are immutable definitions; inventory stores IDs.
ITEMS={
 'Trainingsschwert':('Waffe','Gewoehnlich',3,0),
 'Lederweste':('Ruestung','Gewoehnlich',0,2),
 'Rostige Axt':('Waffe','Gewoehnlich',5,0),
 'Jaegerklinge':('Waffe','Selten',10,0),
 'Runenschwert':('Waffe','Episch',17,0),
 'Kettenhemd':('Ruestung','Gewoehnlich',0,5),
 'Waldpanzer':('Ruestung','Selten',0,9),
 'Heiltrank':('Verbrauch', 'Gewoehnlich',0,0),
}
ENEMY_TYPES={
 'Streuner':{'hp':42,'damage':5,'speed':13.,'xp':12,'color':(.64,.17,.13)},
 'Raeuber':{'hp':65,'damage':9,'speed':12.,'xp':22,'color':(.55,.22,.16)},
 'Waechter':{'hp':95,'damage':12,'speed':8.,'xp':35,'color':(.38,.22,.32)},
}
RARITY_COLORS={'Gewoehnlich':(220,220,210,255),'Selten':(90,170,255,255),
               'Episch':(195,105,235,255)}


def enemy_kind(i,j):
    return ('Streuner','Raeuber','Waechter')[min(2,int(hsh(i+17,j-29)*3))]


def loot_roll(i,j):
    """Deterministic drops, keyed to defeated enemy cell."""
    v=hsh(i*7+11,j*13-5)
    if v<.45:return 'Heiltrank'
    if v<.64:return 'Rostige Axt'
    if v<.80:return 'Kettenhemd'
    if v<.91:return 'Jaegerklinge'
    if v<.98:return 'Waldpanzer'
    return 'Runenschwert'


class Game(pyglet.window.Window):
    def __init__(self):
        super().__init__(width=800,height=600,caption='DiabloClone GPU v0.10.4',resizable=True,vsync=True)
        try:self.ctx=moderngl.create_context(require=330)
        except Exception as exc:
            self.close()
            raise SystemExit('OpenGL 3.3 nicht verfuegbar. Intel-Grafiktreiber/OpenGL pruefen: '+str(exc)) from exc
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.program=self.ctx.program(vertex_shader=VERT,fragment_shader=FRAG)
        self.terrain_textures=[]
        for unit,material in enumerate(('grass','dirt','stone','shore')):
            path=Path(__file__).with_name('assets')/'terrain'/(material+'.png')
            image=pyglet.image.load(str(path))
            image_data=image.get_image_data()
            texture=self.ctx.texture((image.width,image.height),4,
                                     image_data.get_data('RGBA',image.width*4))
            texture.repeat_x=True
            texture.repeat_y=True
            texture.filter=(moderngl.LINEAR_MIPMAP_LINEAR,moderngl.LINEAR)
            texture.build_mipmaps()
            texture.use(location=unit)
            self.terrain_textures.append(texture)
            self.program['tile_'+material].value=unit
        # Dedicated local riverbed material, packaged with this build.
        river_path=Path(__file__).with_name('assets')/'terrain'/'riverbed_pebbles.png'
        river_image=pyglet.image.load(str(river_path))
        river_data=river_image.get_image_data()
        self.riverbed_texture=self.ctx.texture((river_image.width,river_image.height),4,
                               river_data.get_data('RGBA',river_image.width*4))
        self.riverbed_texture.repeat_x=True
        self.riverbed_texture.repeat_y=True
        self.riverbed_texture.filter=(moderngl.LINEAR_MIPMAP_LINEAR,moderngl.LINEAR)
        self.riverbed_texture.build_mipmaps()
        self.riverbed_texture.use(location=9)
        self.program['tile_riverbed'].value=9
        self.sprite_textures=[]
        for unit,material in enumerate(('pine','oak','rock','bush'),start=4):
            path=Path(__file__).with_name('assets')/'sprites'/(material+'.png')
            image=pyglet.image.load(str(path))
            image_data=image.get_image_data()
            texture=self.ctx.texture((image.width,image.height),4,
                                     image_data.get_data('RGBA',image.width*4))
            texture.filter=(moderngl.LINEAR_MIPMAP_LINEAR,moderngl.LINEAR)
            texture.build_mipmaps()
            texture.use(location=unit)
            self.sprite_textures.append(texture)
            self.program['sprite_'+material].value=unit
        hero_path=Path(__file__).with_name('assets')/'characters'/'hero_walk_8x4.png'
        hero_image=pyglet.image.load(str(hero_path))
        hero_data=hero_image.get_image_data()
        self.hero_texture=self.ctx.texture((hero_image.width,hero_image.height),4,
                        hero_data.get_data('RGBA',hero_image.width*4))
        self.hero_texture.filter=(moderngl.LINEAR,moderngl.LINEAR)
        self.hero_texture.use(location=8)
        self.program['sprite_hero'].value=8
        self.program['use_terrain_tiles'].value=0
        self.x=self.y=self.camx=self.camy=0.
        self.yaw=math.pi/4;self.zoom=1.0;self.speed=0.
        self.camera_pitch=math.atan2(205.0,290.0)
        self.keys=key.KeyStateHandler();self.push_handlers(self.keys)
        self.route=[];self.target=None;self.holding=False;self.pointer=(0,0);self.retarget=0.
        self.nav_executor=ProcessPoolExecutor(max_workers=1,mp_context=mp.get_context('spawn'))
        self.nav_future=None
        self.nav_queued=None
        self.nav_request_id=0
        self.nav_worker_ms=0.0
        self.nav_expanded=0
        self.nav_waypoints=0
        self.nav_status='Bereit'
        self.nav_remaining=None
        self.nav_active_goal=None
        self.nav_hex_ms=0.0
        self.nav_local_ms=0.0
        self.nav_smooth_ms=0.0
        self.nav_segments=0
        self.nav_started=0.0
        self.move_speed=0.0
        self.facing=math.pi/2
        self.look_heading=self.facing
        self.look_target=None
        self.look_until=0.0
        self.last_sound='Kein Geraeusch'
        self.last_loudness=0.0
        self.last_sound_position=None
        self.last_sound_kind='Unbekannt'
        self.known_sound_sources=set()
        self.event_log=deque(maxlen=500)
        self.event_seq=0
        self.event_sent_seq=0
        self.event_log_start=time.perf_counter()
        self.discovered_object_ids=set()
        self.logged_sound_ids=set()
        self.hearing_notice_threshold=0.10
        self.hearing_turn_threshold=0.30
        self.sound_type_priority={'Wind':0,'Wasser':1,'Rascheln':3,'Testgeraeusch':3,'Unbekannt':2}
        self.active_sound_priority=-1
        self.sound_priority_until=0.0
        self.sound_reaction_times={}
        self.sound_reaction_levels={}
        self.sound_reaction_cooldown=30.0
        self.sound_loudness_override=0.25
        self.discovered_biomes=set()
        self.discovered_regions=set()
        self.last_logged_look=False
        self.visible_objects=[]
        self.world_sound_last=time.perf_counter()
        self.object_scan_last=0.0
        self.walk_phase=0.0
        self.is_moving=False
        # Action RPG prototype state. No changes to existing A* or workers.
        self.hp_max=100
        self.hp=100
        self.attack_damage=22
        self.attack_range=18.0
        self.attack_cooldown=.55
        self.last_attack=-10.0
        self.attack_until=0.0
        self.inventory=['Trainingsschwert','Lederweste']
        self.level=1
        self.xp=0
        self.xp_total=0
        self.xp_next=50
        self.equipped_weapon='Trainingsschwert'
        self.equipped_armor='Lederweste'
        self.inventory_visible=False
        self.character_visible=False
        self.drag_item_index=None
        self.drag_pointer=(0,0)
        self.sheet_mouse=(0,0)
        self.save_path=Path(__file__).resolve().parent/'save'/'diabloclone_save_slot1.json'
        self._migrate_data_file('diabloclone_save_slot1.json',self.save_path)
        self.save_message='F5: Speichern | F9: Laden'
        self.enemies={}
        self.defeated_enemy_ids=set()
        self.loot={}
        self.enemy_last_update=0.0
        self.enemy_accum=0.0
        self.enemy_kills=0
        self.damage_popups=[]
        self.combat_target=None
        self.combat_flash_started=-10.0
        self.combat_flash_duration=.65
        self.combat_last_repath=-10.0
        self.combat_last_destination=None
        self.rpg_message='I: Inventar | F5: Speichern | F9: Laden'
        self.rpg_label=pyglet.text.Label('',x=12,y=65,font_size=11,
            color=(255,246,210,255))
        self.enemy_buffer=self.ctx.buffer(reserve=512*6*4)
        self.enemy_vao=self.ctx.vertex_array(self.program,
            [(self.enemy_buffer,'3f 3f','in_pos','in_color')])
        self.world_time=9.0
        self.day_cycle_minutes=8.0
        self.show_target=False
        # Normal gameplay feedback, independent of all debug flags.
        self.click_flash_position=None
        self.click_flash_started=0.0
        self.click_flash_duration=0.65
        self.debug_visible=False
        self.monitor_process=None
        self.monitor_status_q=None
        self.monitor_command_q=None
        self.monitor_last=0.0
        self.debug_menu=None
        self.selected_aspect_ratio='21:9'
        self.day_brightness=50.0
        self.night_brightness=50.0
        self.debug_flags={'fps':True,'chunks':False,'wireframe':False,'collisions':False,'route':False,'target':False,'coords':False,'vision':False,'hearing':False}
        self.debug_flags['hex_edges'] = False
        self.debug_items={
            'Welt':[('Chunk-Grenzen','chunks')],
            'Gelaende':[('Wireframe','wireframe')],
            'Navigation':[('Kollisionsbereiche','collisions')],
            'Objekte':[('Kollisionsbereiche','collisions')],
            'Kamera':[('Kamera zuruecksetzen','reset_camera')],
            'Performance':[('FPS / CPU','fps')],
            'Debug':[('Routing-Spur','route'),('Zielpunkt','target'),('Koordinaten','coords'),('Sichtbereich rot','vision'),('Sichtweite +','vision_more'),('Sichtweite -','vision_less'),('Sichtwinkel +','angle_more'),('Sichtwinkel -','angle_less'),('Hoerbereich blau','hearing'),('Hoerweite +','hearing_more'),('Hoerweite -','hearing_less'),('Alle Overlays aus','clear_debug')],
        }
        self.debug_config=Path(__file__).resolve().parent/'settings'/'diabloclone_debug.json'
        self._migrate_data_file('diabloclone_debug.json',self.debug_config)
        self.vision_range=110.0
        self.vision_cache=[]
        self.vision_cache_at=0.0
        self.vision_cache_pose=None
        self.vision_ray_count=33
        self.perception_executor=ProcessPoolExecutor(max_workers=1,mp_context=mp.get_context('spawn'))
        self.perception_future=None
        self.perception_sound_queue=[]
        self.perception_request_id=0
        self.perception_last_submit=0.0
        self.perception_worker_ms=0.0
        self.perception_state='Bereit'
        self.perception_interval=.20
        self.perception_interval_min=.15
        self.perception_interval_max=.45
        self.vision_angle=100.0
        self.hearing_range=180.0
        self.load_debug_config()
        # Keep the 800x600 splash window until the game world is ready.
        # The saved aspect ratio is applied once in finish_loading().
        self.show_target=self.debug_flags['target']
        self.workers=4
        self.executor=ProcessPoolExecutor(max_workers=self.workers,mp_context=mp.get_context('spawn'))
        self.pending_jobs={}
        self.ready_jobs=[]
        self.max_inflight=4
        self.uploads_per_frame=2
        self.mesh_cache=OrderedDict()
        self.mesh_cache_limit=180
        self.cache_hits=0
        self.cache_misses=0
        self.upload_ms=0.0
        self.worker_ms=0.0
        self.render_ms=0.0
        self.last_camera=(self.camx,self.camy)
        self.camera_velocity=(0.,0.)
        self.chunks={};self.fps=0.;self.last=time.perf_counter();self.frame_ms=0.
        self.fps_frames=0;self.fps_last=time.perf_counter()
        self.fps_value=0.
        self.visible_chunks=0
        self.status='Linksklick: laufen | Halten: Ziel nachfuehren'
        self.player_buffer=self.ctx.buffer(reserve=512*6*4)
        self.player_vao=self.ctx.vertex_array(self.program,[(self.player_buffer,'3f 3f','in_pos','in_color')])
        self.label=pyglet.text.Label('',x=12,y=self.height-12,anchor_y='top',font_size=11,color=(12,35,29,255))
        # Startup UI is drawn before expensive chunk generation begins.
        self.loading=True
        self.load_stage='Grafiksystem wird vorbereitet ...'
        self.load_done=0
        self.load_total=1
        self.load_queue=[]
        self.fade_start=None
        self.fade_duration=0.65
        self.stream_queue=[]
        self.stream_required=set()
        self.stream_status=pyglet.text.Label('',x=12,y=30,font_size=10,color=(240,238,196,255))
        self.progress_back=pyglet.shapes.Rectangle(0,0,400,16,color=(57,72,66))
        self.progress_fill=pyglet.shapes.Rectangle(0,0,0,12,color=(119,181,122))
        self.fade_cover=pyglet.shapes.Rectangle(0,0,self.width,self.height,color=(8,15,17))
        self.fade_cover.opacity=0
        self.splash_title=pyglet.text.Label('DIABLOCLONE',font_size=38,
            x=self.width//2,y=self.height//2+75,anchor_x='center',anchor_y='center',
            color=(229,202,144,255))
        self.splash_subtitle=pyglet.text.Label('GPU WORLD ENGINE  |  VERSION 0.9.20.1',font_size=13,
            x=self.width//2,y=self.height//2+29,anchor_x='center',anchor_y='center',
            color=(181,191,190,255))
        self.splash_status=pyglet.text.Label('',font_size=15,
            x=self.width//2,y=self.height//2-40,anchor_x='center',anchor_y='center',
            color=(225,233,225,255))
        self.splash_progress=pyglet.text.Label('',font_size=12,
            x=self.width//2,y=self.height//2-75,anchor_x='center',anchor_y='center',
            color=(157,189,164,255))
        pyglet.clock.schedule_interval(self.update,1/60)
        pyglet.clock.schedule_once(self.begin_loading,0.20)

    @staticmethod
    def _migrate_data_file(old_name,new_path):
        """Copy old data once; do not delete the legacy file or overwrite new data."""
        import shutil
        try:
            new_path.parent.mkdir(parents=True,exist_ok=True)
            legacy=new_path.parent.parent/old_name
            if legacy.is_file() and not new_path.exists():
                shutil.copy2(legacy,new_path)
        except OSError:
            # Loading and saving will report the actual filesystem error.
            pass

    def build_save_data(self):
        """Snapshot only persistent game state, never GPU or worker objects."""
        return {
            'format':'DiabloCloneSave', 'schema':1, 'game_version':'0.9.19.1',
            'seed':SEED, 'saved_at':datetime.now().isoformat(timespec='seconds'),
            'player':{
                'position':[float(self.x),float(self.y)],
                'facing':float(self.facing), 'level':int(self.level),
                'xp':int(self.xp), 'xp_total':int(self.xp_total),
                'xp_next':int(self.xp_next), 'hp':int(self.hp),
                'hp_max':int(self.hp_max), 'kills':int(self.enemy_kills),
                'inventory':list(self.inventory),
                'weapon':self.equipped_weapon, 'armor':self.equipped_armor,
            },
            'world':{
                'time':float(self.world_time),
                'defeated_enemies':[list(key) for key in sorted(self.defeated_enemy_ids)],
                'discovered_regions':[list(key) for key in sorted(self.discovered_regions)],
                'discovered_objects':[list(key) for key in sorted(self.discovered_object_ids)],
                'known_sounds':[list(key) for key in sorted(self.known_sound_sources)],
                'loot':[
                    {'cell':list(key),'x':float(item['x']),'y':float(item['y']),
                     'item':item['item']}
                    for key,item in sorted(self.loot.items())
                ],
            },
        }

    def save_game(self):
        """Atomic save: an interrupted write leaves the previous slot intact."""
        temp=self.save_path.with_suffix('.json.tmp')
        try:
            data=self.build_save_data()
            self.save_path.parent.mkdir(parents=True,exist_ok=True)
            with temp.open('w',encoding='utf-8') as file:
                json.dump(data,file,ensure_ascii=False,indent=2,allow_nan=False)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temp,self.save_path)
            self.save_message='Spielstand gespeichert'
            self.rpg_message=self.save_message
            self.log_event('Spielstand',f'Gespeichert: Level {self.level}, HP {self.hp}')
            return True
        except (OSError,TypeError,ValueError) as exc:
            self.save_message=f'Speichern fehlgeschlagen: {exc}'
            self.rpg_message=self.save_message
            try:temp.unlink(missing_ok=True)
            except OSError:pass
            return False

    def load_game(self):
        """Validate complete save before changing any live game state."""
        try:
            data=json.loads(self.save_path.read_text(encoding='utf-8'))
            if data.get('format')!='DiabloCloneSave' or data.get('schema')!=1:
                raise ValueError('Unbekanntes Spielstandformat')
            if data.get('seed')!=SEED:
                raise ValueError('Welt-Seed stimmt nicht ueberein')
            player=data['player'];world=data['world']
            def integer(value,minimum,maximum):
                if type(value) is not int or not minimum<=value<=maximum:
                    raise ValueError('Ungueltiger Zahlenwert')
                return value
            def real(value,minimum,maximum):
                if type(value) not in (int,float) or not math.isfinite(value) or not minimum<=value<=maximum:
                    raise ValueError('Ungueltige Koordinate oder Zeit')
                return float(value)
            x,y=player['position']
            x=real(x,-1e7,1e7);y=real(y,-1e7,1e7)
            facing=real(player['facing'],-100,100)
            level=integer(player['level'],1,10000)
            xp=integer(player['xp'],0,1000000000)
            xp_total=integer(player['xp_total'],0,1000000000)
            xp_next=integer(player['xp_next'],1,1000000000)
            hp_max=integer(player['hp_max'],1,1000000)
            hp=integer(player['hp'],0,hp_max)
            kills=integer(player['kills'],0,100000000)
            inventory=player['inventory']
            if not isinstance(inventory,list) or len(inventory)>10000 or any(type(i) is not str or i not in ITEMS for i in inventory):
                raise ValueError('Ungueltiges Inventar')
            weapon=player['weapon'];armor=player['armor']
            if (weapon not in inventory or armor not in inventory or
                ITEMS[weapon][0]!='Waffe' or ITEMS[armor][0]!='Ruestung'):
                raise ValueError('Ungueltige Ausruestung')
            world_time=real(world['time'],0,24)
            def pairs(items,limit):
                if not isinstance(items,list) or len(items)>limit:raise ValueError('Ungueltige Weltdaten')
                result=set()
                for entry in items:
                    if not isinstance(entry,list) or len(entry)!=2:
                        raise ValueError('Ungueltige Welt-ID')
                    result.add((integer(entry[0],-10000000,10000000),integer(entry[1],-10000000,10000000)))
                return result
            defeated=pairs(world['defeated_enemies'],1000000)
            regions=pairs(world['discovered_regions'],1000000)
            objects=pairs(world['discovered_objects'],1000000)
            sounds=set()
            sound_entries=world['known_sounds']
            if not isinstance(sound_entries,list) or len(sound_entries)>1000000:raise ValueError('Ungueltige Geraeuschdaten')
            for entry in sound_entries:
                if not isinstance(entry,list) or len(entry)!=3 or type(entry[0]) is not str or len(entry[0])>100:
                    raise ValueError('Ungueltige Geraeusch-ID')
                sounds.add((entry[0],integer(entry[1],-10000000,10000000),integer(entry[2],-10000000,10000000)))
            loot={}
            loot_entries=world['loot']
            if not isinstance(loot_entries,list) or len(loot_entries)>100000:raise ValueError('Ungueltige Beute')
            for entry in loot_entries:
                cell=entry['cell']
                if not isinstance(cell,list) or len(cell)!=2:raise ValueError('Ungueltige Beute-ID')
                key=(integer(cell[0],-10000000,10000000),integer(cell[1],-10000000,10000000))
                item=entry['item']
                if type(item) is not str or item not in ITEMS:raise ValueError('Unbekannter Gegenstand')
                loot[key]={'x':real(entry['x'],-1e7,1e7),
                           'y':real(entry['y'],-1e7,1e7),'item':item}
            # No changes before this point. Cancel old asynchronous results.
            self.cancel_combat()
            self.cancel_navigation()
            self.route=[];self.target=None;self.holding=False;self.move_speed=0.0
            self.x=self.camx=x;self.y=self.camy=y
            self.last_camera=(x,y);self.camera_velocity=(0.,0.)
            self.facing=facing;self.look_heading=facing;self.look_target=None
            self.level=level;self.xp=xp;self.xp_total=xp_total;self.xp_next=xp_next
            self.hp=hp;self.hp_max=hp_max;self.enemy_kills=kills
            self.inventory=inventory;self.equipped_weapon=weapon;self.equipped_armor=armor
            self.world_time=world_time
            self.defeated_enemy_ids=defeated
            self.discovered_regions=regions;self.discovered_object_ids=objects
            self.known_sound_sources=sounds
            self.loot=loot
            # Live enemies are regenerated deterministically near restored position.
            self.enemies.clear();self.damage_popups.clear()
            self.enemy_accum=0.0
            self.save_message='Spielstand geladen'
            self.rpg_message=self.save_message
            self.log_event('Spielstand',f'Geladen: Level {level}, HP {hp}')
            return True
        except (OSError,ValueError,KeyError,TypeError,AttributeError) as exc:
            self.save_message=f'Laden fehlgeschlagen: {exc}'
            self.rpg_message=self.save_message
            return False

    def load_debug_config(self):
        try:
            saved=json.loads(self.debug_config.read_text(encoding='utf-8'))
            if isinstance(saved,dict):
                for key in ('day_brightness','night_brightness'):
                    val=saved.get(key)
                    if type(val) in (int,float) and math.isfinite(val):
                        setattr(self,key,max(0.0,min(100.0,float(val))))
                aspect=saved.get('aspect_ratio','21:9')
                if aspect in ('21:9','16:9','3:2','4:3'):
                    self.selected_aspect_ratio=aspect
                for name in self.debug_flags:
                    if type(saved.get(name)) is bool and (name not in ('route','target','coords','vision','hearing') or saved.get('_debug_schema')==4):
                        self.debug_flags[name]=saved[name]
                for name,low,high in (('vision_range',10.,480.),('vision_angle',10.,360.),('hearing_range',10.,500.)):
                    val=saved.get(name)
                    if type(val) in (int,float) and math.isfinite(val):
                        setattr(self,name,max(low,min(high,float(val))))
                self.hearing_range=max(self.hearing_range,self.vision_range+20.0)
                notice=saved.get('hearing_notice_threshold')
                turn=saved.get('hearing_turn_threshold')
                if type(notice) in (int,float) and math.isfinite(notice):
                    self.hearing_notice_threshold=max(0.01,min(0.90,float(notice)))
                if type(turn) in (int,float) and math.isfinite(turn):
                    self.hearing_turn_threshold=max(self.hearing_notice_threshold,min(1.0,float(turn)))
        except (OSError,ValueError):pass

    def save_debug_config(self):
        try:
            self.debug_config.parent.mkdir(parents=True,exist_ok=True)
            self.debug_config.write_text(json.dumps({**self.debug_flags,'_debug_schema':4,'vision_range':self.vision_range,'vision_angle':self.vision_angle,'hearing_range':self.hearing_range,'hearing_notice_threshold':self.hearing_notice_threshold,'hearing_turn_threshold':self.hearing_turn_threshold,'aspect_ratio':self.selected_aspect_ratio,'day_brightness':self.day_brightness,'night_brightness':self.night_brightness},indent=2),encoding='utf-8')
        except OSError:pass

    def apply_aspect_ratio(self,ratio,save=True):
        ratios={'21:9':(21,9),'16:9':(16,9),'3:2':(3,2),'4:3':(4,3)}
        if ratio not in ratios:return
        self.selected_aspect_ratio=ratio
        a,b=ratios[ratio]
        height=800
        width=round(height*a/b)
        if not getattr(self,'loading',False) and (self.width,self.height)!=(width,height):
            self.set_size(width,height)
        if save:self.save_debug_config()

    def debug_action(self,action):
        if action=='reset_camera':
            self.yaw=math.pi/4;self.zoom=1.0
        elif action=='clear_debug':
            for k in self.debug_flags:self.debug_flags[k]=False
        elif action in self.debug_flags:
            self.debug_flags[action]=not self.debug_flags[action]
        else:
            adjustments={
                'vision_more':('vision_range',10.,10.,480.),
                'vision_less':('vision_range',-10.,10.,500.),
                'angle_more':('vision_angle',10.,10.,360.),
                'angle_less':('vision_angle',-10.,10.,360.),
                'hearing_more':('hearing_range',10.,10.,500.),
                'hearing_less':('hearing_range',-10.,10.,500.),
            }
            if action in adjustments:
                name,delta,low,high=adjustments[action]
                setattr(self,name,max(low,min(high,getattr(self,name)+delta)))
                if name=='vision_range':
                    self.hearing_range=max(self.hearing_range,self.vision_range+20.0)
                elif name=='hearing_range':
                    self.hearing_range=max(self.hearing_range,self.vision_range+20.0)
        self.show_target=self.debug_flags['target']
        self.save_debug_config()
        self.debug_menu=None

    def debug_hit(self,x,y):
        if not self.debug_visible:return False
        bar_height=30
        if self.debug_menu is not None:
            names=list(self.debug_items)
            idx=names.index(self.debug_menu)
            left=8+idx*115
            items=self.debug_items[self.debug_menu]
            if left<=x<=left+205 and self.height-34-len(items)*27<=y<self.height-34:
                row=int((self.height-34-y)//27)
                if 0<=row<len(items):self.debug_action(items[row][1])
                return True
        if y>=self.height-bar_height:
            idx=int((x-8)//115)
            names=list(self.debug_items)
            if 0<=idx<len(names) and x>=8:
                self.debug_menu=None if self.debug_menu==names[idx] else names[idx]
            else:self.debug_menu=None
            return True
        if self.debug_menu is not None:
            # Clicking outside the menu closes it AND starts normal movement.
            self.debug_menu=None
        return False

    def debug_project(self,x,y,z=None):
        if z is None:z=height(x,y)
        v=self.camera()@np.array([x,y,z,1.],dtype='f4')
        if abs(v[3])<1e-8:return None
        xx,yy=v[0]/v[3],v[1]/v[3]
        return (self.width*(xx+1)/2,self.height*(yy+1)/2)

    def debug_line(self,a,b,color=(235,220,80),width=1):
        if a is None or b is None:return
        pyglet.shapes.Line(*a,*b,color=color).draw()

    def refresh_vision(self):
        # Never compute sight rays in the renderer. Only consume the last result.
        return

    def perception_tick(self):
        now=time.perf_counter()
        future=self.perception_future
        if future is not None and future.done():
            self.perception_future=None
            try:
                result=future.result()
                self.perception_worker_ms=result[-1]
                if self.perception_worker_ms>45:
                    self.perception_interval=min(self.perception_interval_max,self.perception_interval+.025)
                elif self.perception_worker_ms<20:
                    self.perception_interval=max(self.perception_interval_min,self.perception_interval-.01)
                if result[0]=='vision':
                    _,pose,rays,_=result
                    # Discard stale results after moving or rotating substantially.
                    x,y,heading,reach,angle,count=pose
                    delta=abs((heading-self.look_heading+math.pi)%math.tau-math.pi)
                    if math.hypot(x-self.x,y-self.y)<12 and delta<.3 and reach==self.vision_range and angle==self.vision_angle:
                        self.vision_cache=rays
                        self.vision_cache_pose=(x,y,heading,reach,angle)
                        self.vision_cache_at=now
                        self.perception_state='Sicht berechnet'
                else:
                    _,ident,heard,_=result
                    if ident==self.perception_request_id:
                        self.last_loudness=heard
                        x,y=self.last_sound_position
                        key=sound_identity(self.last_sound_kind,x,y)
                        conscious,turn,priority=sound_reaction(
                            heard,self.last_sound_kind,
                            self.hearing_notice_threshold,self.hearing_turn_threshold,
                            self.active_sound_priority if now<self.sound_priority_until else -1)
                        if not conscious:
                            self.last_sound='Nicht bewusst wahrgenommen'
                        else:
                            known=key in self.known_sound_sources
                            self.known_sound_sources.add(key)
                            self.last_sound=f'{self.last_sound_kind}: '+('bekannt' if known else 'neu')
                            if not known:
                                self.log_event('Entdeckung',
                                    f'Neue Geraeuschquelle {self.last_sound_kind} bei ({x:.1f}, {y:.1f}) | Hoerbarkeit {heard:.2f}')
                            if turn:
                                # Known sources do not repeatedly interrupt the player.
                                previous_time=self.sound_reaction_times.get(key,-1e9)
                                previous_level=self.sound_reaction_levels.get(key,0.0)
                                important_change=heard>=previous_level+self.sound_loudness_override
                                if known and now-previous_time<self.sound_reaction_cooldown and not important_change:
                                    turn=False
                            if turn:
                                self.sound_reaction_times[key]=now
                                self.sound_reaction_levels[key]=heard
                                previous_priority=self.active_sound_priority if now<self.sound_priority_until else -1
                                self.look_target=math.atan2(y-self.y,x-self.x)
                                self.look_until=now+2.8
                                self.active_sound_priority=priority
                                self.sound_priority_until=self.look_until
                                if not known or priority>previous_priority:
                                    self.log_event('Reaktion',
                                        f'Blick zu {self.last_sound_kind} | Hoerbarkeit {heard:.2f} | Richtung {math.degrees(self.look_target)%360:.0f} Grad')
                        self.perception_state='Geraeusch ausgewertet'
            except Exception as exc:
                self.perception_state='Worker-Fehler: '+str(exc)[:70]
        if self.perception_future is not None:return
        if self.perception_sound_queue:
            payload=self.perception_sound_queue.pop(-1)
            self.perception_sound_queue.clear()
            self.perception_future=self.perception_executor.submit(perception_job,('sound',payload))
            self.perception_state='Hoeren wird berechnet'
        elif now-self.perception_last_submit>=self.perception_interval:
            pose=(self.x,self.y,self.look_heading,self.vision_range,self.vision_angle,self.vision_ray_count)
            self.perception_future=self.perception_executor.submit(perception_job,('vision',pose))
            self.perception_last_submit=now
            self.perception_state='Sehen wird berechnet'

    def draw_debug(self):
        # Pyglet UI drawn after ModernGL geometry, depth test disabled.
        if self.debug_flags['chunks']:
            for i,j in list(self.chunks):
                x=i*CHUNK;y=j*CHUNK
                corners=[self.debug_project(x,y),self.debug_project(x+CHUNK,y),
                         self.debug_project(x+CHUNK,y+CHUNK),self.debug_project(x,y+CHUNK)]
                for a,b in zip(corners,corners[1:]+corners[:1]):
                    self.debug_line(a,b,(255,205,85))
        if self.debug_flags['route'] and self.route:
            pts=[(self.x,self.y)]+list(self.route)
            for a,b in zip(pts,pts[1:]):
                self.debug_line(self.debug_project(*a,z=height(*a)+1),
                                self.debug_project(*b,z=height(*b)+1),(250,235,40),2)
        if self.debug_flags['collisions']:
            count=0
            for obj in nearby(self.x,self.y,105):
                _,x,y,r,_=obj
                if count>=140:break
                count+=1
                points=[self.debug_project(x+math.cos(k*math.tau/16)*(r+2.5),
                                           y+math.sin(k*math.tau/16)*(r+2.5),height(x,y)+.6)
                        for k in range(16)]
                for a,b in zip(points,points[1:]+points[:1]):self.debug_line(a,b,(255,95,85))
        # Perception debug: red field of view, blue hearing circle.
        # These are visualization-only; no enemy AI exists yet.
        if self.debug_flags['hearing']:
            segments=64
            ring=[]
            for k in range(segments):
                theta=k*math.tau/segments
                xx=self.x+math.cos(theta)*self.hearing_range
                yy=self.y+math.sin(theta)*self.hearing_range
                ring.append(self.debug_project(xx,yy,height(xx,yy)+1.5))
            for a,b in zip(ring,ring[1:]+ring[:1]):
                self.debug_line(a,b,(60,145,255))
        if self.debug_flags['vision']:
            self.refresh_vision()
            origin=self.debug_project(self.x,self.y,height(self.x,self.y)+1.8)
            half=math.radians(self.vision_angle)*.5
            arc=[]
            for theta,dist in self.vision_cache:
                xx=self.x+math.cos(theta)*dist
                yy=self.y+math.sin(theta)*dist
                arc.append(self.debug_project(xx,yy,height(xx,yy)+1.8))
            for a,b in zip(arc,arc[1:]):
                self.debug_line(a,b,(255,65,65))
            if self.vision_angle<359.9 and arc:
                self.debug_line(origin,arc[0],(255,65,65))
                self.debug_line(origin,arc[-1],(255,65,65))
        # Coordinates are displayed in the separate monitor, not in the world.

    def begin_loading(self,dt):
        if not self.loading:return
        self.load_stage='Welt wird erstellt ...'
        self.load_queue=sorted(self.visible_chunk_coords(),
            key=lambda ij:(ij[0]*CHUNK-self.camx)**2+(ij[1]*CHUNK-self.camy)**2)
        self.load_total=max(1,len(self.load_queue))
        self.load_done=0
        pyglet.clock.schedule_interval(self.load_next,1/60)

    def cache_mesh(self,payload):
        coord=payload[0]
        self.mesh_cache[coord]=payload
        self.mesh_cache.move_to_end(coord)
        while len(self.mesh_cache)>self.mesh_cache_limit:
            self.mesh_cache.popitem(last=False)

    def collect_jobs(self,required,uploads=2):
        start=time.perf_counter()
        for coord,future in list(self.pending_jobs.items()):
            if future.done():
                del self.pending_jobs[coord]
                try:
                    payload=future.result()
                    self.cache_mesh(payload)
                    if coord in required and coord not in self.chunks:
                        self.ready_jobs.append(payload)
                except Exception as exc:
                    self.status='Chunk-Worker-Fehler: '+str(exc)[:100]
        self.worker_ms=(time.perf_counter()-start)*1000
        start=time.perf_counter()
        uploaded=0
        remaining=[]
        for payload in self.ready_jobs:
            if payload[0] not in required:continue
            if uploaded<uploads and payload[0] not in self.chunks:
                self.upload_chunk(payload)
                uploaded+=1
            elif payload[0] not in self.chunks:remaining.append(payload)
        self.ready_jobs=remaining
        self.upload_ms=(time.perf_counter()-start)*1000
        return uploaded

    def dispatch_jobs(self,required):
        queued=set(self.pending_jobs)|{p[0] for p in self.ready_jobs}|set(self.chunks)
        missing=required-queued
        for coord in list(missing):
            payload=self.mesh_cache.get(coord)
            if payload is not None:
                self.cache_hits+=1
                self.mesh_cache.move_to_end(coord)
                self.ready_jobs.append(payload)
                queued.add(coord)
            else:
                self.cache_misses+=1
        vx,vy=self.camera_velocity
        ahead_x=self.camx+vx*.8
        ahead_y=self.camy+vy*.8
        candidates=sorted(required-queued,
            key=lambda c:(c[0]*CHUNK-ahead_x)**2+(c[1]*CHUNK-ahead_y)**2)
        for coord in candidates[:max(0,self.max_inflight-len(self.pending_jobs))]:
            self.pending_jobs[coord]=self.executor.submit(build_chunk_data,coord)

    def load_next(self,dt):
        if not self.loading:
            pyglet.clock.unschedule(self.load_next)
            return
        required=set(self.load_queue)
        self.collect_jobs(required,uploads=2)
        self.dispatch_jobs(required)
        self.load_done=sum(c in self.chunks for c in required)
        self.load_stage=('Gelaendedaten werden parallel berechnet ...' if self.load_done<self.load_total*.7
                         else 'Grafiken werden zur GPU uebertragen ...')
        if self.load_done>=self.load_total:
            self.load_stage='System gestartet'
            pyglet.clock.unschedule(self.load_next)
            pyglet.clock.schedule_once(self.finish_loading,.35)

    def finish_loading(self,dt):
        if not self.loading:
            return
        # Switch from the compact splash window to the configured game format.
        self.apply_aspect_ratio(self.selected_aspect_ratio,save=False)
        self.loading=False
        self.fade_start=time.perf_counter()
        self.status='System gestartet | Linksklick: laufen'
        self.log_event('System','Spielwelt gestartet, Wahrnehmung aktiv')
        if self.monitor_process is None:self.toggle_monitor()

    def stream_chunks(self,required):
        self.stream_required=set(required)
        # Adaptive upload budget: preserve frame time during heavy streaming.
        budget=0 if self.frame_ms>25 else 1 if self.frame_ms>14 else 2
        self.collect_jobs(required,uploads=budget)
        self.dispatch_jobs(required)
        return len(required-set(self.chunks))

    def toggle_monitor(self):
        if self.monitor_process is not None and self.monitor_process.is_alive():
            self.monitor_process.terminate()
            self.monitor_process.join(timeout=0.2)
            self.monitor_process=None
            return
        self.monitor_status_q=mp.Queue(maxsize=3)
        self.monitor_command_q=mp.Queue()
        self.monitor_process=mp.get_context('spawn').Process(
            target=debug_window_process,
            args=(self.monitor_status_q,self.monitor_command_q,dict(self.debug_flags)),daemon=True)
        self.monitor_process.start()
        self.monitor_last=0.0
        self.event_sent_seq=max(0,self.event_seq-500)

    def log_event(self,kind,text):
        self.event_seq+=1
        self.event_log.append({
            'seq':self.event_seq,
            'time':datetime.now().strftime('%H:%M:%S'),
            'type':str(kind),
            'text':str(text)[:250],
        })

    def emit_sound(self,x,y,loudness=1.0,kind='Unbekannt'):
        self.perception_request_id+=1
        self.last_sound_position=(x,y)
        self.last_sound_kind=kind
        self.last_sound='Geraeusch wird ausgewertet ...'
        # Sound events are processed normally; only first discoveries are logged.
        # Current sound details remain visible in the Wahrnehmung tab.
        self.last_loudness=0.0
        self.perception_sound_queue=[((self.x,self.y),(x,y),loudness,self.hearing_range,self.perception_request_id)]
        return True

    def update_look(self,dt):
        now=time.perf_counter()
        if self.look_target is not None and now<self.look_until:
            target=self.look_target
        else:
            self.look_target=None
            self.active_sound_priority=-1
            target=self.facing
        delta=(target-self.look_heading+math.pi)%math.tau-math.pi
        self.look_heading+=max(-3.5*dt,min(3.5*dt,delta))
        looking=self.look_target is not None
        if self.last_logged_look and not looking:
            self.log_event('Reaktion','Blick kehrt zur Laufrichtung zurueck')
        self.last_logged_look=looking

    def monitor_tick(self):
        if self.monitor_process is None:return
        if not self.monitor_process.is_alive():
            self.monitor_process=None
            return
        try:
            while True:
                cmd=self.monitor_command_q.get_nowait()
                if cmd[0]=='flag':
                    _,name,value=cmd
                    if name in self.debug_flags:
                        self.debug_flags[name]=value
                        self.show_target=self.debug_flags['target']
                        self.save_debug_config()
                elif cmd[0]=='brightness':
                    if len(cmd)>=3 and cmd[1] in ('day_brightness','night_brightness'):
                        try:
                            value=float(cmd[2])
                            if math.isfinite(value):
                                value=max(0.0,min(100.0,value))
                                if abs(getattr(self,cmd[1])-value)>0.01:
                                    setattr(self,cmd[1],value)
                                    self.save_debug_config()
                        except (TypeError,ValueError):
                            pass
                elif cmd[0]=='aspect_ratio':
                    self.apply_aspect_ratio(cmd[1])
                elif cmd[0]=='log_clear':
                    self.event_log.clear()
                    self.event_sent_seq=self.event_seq
                elif cmd[0]=='thresholds':
                    notice,turn=cmd[1],cmd[2]
                    if 0.01<=notice<=turn<=1.0:
                        self.hearing_notice_threshold=notice
                        self.hearing_turn_threshold=turn
                        self.save_debug_config()
                elif cmd[0]=='action':self.debug_action(cmd[1])
                elif cmd[0]=='world_sound':
                    candidates=world_sound_sources(self.x,self.y,self.hearing_range)
                    if candidates:
                        kind,sx,sy,loud=min(candidates,key=lambda o:math.hypot(o[1]-self.x,o[2]-self.y))
                        self.emit_sound(sx,sy,loud,kind)
                    else:self.last_sound='Keine Weltquelle in Reichweite'
                elif cmd[0]=='sound':
                    relative=math.radians(cmd[1])
                    angle=self.look_heading+relative
                    distance=65.0
                    self.emit_sound(self.x+math.cos(angle)*distance,
                                    self.y+math.sin(angle)*distance,cmd[2],'Testgeraeusch')
                elif cmd[0]=='quit':
                    self.monitor_process.terminate()
                    self.monitor_process=None
                    return
        except queue.Empty:pass
        now=time.perf_counter()
        if now-self.monitor_last<.25:return
        self.monitor_last=now
        tx,ty=self.target if self.target else (None,None)
        pending_events=[event for event in self.event_log if event['seq']>self.event_sent_seq]
        values={
            '_events':pending_events,
            '_thresholds':(self.hearing_notice_threshold,self.hearing_turn_threshold),
            '_aspect_ratio':self.selected_aspect_ratio,
            '_brightness':(self.day_brightness,self.night_brightness),
            'FPS':f'{self.fps:.1f}', 'CPU ms':f'{self.frame_ms:.2f}',
            'Upload ms':f'{self.upload_ms:.2f}','Draw ms':f'{self.render_ms:.2f}',
            'Chunks':str(self.visible_chunks),'Worker':f'{len(self.pending_jobs)}/{self.workers}',
            'GPU Queue':str(len(self.ready_jobs)),'Mesh Cache':str(len(self.mesh_cache)),
            'Cache Treffer':str(self.cache_hits),
            'Position':f'{self.x:.1f}, {self.y:.1f}, {height(self.x,self.y):.1f}',
            'Hexagon':f'{scene_axial(self.x,self.y)}',
            'Hex-Anschluesse':', '.join(f'{i}:{p[0]}' for i,p in enumerate(hex_debug_edges(*scene_axial(self.x,self.y)))),
            'Kantenfehler':sum(not p[2] for p in hex_debug_edges(*scene_axial(self.x,self.y))),
            'Aktive Wege':sum(p=='road' for p in hex_debug_ports(*scene_axial(self.x,self.y))),
            'Aktive Fluesse':sum(p=='river' for p in hex_debug_ports(*scene_axial(self.x,self.y))),
            'Furt in Naehe':'Ja' if is_ford(self.x,self.y) else 'Nein',
            'Ziel':f'{tx:.1f}, {ty:.1f}' if tx is not None else '-',
            'A* Status':self.status,
            'NavigationWorker':self.nav_status,
            'A* ms':f'{self.nav_worker_ms:.1f}',
            'Hex-Planung ms':f'{self.nav_hex_ms:.1f}',
            'Lokales A* ms':f'{self.nav_local_ms:.1f}',
            'Glaettung ms':f'{self.nav_smooth_ms:.1f}',
            'Abschnitte':self.nav_segments,
            'Untersuchte Knoten':self.nav_expanded,
            'Wegpunkte':self.nav_waypoints,'Sichtweite':self.vision_range,
            'Sichtwinkel':self.vision_angle,'Hoerweite':self.hearing_range,
            'Geraeusch':self.last_sound,'Lautstaerke':f'{self.last_loudness:.2f}',
            'Blickwinkel':f'{math.degrees(self.look_heading)%360:.0f} Grad',
            'Worker Status':self.perception_state,'Worker ms':f'{self.perception_worker_ms:.1f}',
            'Sichtbare Objekte':len(self.visible_objects),'Geraeuschquelle':self.last_sound_kind,
            'Quelle bekannt':('Ja' if (self.last_sound_kind,round(self.last_sound_position[0]/10),round(self.last_sound_position[1]/10)) in self.known_sound_sources else 'Nein') if self.last_sound_position is not None else '-',
            'Sichtstrahlen':len(self.vision_cache),
            'Freie Sicht':f'{sum(d>=self.vision_range-.01 for _,d in self.vision_cache)}/{len(self.vision_cache)}' if self.vision_cache else '-',
            'Status':self.status,'Version':'0.9.19.1','Spielstand':self.save_message,'Tageszeit':f'{int(self.world_time):02d}:{int((self.world_time%1)*60):02d}', 'Szenariovorlagen':len(SCENARIOS),'_flags':dict(self.debug_flags)}
        try:
            self.monitor_status_q.put_nowait(values)
            if pending_events:self.event_sent_seq=pending_events[-1]['seq']
        except queue.Full:pass

    def on_close(self):
        if self.monitor_process is not None and self.monitor_process.is_alive():
            self.monitor_process.terminate()
            self.monitor_process.join(timeout=0.5)
        pyglet.clock.unschedule(self.load_next)
        pyglet.clock.unschedule(self.update)
        self.executor.shutdown(wait=False,cancel_futures=True)
        self.perception_executor.shutdown(wait=False,cancel_futures=True)
        self.nav_executor.shutdown(wait=False,cancel_futures=True)
        super().on_close()

    def draw_splash(self):
        self.ctx.viewport=(0,0,self.width,self.height)
        self.ctx.clear(.045,.065,.070,1.,depth=1.)
        cx=self.width//2;cy=self.height//2
        for label in (self.splash_title,self.splash_subtitle,self.splash_status,self.splash_progress):
            label.x=cx
        self.splash_title.y=cy+75
        self.splash_subtitle.y=cy+29
        self.splash_status.y=cy-40
        self.splash_progress.y=cy-75
        self.splash_status.text=self.load_stage
        pct=min(100,round(100*self.load_done/max(1,self.load_total)))
        self.splash_progress.text=f'{pct}%  |  {self.load_done} / {self.load_total} Chunks | Worker: {self.workers}'
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func=(moderngl.SRC_ALPHA,moderngl.ONE_MINUS_SRC_ALPHA)
        self.splash_title.draw()
        self.splash_subtitle.draw()
        self.splash_status.draw()
        self.splash_progress.draw()
        bar_width=min(420,max(160,self.width-90))
        fraction=min(1.0,self.load_done/max(1,self.load_total))
        self.progress_back.x=(self.width-bar_width)//2
        self.progress_back.y=self.height//2-116
        self.progress_back.width=bar_width
        self.progress_fill.x=self.progress_back.x+2
        self.progress_fill.y=self.progress_back.y+2
        self.progress_fill.width=max(0,(bar_width-4)*fraction)
        self.progress_back.draw()
        if fraction>0:self.progress_fill.draw()
        self.ctx.disable(moderngl.BLEND)
        self.ctx.enable(moderngl.DEPTH_TEST)

    def camera(self):
        aspect=self.width/max(1,self.height)
        span=145/self.zoom
        proj=ortho(-span*aspect,span*aspect,-span,span,-1200,1200)
        target=np.array([self.camx,self.camy,height(self.camx,self.camy)],dtype=np.float32)
        eye=target+np.array([math.cos(self.yaw)*290,math.sin(self.yaw)*290,290*math.tan(self.camera_pitch)],dtype=np.float32)
        view=look_at(eye,target,np.array([0,0,1],dtype=np.float32))
        return proj@view

    def pick(self,sx,sy):
        inv=np.linalg.inv(self.camera())
        ndcx=2*sx/max(1,self.width)-1;ndcy=2*sy/max(1,self.height)-1
        a=inv@np.array([ndcx,ndcy,-1,1],dtype=np.float32)
        b=inv@np.array([ndcx,ndcy,1,1],dtype=np.float32)
        a=a[:3]/a[3];b=b[:3]/b[3]
        delta=b-a
        if abs(delta[2])<1e-8:return self.x,self.y
        # Heightfield ray intersection via bisection.
        lo,hi=0.,1.
        f0=a[2]-height(float(a[0]),float(a[1]))
        f1=b[2]-height(float(b[0]),float(b[1]))
        if f0*f1>0:return self.x,self.y
        for _ in range(26):
            t=(lo+hi)/2;p=a+delta*t
            f=p[2]-height(float(p[0]),float(p[1]))
            if f*f0>0:lo=t
            else:hi=t
        p=a+delta*(lo+hi)/2
        return float(p[0]),float(p[1])

    def visible_chunk_coords(self):
        """Intersect camera frustum corner rays with a conservative Z slab.

        Terrain heights in this generator stay within about +/- 28 units.
        The extra margin covers tall trees and camera movement.
        """
        inv=np.linalg.inv(self.camera())
        world=[]
        for sx in (-1.0,1.0):
            for sy in (-1.0,1.0):
                near=inv@np.array([sx,sy,-1.,1.],dtype='f4')
                far=inv@np.array([sx,sy,1.,1.],dtype='f4')
                near=near[:3]/near[3]
                far=far[:3]/far[3]
                delta=far-near
                if abs(delta[2])<1e-8:continue
                for z in (-85.,85.):
                    t=(z-near[2])/delta[2]
                    p=near+t*delta
                    world.append((float(p[0]),float(p[1])))
        if not world:
            world=[(self.camx-400,self.camy-400),(self.camx+400,self.camy+400)]
        xmin=min(p[0] for p in world);xmax=max(p[0] for p in world)
        ymin=min(p[1] for p in world);ymax=max(p[1] for p in world)
        i0=math.floor(xmin/CHUNK)-CHUNK_MARGIN
        i1=math.floor(xmax/CHUNK)+CHUNK_MARGIN
        j0=math.floor(ymin/CHUNK)-CHUNK_MARGIN
        j1=math.floor(ymax/CHUNK)+CHUNK_MARGIN
        return {(i,j) for i in range(i0,i1+1) for j in range(j0,j1+1)}

    def upload_chunk(self,payload):
        coord,raw,count=payload
        vbo=self.ctx.buffer(raw)
        vao=self.ctx.vertex_array(self.program,[(vbo,'3f 3f','in_pos','in_color')])
        self.chunks[coord]=(vbo,vao,count)

    def request_navigation(self,x,y):
        self.nav_request_id+=1
        self.nav_active_goal=(x,y)
        self.nav_remaining=None
        self.nav_segments=0
        self.nav_queued=(self.nav_request_id,(self.x,self.y),(x,y),None)
        self.nav_status='Hierarchische Planung'
        self.status='Route wird berechnet ...'
        self.route=[]
        self.move_speed=0.0

    def navigation_tick(self):
        if self.nav_future is not None and self.nav_future.done():
            future=self.nav_future;self.nav_future=None
            try:
                (rid,start,goal,path,reason,elapsed,expanded,remaining,
                 hex_ms,local_ms,smooth_ms)=future.result()
                if rid==self.nav_request_id and self.target==goal:
                    self.nav_worker_ms=elapsed
                    self.nav_expanded=expanded
                    self.nav_waypoints=len(path)
                    self.nav_hex_ms=hex_ms
                    self.nav_local_ms=local_ms
                    self.nav_smooth_ms=smooth_ms
                    if path:
                        # Append rather than replace an active segment.
                        self.route.extend(path)
                        self.nav_segments+=1
                        self.nav_remaining=remaining
                        self.nav_status='Abschnitt bereit'
                        self.status='Laufe zum Ziel'
                    else:
                        self.nav_remaining=None
                        self.nav_status=reason
                        if not self.route:self.status=reason
                # Stale request results are ignored, including continuations.
            except Exception as exc:
                self.nav_status='NavigationWorker-Fehler: '+str(exc)[:100]
                self.nav_remaining=None
                if not self.route:self.status=self.nav_status
        # Prefetch next segment before current path is exhausted.
        if (self.nav_future is None and self.nav_queued is None and
            self.nav_remaining and self.target is not None and
            len(self.route)<=2):
            origin=self.route[-1] if self.route else (self.x,self.y)
            self.nav_queued=(self.nav_request_id,origin,self.target,list(self.nav_remaining))
            self.nav_remaining=None
        if self.nav_future is None and self.nav_queued is not None:
            payload=self.nav_queued
            self.nav_queued=None
            self.nav_started=time.perf_counter()
            self.nav_future=self.nav_executor.submit(navigation_job,payload)
            self.nav_status='Teilroute wird berechnet'

    def cancel_navigation(self):
        self.nav_request_id+=1
        self.nav_queued=None
        self.nav_remaining=None
        self.nav_active_goal=None
        self.nav_status='Abgebrochen'

    def update_enemies(self,dt):
        now=time.perf_counter()
        # Spawn only in the immediate region; limit CPU work and GPU draws.
        ci=math.floor(self.x/110);cj=math.floor(self.y/110)
        for i in range(ci-2,ci+3):
            for j in range(cj-2,cj+3):
                key=(i,j)
                if key in self.enemies or key in self.defeated_enemy_ids:continue
                spawn=enemy_spawn(i,j)
                if spawn is not None:
                    self.enemies[key]={'x':spawn[0],'y':spawn[1],'home':spawn,
                                       'hp':ENEMY_TYPES[enemy_kind(i,j)]['hp'],
                                       'max_hp':ENEMY_TYPES[enemy_kind(i,j)]['hp'],
                                       'kind':enemy_kind(i,j),'last_hit':0.0,'dead':False}
        for key,enemy in list(self.enemies.items()):
            if math.hypot(enemy['x']-self.x,enemy['y']-self.y)>420:
                # Dead enemies remain dead in the session.
                if not enemy['dead']:self.enemies.pop(key)
                continue
            if enemy['dead']:continue
            ex,ey=enemy['x'],enemy['y']
            dist=math.hypot(ex-self.x,ey-self.y)
            # Hearing + sight: alert only when nearby and no terrain occlusion.
            detected=dist<55 or (dist<95 and
                vision_ray_distance(ex,ey,math.atan2(self.y-ey,self.x-ex),dist)>=dist-3)
            if detected and 13<dist<95:
                speed=ENEMY_TYPES[enemy.get('kind','Streuner')]['speed']*dt
                nx=ex+(self.x-ex)/dist*speed
                ny=ey+(self.y-ey)/dist*speed
                if segment_ok((ex,ey),(nx,ny)):
                    enemy['x'],enemy['y']=nx,ny
            if dist<15 and now-enemy['last_hit']>1.4:
                enemy['last_hit']=now
                taken=max(1,ENEMY_TYPES[enemy.get('kind','Streuner')]['damage']-ITEMS[self.equipped_armor][3])
                self.hp=max(0,self.hp-taken)
                self.damage_popups.append((self.x,self.y,24,f'-{taken}',now,(255,100,90,255)))
                self.rpg_message=f'Gegner trifft! HP {self.hp}/{self.hp_max}'
                if self.hp==0:
                    self.rpg_message='Besiegt! Taste H zum Heilen.'
        if now-self.enemy_last_update>1.0:
            self.enemy_last_update=now

    def attack(self):
        now=time.perf_counter()
        if self.hp<=0 or now-self.last_attack<self.attack_cooldown:return
        self.last_attack=now
        self.attack_until=now+.22
        hits=0
        for key,enemy in self.enemies.items():
            if enemy['dead']:continue
            dx=enemy['x']-self.x;dy=enemy['y']-self.y
            dist=math.hypot(dx,dy)
            if dist>self.attack_range:continue
            angle=math.atan2(dy,dx)
            diff=abs((angle-self.facing+math.pi)%math.tau-math.pi)
            if diff>math.radians(85):continue
            damage=self.attack_damage+ITEMS[self.equipped_weapon][2]+(self.level-1)*2
            enemy['hp']-=damage;hits+=1
            self.damage_popups.append((enemy['x'],enemy['y'],20,
                                       f'-{damage}',now,(255,230,110,255)))
            if enemy['hp']<=0:
                enemy['dead']=True
                self.defeated_enemy_ids.add(key)
                self.enemy_kills+=1
                drop=loot_roll(*key)
                self.loot[key]={'x':enemy['x'],'y':enemy['y'],'item':drop}
                self.add_xp(ENEMY_TYPES[enemy.get('kind','Streuner')]['xp'])
                self.log_event('Kampf',f"{enemy.get('kind','Streuner')} besiegt | Beute: {drop}")
        self.rpg_message=f'Angriff: {hits} Treffer'

    def add_xp(self,amount):
        self.xp+=amount
        self.xp_total+=amount
        while self.xp>=self.xp_next:
            self.xp-=self.xp_next
            self.level+=1
            self.hp_max+=12
            self.hp=min(self.hp_max,self.hp+12)
            self.xp_next=int(self.xp_next*1.35+20)
            self.rpg_message=f'LEVEL UP! Stufe {self.level}'
            self.log_event('Level',f'Stufe {self.level} erreicht')

    def equip_item(self,index):
        if not 0<=index<len(self.inventory):return
        item=self.inventory[index]
        category=ITEMS[item][0]
        if category=='Waffe':self.equipped_weapon=item
        elif category=='Ruestung':self.equipped_armor=item
        else:return
        self.rpg_message=f'Ausgeruestet: {item}'

    def pickup(self):
        """Collect all nearby loot; 3 gameplay meters equal 18 world units."""
        radius=18.0  # 3 gameplay meters at 6 world units per meter
        nearby_loot=[(key,item) for key,item in self.loot.items()
                     if math.hypot(item['x']-self.x,item['y']-self.y)<=radius]
        if not nearby_loot:
            self.rpg_message='Keine Beute innerhalb von 3 m'
            return 0
        for key,item in nearby_loot:
            self.inventory.append(item['item'])
            del self.loot[key]
        count=len(nearby_loot)
        self.rpg_message=f'{count} Gegenstand'+('' if count==1 else 'e')+' aufgehoben'
        return count

    def draw_rpg(self):
        # Bounded enemy geometry: 2 crossed upright triangles per enemy.
        count=0
        for enemy in self.enemies.values():
            if enemy['dead']:continue
            x,y=enemy['x'],enemy['y']
            if math.hypot(x-self.camx,y-self.camy)>320:continue
            z=height(x,y)
            points=((x-3,y,z),(x+3,y,z),(x,y,z+15),
                    (x,y-3,z),(x,y+3,z),(x,y,z+15))
            data=[]
            for px,py,pz in points:data.extend((px,py,pz,.65,.16,.13))
            self.enemy_buffer.write(np.asarray(data,dtype='f4').tobytes())
            self.enemy_vao.render(moderngl.TRIANGLES,vertices=6)
            count+=1
            if count>=80:break
        for item in self.loot.values():
            x,y=item['x'],item['y']
            if math.hypot(x-self.camx,y-self.camy)>320:continue
            z=height(x,y)+2
            data=[]
            for px,py,pz in ((x-2,y,z),(x+2,y,z),(x,y,z+6)):
                data.extend((px,py,pz,.9,.78,.15))
            self.enemy_buffer.write(np.asarray(data,dtype='f4').tobytes())
            self.enemy_vao.render(moderngl.TRIANGLES,vertices=3)

    def draw_combat_overlay(self):
        """Small HP bars and floating damage values, no terrain rebuild."""
        now=time.perf_counter()
        for enemy in self.enemies.values():
            if enemy['dead']:continue
            x,y=enemy['x'],enemy['y']
            if math.hypot(x-self.camx,y-self.camy)>300:continue
            pos=self.debug_project(x,y,height(x,y)+20)
            if pos is None:continue
            px,py=pos
            if not (-40<px<self.width+40 and -30<py<self.height+40):continue
            fraction=max(0.,min(1.,enemy['hp']/max(1,enemy.get('max_hp',55))))
            pyglet.shapes.Rectangle(px-18,py+7,36,5,color=(50,35,35)).draw()
            if fraction>0:
                pyglet.shapes.Rectangle(px-17,py+8,34*fraction,3,color=(200,50,45)).draw()
        active=[]
        for x,y,z,text,started,color in self.damage_popups:
            age=now-started
            if age>=.85:continue
            active.append((x,y,z,text,started,color))
            pos=self.debug_project(x,y,height(x,y)+z+age*12)
            if pos is None:continue
            px,py=pos
            if -40<px<self.width+40 and -40<py<self.height+40:
                alpha=int(255*(1-age/.85))
                pyglet.text.Label(text,x=int(px),y=int(py),anchor_x='center',
                    font_size=13,color=(color[0],color[1],color[2],alpha)).draw()
        self.damage_popups=active[-100:]

    def pick_enemy(self,sx,sy):
        """Pick nearest projected enemy body, with depth-safe screen radius."""
        selected=None;best=1e9
        for eid,enemy in self.enemies.items():
            if enemy['dead']:continue
            x,y=enemy['x'],enemy['y']
            if math.hypot(x-self.x,y-self.y)>350:continue
            point=self.debug_project(x,y,height(x,y)+9)
            if point is None:continue
            d=math.hypot(point[0]-sx,point[1]-sy)
            if d<max(13.,13*self.zoom) and d<best:
                best=d;selected=eid
        return selected

    def combat_tick(self):
        if self.combat_target is None:return
        enemy=self.enemies.get(self.combat_target)
        if enemy is None or enemy['dead'] or self.hp<=0:
            self.combat_target=None
            self.cancel_navigation()
            self.route=[];self.target=None
            return
        ex,ey=enemy['x'],enemy['y']
        dist=math.hypot(ex-self.x,ey-self.y)
        now=time.perf_counter()
        if dist<=self.attack_range-1:
            if self.route or self.target is not None:
                self.cancel_navigation();self.route=[];self.target=None
                self.move_speed=0.
            if dist>.01:
                target_angle=math.atan2(ey-self.y,ex-self.x)
                delta=(target_angle-self.facing+math.pi)%math.tau-math.pi
                self.facing+=delta*min(1.,.25)
            if abs((math.atan2(ey-self.y,ex-self.x)-self.facing+math.pi)%math.tau-math.pi)<.35:
                self.attack()
        elif now-self.combat_last_repath>.65:
            destination=(ex,ey)
            if self.combat_last_destination is None or math.dist(destination,self.combat_last_destination)>5 or not self.route:
                # Stop just short of the enemy's collision center.
                if dist>1:
                    approach=(ex-(ex-self.x)/dist*12,ey-(ey-self.y)/dist*12)
                    self.set_target(*approach)
                    self.combat_last_destination=destination
                    self.combat_last_repath=now

    def cancel_combat(self):
        self.combat_target=None
        self.combat_last_destination=None

    def update(self,dt):
        self.monitor_tick()
        if self.loading:return
        self.perception_tick()
        self.navigation_tick()
        dt=min(.05,dt)
        self.combat_tick()
        self.enemy_accum+=dt
        if self.enemy_accum>=.10:
            self.update_enemies(self.enemy_accum)
            self.enemy_accum=0.0
        turn=int(self.keys[key.E] or self.keys[key.RIGHT])-int(self.keys[key.Q] or self.keys[key.LEFT])
        self.yaw+=turn*dt*1.3
        mx=int(self.keys[key.D])-int(self.keys[key.A]);my=int(self.keys[key.S])-int(self.keys[key.W])
        old=(self.x,self.y)
        desired=0.0
        direction=None
        if mx or my:
            self.cancel_combat()
            if self.target is not None or self.nav_queued is not None:
                self.cancel_navigation()
            self.route=[];self.target=None
            n=math.hypot(mx,my);ca,sa=math.cos(self.yaw),math.sin(self.yaw)
            direction=((ca*mx+sa*my)/n,(-sa*mx+ca*my)/n)
            desired=48.0*(1.7 if self.keys[key.LSHIFT] or self.keys[key.RSHIFT] else 1.0)
        elif self.route:
            # Drop reached waypoints before choosing the current heading.
            while self.route and math.dist((self.x,self.y),self.route[0])<.8:
                self.route.pop(0)
            if self.route:
                tx,ty=self.route[0];d=math.hypot(tx-self.x,ty-self.y)
                direction=((tx-self.x)/d,(ty-self.y)/d)
                # Slow near final destination, not at every intermediate waypoint.
                remaining=d if len(self.route)==1 else 100.0
                desired=min(48.0,math.sqrt(max(0,2*105*remaining)))
        acceleration=100.0 if desired>self.move_speed else 135.0
        self.move_speed+=(max(-acceleration*dt,min(acceleration*dt,desired-self.move_speed)))
        if direction is not None and self.move_speed>.05:
            dx,dy=direction[0]*self.move_speed*dt,direction[1]*self.move_speed*dt
            if mx or my:
                if segment_ok((self.x,self.y),(self.x+dx,self.y)):self.x+=dx
                if segment_ok((self.x,self.y),(self.x,self.y+dy)):self.y+=dy
            else:
                nx,ny=self.x+dx,self.y+dy
                if segment_ok((self.x,self.y),(nx,ny)):
                    self.x,self.y=nx,ny
                else:
                    self.route=[]
                    if self.target is not None:
                        self.request_navigation(*self.target)
                        self.nav_status='Hindernis erkannt: Umweg wird berechnet'
                    else:self.status='Weg blockiert'
            moved=math.dist(old,(self.x,self.y))
            self.is_moving=moved>.001
            if self.is_moving:
                target_angle=math.atan2(self.y-old[1],self.x-old[0])
                delta=(target_angle-self.facing+math.pi)%(2*math.pi)-math.pi
                self.facing+=delta*min(1,dt*12)
                self.walk_phase+=moved*.35
            else:self.move_speed=0.0
        else:
            self.is_moving=False
            if not self.route:self.move_speed=0.0
        if self.holding and time.perf_counter()-self.retarget>.28:
            tx,ty=self.pick(*self.pointer)
            if self.target is None or math.dist((tx,ty),self.target)>14:
                self.set_target(tx,ty)
            self.retarget=time.perf_counter()
        blend=1-math.exp(-6.5*dt)
        self.camx+=(self.x-self.camx)*blend;self.camy+=(self.y-self.camy)*blend
        self.camera_velocity=((self.camx-self.last_camera[0])/max(dt,.001),
                              (self.camy-self.last_camera[1])/max(dt,.001))
        self.last_camera=(self.camx,self.camy)
        self.update_look(dt)
        self.world_time=(self.world_time+dt*24/(self.day_cycle_minutes*60))%24
        now=time.perf_counter()
        # Low-frequency environmental events, no audio playback yet.
        if now-self.world_sound_last>12.0:
            self.world_sound_last=now
            sources=world_sound_sources(self.x,self.y,self.hearing_range)
            if sources:
                index=int(now//12)%len(sources)
                kind,sx,sy,loud=sources[index]
                self.emit_sound(sx,sy,loud,kind)
        if now-self.object_scan_last>.5:
            self.object_scan_last=now
            self.visible_objects=[]
            for kind,ox,oy,r,size in nearby(self.x,self.y,self.vision_range):
                dist=math.hypot(ox-self.x,oy-self.y)
                theta=math.atan2(oy-self.y,ox-self.x)
                delta=abs((theta-self.look_heading+math.pi)%math.tau-math.pi)
                if delta>math.radians(self.vision_angle)/2:continue
                if self.vision_cache:
                    near=min(self.vision_cache,key=lambda ray:abs((ray[0]-theta+math.pi)%math.tau-math.pi))
                    if dist>near[1]+6:continue
                self.visible_objects.append((kind,round(dist,1)))
                object_id=object_identity(ox,oy)
                if object_id not in self.discovered_object_ids:
                    self.discovered_object_ids.add(object_id)
            # One notification per new landscape region rather than per prop.
            region=(math.floor(self.x/240),math.floor(self.y/240))
            if region not in self.discovered_regions:
                self.discovered_regions.add(region)
                self.log_event('Entdeckung',f'Neuer Landschaftsbereich {region[0]}:{region[1]}')

    def set_target(self,x,y):
        if math.hypot(x-self.x,y-self.y)>950:
            self.status='Ziel zu weit entfernt'
            return
        # Validation and A* both run in the worker; no synchronous terrain scan.
        self.target=(x,y)
        self.request_navigation(x,y)

    def drink_potion(self):
        if self.hp>=self.hp_max:
            self.rpg_message='Lebenspunkte bereits voll'
            return False
        if 'Heiltrank' not in self.inventory:
            self.rpg_message='Kein Heiltrank im Inventar'
            return False
        self.inventory.remove('Heiltrank')
        self.hp=min(self.hp_max,self.hp+40)
        self.rpg_message=f'Heiltrank benutzt | HP {self.hp}/{self.hp_max}'
        return True

    def tooltip_item_at(self,x,y):
        """Return item under mouse and whether it is an equipment slot."""
        if self.drag_item_index is not None:
            return None
        if self.inventory_visible:
            for index,sx,sy,sw,sh in self.inventory_slots():
                if sx<=x<=sx+sw and sy<=y<=sy+sh and index<len(self.inventory):
                    return self.inventory[index]
        if self.character_visible:
            for category,(sx,sy,sw,sh) in self.equipment_slots().items():
                if sx<=x<=sx+sw and sy<=y<=sy+sh:
                    return self.equipped_weapon if category=='Waffe' else self.equipped_armor
        return None

    def tooltip_lines(self,item):
        """Comparison uses actual equipped values, never base attack stats."""
        category,rarity,attack,armor=ITEMS[item]
        lines=[item,f'{category} | {rarity}']
        if category=='Waffe':
            equipped=self.equipped_weapon
            current=ITEMS[equipped][2]
            delta=attack-current
            lines.extend([f'Angriffsbonus: +{attack}',f'Ausgeruestet: {equipped} (+{current})',
                          f'Vergleich: {delta:+d} Angriff'])
        elif category=='Ruestung':
            equipped=self.equipped_armor
            current=ITEMS[equipped][3]
            delta=armor-current
            lines.extend([f'Ruestungswert: +{armor}',f'Ausgeruestet: {equipped} (+{current})',
                          f'Vergleich: {delta:+d} Ruestung'])
        else:
            lines.extend(['Heilt bis zu 40 Lebenspunkte','Mit H oder HUD-Trank verwenden'])
        return lines

    def draw_item_tooltip(self):
        if not (self.inventory_visible or self.character_visible):return
        mx,my=self.sheet_mouse
        item=self.tooltip_item_at(mx,my)
        if item is None:return
        lines=self.tooltip_lines(item)
        box_w=300;line_h=20;box_h=14+len(lines)*line_h
        bx=max(5,min(mx+18,self.width-box_w-5))
        by=max(62,min(my+14,self.height-box_h-5))
        pyglet.shapes.Rectangle(bx,by,box_w,box_h,color=(109,89,58)).draw()
        pyglet.shapes.Rectangle(bx+2,by+2,box_w-4,box_h-4,color=(20,23,30)).draw()
        category,rarity,attack,armor=ITEMS[item]
        for index,line in enumerate(lines):
            color=RARITY_COLORS[rarity] if index==0 else (222,218,204,255)
            if line.startswith('Vergleich:'):
                delta=(attack-ITEMS[self.equipped_weapon][2]) if category=='Waffe' else (
                    armor-ITEMS[self.equipped_armor][3] if category=='Ruestung' else 0)
                color=(112,225,140,255) if delta>0 else (238,110,105,255) if delta<0 else (210,210,210,255)
            pyglet.text.Label(line,x=int(bx+11),y=int(by+box_h-23-index*line_h),
                              font_size=10,color=color).draw()

    def sheet_layout(self):
        """Character and inventory panels; positions in bottom-left coordinates."""
        margin=12
        width=min(300,max(210,(self.width-3*margin)//2))
        top=self.height-42
        height=min(440,max(260,self.height-145))
        if self.width>=2*width+3*margin:
            char_x=margin
            inv_x=self.width-margin-width
        else:
            char_x=margin
            inv_x=margin
            height=min(height,max(200,(self.height-130)//2))
        char_y=max(65,top-height)
        inv_y=char_y if self.width>=2*width+3*margin else max(65,char_y-height-8)
        return {'character':(char_x,char_y,width,height),
                'inventory':(inv_x,inv_y,width,height)}

    def inventory_slots(self):
        x,y,w,h=self.sheet_layout()['inventory']
        gap=5;columns=5;size=max(26,min(48,(w-28-(columns-1)*gap)//columns))
        rows=max(1,int((h-92)//(size+gap)))
        slots=[]
        for index in range(min(len(self.inventory),rows*columns)):
            col=index%columns;row=index//columns
            sx=x+12+col*(size+gap)
            sy=y+h-84-(row+1)*(size+gap)
            slots.append((index,sx,sy,size,size))
        return slots

    def equipment_slots(self):
        x,y,w,h=self.sheet_layout()['character']
        size=min(76,max(52,w//4))
        return {'Waffe':(x+26,y+h-175,size,size),
                'Ruestung':(x+w-26-size,y+h-175,size,size)}

    def sheet_hit(self,x,y):
        """Consume clicks over panels; begin dragging from an inventory slot."""
        layouts=self.sheet_layout()
        if self.inventory_visible:
            ix,iy,iw,ih=layouts['inventory']
            if ix<=x<=ix+iw and iy<=y<=iy+ih:
                for index,sx,sy,sw,sh in self.inventory_slots():
                    if sx<=x<=sx+sw and sy<=y<=sy+sh:
                        self.drag_item_index=index
                        self.drag_pointer=(x,y)
                        return True
                return True
        if self.character_visible:
            cx,cy,cw,ch=layouts['character']
            if cx<=x<=cx+cw and cy<=y<=cy+ch:return True
        return False

    def sheet_release(self,x,y):
        index=self.drag_item_index
        self.drag_item_index=None
        if index is None or index>=len(self.inventory):return False
        item=self.inventory[index]
        if not self.character_visible:return False
        for category,(sx,sy,sw,sh) in self.equipment_slots().items():
            if sx<=x<=sx+sw and sy<=y<=sy+sh:
                if ITEMS[item][0]!=category:
                    self.rpg_message=f'{item} passt nicht in {category}-Slot'
                    return False
                self.equip_item(index)
                return True
        return False

    def draw_sheets(self):
        """Diablo-inspired dark panels; items remain in inventory after equip."""
        layout=self.sheet_layout()
        def text(value,x,y,size=10,color=(230,218,192,255),anchor='left'):
            pyglet.text.Label(str(value),x=int(x),y=int(y),font_size=size,
                              anchor_x=anchor,color=color).draw()
        def frame(x,y,w,h,title):
            pyglet.shapes.Rectangle(x,y,w,h,color=(29,27,30)).draw()
            pyglet.shapes.Rectangle(x,y+h-36,w,36,color=(75,57,46)).draw()
            text(title,x+12,y+h-25,14,(247,216,160,255))
        if self.character_visible:
            x,y,w,h=layout['character']
            frame(x,y,w,h,'CHARAKTER  [C]')
            text(f'Stufe {self.level}  |  XP {self.xp}/{self.xp_next}',x+14,y+h-59)
            text(f'HP {self.hp}/{self.hp_max}',x+14,y+h-79)
            text(f'Angriff {self.attack_damage+ITEMS[self.equipped_weapon][2]+(self.level-1)*2}',x+14,y+74)
            text(f'Ruestung {ITEMS[self.equipped_armor][3]}',x+14,y+55)
            for category,(sx,sy,sw,sh) in self.equipment_slots().items():
                pyglet.shapes.Rectangle(sx,sy,sw,sh,color=(95,81,64)).draw()
                pyglet.shapes.Rectangle(sx+3,sy+3,sw-6,sh-6,color=(42,42,45)).draw()
                item=self.equipped_weapon if category=='Waffe' else self.equipped_armor
                text('W' if category=='Waffe' else 'R',sx+sw/2,sy+sh/2,20,
                     RARITY_COLORS[ITEMS[item][1]],'center')
                text(category,sx+sw/2,sy-16,9,anchor='center')
                text(item,sx+sw/2,sy-31,8,anchor='center')
        if self.inventory_visible:
            x,y,w,h=layout['inventory']
            frame(x,y,w,h,'INVENTAR  [I]')
            text('Gegenstand ziehen und auf Ausruestung ablegen',x+10,y+h-56,8)
            text(f'{len(self.inventory)} Gegenstaende',x+10,y+h-72,9)
            for index,sx,sy,sw,sh in self.inventory_slots():
                item=self.inventory[index]
                category,rarity,attack,armor=ITEMS[item]
                pyglet.shapes.Rectangle(sx,sy,sw,sh,color=(99,84,64)).draw()
                pyglet.shapes.Rectangle(sx+2,sy+2,sw-4,sh-4,color=(39,42,46)).draw()
                symbol='W' if category=='Waffe' else 'R' if category=='Ruestung' else '+'
                text(symbol,sx+sw/2,sy+sh/2,16,RARITY_COLORS[rarity],'center')
                if item in (self.equipped_weapon,self.equipped_armor):
                    text('E',sx+sw-8,sy+sh-12,8,(140,235,140,255),'center')
            if self.drag_item_index is not None and self.drag_item_index<len(self.inventory):
                item=self.inventory[self.drag_item_index]
                mx,my=self.drag_pointer
                text(item,mx+10,my+12,10,RARITY_COLORS[ITEMS[item][1]])

    def hud_layout(self):
        """Responsive lower action bar, coordinates in Pyglet window pixels."""
        gap=7
        button=43 if self.width>=650 else 35
        total=6*button+5*gap
        left=max(8,(self.width-total)//2)
        return [(name,left+i*(button+gap),7,button,button)
                for i,name in enumerate(('character','inventory','pickup','potion','save','load'))]

    def hud_click(self,x,y):
        for name,bx,by,bw,bh in self.hud_layout():
            if bx<=x<=bx+bw and by<=y<=by+bh:
                if name=='character':self.character_visible=not self.character_visible
                elif name=='inventory':self.inventory_visible=not self.inventory_visible
                elif name=='pickup':self.pickup()
                elif name=='potion':self.drink_potion()
                elif name=='save':self.save_game()
                elif name=='load':self.load_game()
                return True
        # The whole lower HUD is UI, never a movement destination.
        return y<=58

    def draw_bottom_hud(self):
        """Simple GPU-friendly 2D HUD, no new textures or dependencies."""
        w,h=self.width,self.height
        bar_h=59
        pyglet.shapes.Rectangle(0,0,w,bar_h,color=(21,27,34)).draw()
        pyglet.shapes.Rectangle(0,bar_h-2,w,2,color=(117,98,65)).draw()
        # Health and XP remain visible regardless of debug settings.
        if w>=640:
            meter_w=min(175,max(90,(w-440)//3))
        else:
            meter_w=max(65,(w-210)//3)
        health_x=12
        xp_x=max(12,w-meter_w-12)
        def meter(x,y,width,value,maximum,color):
            fraction=max(0.0,min(1.0,value/max(1,maximum)))
            pyglet.shapes.Rectangle(x,y,width,12,color=(51,54,58)).draw()
            if fraction>0:
                pyglet.shapes.Rectangle(x+1,y+1,max(1,(width-2)*fraction),10,color=color).draw()
        meter(health_x,23,meter_w,self.hp,self.hp_max,(184,43,49))
        meter(xp_x,23,meter_w,self.xp,self.xp_next,(58,121,209))
        def label(text,x,y,size=10,color=(239,232,217,255),anchor='left'):
            pyglet.text.Label(text,x=int(x),y=int(y),font_size=size,
                              anchor_x=anchor,color=color).draw()
        label('HP',health_x,42,10)
        label(f'{self.hp}/{self.hp_max}',health_x+meter_w/2,26,9,anchor='center')
        label('XP',xp_x,42,10)
        label(f'{self.xp}/{self.xp_next}',xp_x+meter_w/2,26,9,anchor='center')
        # Level indicator sits between the meters and action buttons when wide.
        if w>=820:
            label(f'STUFE {self.level}',health_x+meter_w+17,29,11,(238,199,110,255))
        else:
            label(f'LV {self.level}',w/2,52,10,(238,199,110,255),'center')
        symbols={'character':'C','inventory':'I','pickup':'F','potion':'H','save':'S','load':'L'}
        captions={'character':'Charakter','inventory':'Inventar','pickup':'Sammeln','potion':'Trank','save':'Speichern','load':'Laden'}
        colors={'character':(105,76,105),'inventory':(66,98,112),'pickup':(112,92,45),'potion':(133,40,65),'save':(61,108,79),'load':(102,84,57)}
        for name,x,y,bw,bh in self.hud_layout():
            pyglet.shapes.Rectangle(x,y,bw,bh,color=(116,107,89)).draw()
            pyglet.shapes.Rectangle(x+2,y+2,bw-4,bh-4,color=colors[name]).draw()
            label(symbols[name],x+bw/2,y+bh*.42,17,(255,248,218,255),'center')
            if name=='potion':
                label(str(self.inventory.count('Heiltrank')),x+bw-7,y+bh-14,9,(255,240,190,255),'center')
            if w>=750:
                label(captions[name],x+bw/2,y+4,7,(230,224,206,255),'center')

    def on_mouse_press(self,x,y,button,modifiers):
        self.sheet_mouse=(x,y)
        if button==mouse.LEFT and self.sheet_hit(x,y):
            self.holding=False
            return
        if button==mouse.LEFT and self.hud_click(x,y):
            self.holding=False
            return
        if button==mouse.LEFT:
            enemy_id=self.pick_enemy(x,y)
            if enemy_id is not None:
                self.combat_target=enemy_id
                self.combat_flash_started=time.perf_counter()
                self.combat_last_repath=-10.
                self.combat_last_destination=None
                self.holding=False
                self.cancel_navigation();self.route=[];self.target=None
                self.combat_tick()
                return
            self.cancel_combat()
            destination=self.pick(x,y)
            self.click_flash_position=destination
            self.click_flash_started=time.perf_counter()
            self.holding=True;self.pointer=(x,y);self.set_target(*destination)
        elif button==mouse.RIGHT:
            self.cancel_combat()
            self.cancel_navigation()
            self.route=[];self.target=None;self.holding=False;self.status='Stopp'
    def on_mouse_release(self,x,y,button,modifiers):
        if button==mouse.LEFT:
            self.sheet_release(x,y)
            self.holding=False
    def on_mouse_motion(self,x,y,dx,dy):
        self.sheet_mouse=(x,y)

    def on_mouse_drag(self,x,y,dx,dy,buttons,modifiers):
        self.sheet_mouse=(x,y)
        if buttons & mouse.MIDDLE:
            # Horizontal drag rotates the camera; upward drag raises its angle.
            self.yaw=(self.yaw-dx*0.006)%(2*math.pi)
            self.camera_pitch=max(math.radians(15),min(math.radians(70),
                                  self.camera_pitch+dy*0.004))
            return
        if self.drag_item_index is not None:
            self.drag_pointer=(x,y)
            return
        if buttons&mouse.LEFT and self.holding and y>58:
            # Do not let an open debug menu interrupt an active drag.
            self.pointer=(x,y)
    def on_mouse_scroll(self,x,y,scroll_x,scroll_y):
        self.zoom=max(.55,min(2.7,self.zoom*(1.1**scroll_y)))
    def on_key_press(self,symbol,modifiers):
        if symbol==key.F5:
            self.save_game();return
        if symbol==key.F9:
            self.load_game();return
        if symbol==key.SPACE:
            self.attack();return
        if symbol==key.I:
            self.inventory_visible=not self.inventory_visible;return
        if symbol==key.C:
            self.character_visible=not self.character_visible;return
        if symbol==key.F:
            self.pickup();return
        if symbol==key.H:
            self.drink_potion();return
        if self.inventory_visible and key._1<=symbol<=key._9:
            self.equip_item(symbol-key._1)
            return
        if symbol==key.F12:
            self.toggle_monitor()
            return
        if symbol==key.R:
            self.cancel_combat()
            self.x=self.y=self.camx=self.camy=0.;self.yaw=math.pi/4;self.zoom=1.
            self.cancel_navigation()
            self.route=[];self.target=None;self.move_speed=0.0
            if self.hp==0:self.hp=self.hp_max

    def on_draw(self):
        if self.loading:
            self.draw_splash()
            return
        start=time.perf_counter()
        self.ctx.viewport=(0,0,self.width,self.height)
        self.ctx.clear(.67,.78,.84,1.,depth=1.)
        mvp=self.camera()
        self.program['mvp'].write(mvp.T.astype('f4').tobytes())
        sun_phase=(self.world_time-6)/24*math.tau
        sunlight=max(0.,math.sin(sun_phase))
        self.program['daylight'].value=float(sunlight)
        self.program['day_brightness'].value=float(self.day_brightness/100.0)
        self.program['night_brightness'].value=float(self.night_brightness/100.0)
        self.program['sun_direction'].value=(float(math.cos(sun_phase)*.7),.35,float(.2+sunlight))
        self.program['world_seconds'].value=float(time.perf_counter()%10000)
        self.program['player_light_pos'].value=(float(self.x),float(self.y))
        self.program['player_light_dir'].value=(float(math.cos(self.look_heading)),float(math.sin(self.look_heading)))
        self.program['player_light_range'].value=float(self.vision_range)
        self.program['player_light_cos_half'].value=float(math.cos(math.radians(self.vision_angle)*.5))
        required=self.visible_chunk_coords()
        # Add a small predictive fringe in the current camera travel direction.
        vx,vy=self.camera_velocity
        if math.hypot(vx,vy)>8:
            dx=1 if vx>8 else -1 if vx< -8 else 0
            dy=1 if vy>8 else -1 if vy< -8 else 0
            required|={(i+dx,j+dy) for i,j in required}
        # Reuse GPU buffers for unchanged chunks; release only those far away.
        for coord in list(self.chunks):
            if coord not in required:
                vbo,vao,n=self.chunks.pop(coord)
                vao.release();vbo.release()
        pending=self.stream_chunks(required)
        draw_start=time.perf_counter()
        self.riverbed_texture.use(location=9)
        for unit,texture in enumerate(self.sprite_textures,start=4):
            texture.use(location=unit)
        for unit,texture in enumerate(self.terrain_textures):
            texture.use(location=unit)
        self.hero_texture.use(location=8)
        self.program['sprite_yaw'].value=float(self.yaw)
        self.program['use_terrain_tiles'].value=1
        for coord in required:
            if coord not in self.chunks:continue
            vbo,vao,n=self.chunks[coord]
            vao.render(moderngl.LINES if self.debug_flags['wireframe'] else moderngl.TRIANGLES,vertices=n)
        self.program['use_terrain_tiles'].value=0
        self.render_ms=(time.perf_counter()-draw_start)*1000
        self.visible_chunks=len(required)
        self.draw_rpg()
        # Directional hero sprite; one camera-facing quad, no character boxes.
        z=height(self.x,self.y)
        # Facing relative to camera, 8 sectors, atlas order front -> right -> back.
        direction=(self.facing-self.yaw)%(2*math.pi)
        sector=int((direction+math.pi/8)/(math.pi/4))%8
        # 8 columns = verified facing directions; 4 rows = walking poses.
        # Preserve the previously validated left-up direction flip (sector 5).
        frame = int(self.walk_phase * 2.0 / math.pi) % 4 if self.is_moving else 0
        col=sector
        u0=col/8.0;u1=(col+1)/8.0
        if sector == 5:
            u0,u1=u1,u0
        v0=(3-frame)/4.0;v1=(4-frame)/4.0
        bob=abs(math.sin(self.walk_phase))*0.55 if self.is_moving else 0.0
        if time.perf_counter()<self.attack_until:bob+=1.0
        # Existing vertex shader expands the negative-material quad horizontally.
        # Marker -5.125 yields material 5 and scale 1 in the shader.
        verts=[]
        for u,v in ((u0,v0),(u1,v0),(u1,v1),(u0,v0),(u1,v1),(u0,v1)):
            verts.extend((self.x,self.y,z+bob+(v-v0)/(v1-v0)*29.0,-5.125,u,v))
        data=np.asarray(verts,dtype='f4')
        self.player_buffer.write(data.tobytes())
        # Alpha-cutout sprite with normal scene depth.
        self.player_vao.render(moderngl.TRIANGLES,vertices=6)
        # Red enemy selection flash, follows the moving enemy for 0.65 s.
        age=time.perf_counter()-self.combat_flash_started
        if self.combat_target is not None and 0<=age<self.combat_flash_duration:
            enemy=self.enemies.get(self.combat_target)
            if enemy is not None and not enemy['dead']:
                tx,ty=enemy['x'],enemy['y']
                intensity=max(.20,1.-age/self.combat_flash_duration*.8)
                ring=[]
                for k in range(32):
                    a=k*math.tau/32;b=(k+1)*math.tau/32
                    for angle,radius in ((a,5),(a,6.4),(b,6.4),(a,5),(b,6.4),(b,5)):
                        xx=tx+math.cos(angle)*radius;yy=ty+math.sin(angle)*radius
                        ring.extend((xx,yy,height(xx,yy)+.65,intensity,.08,.06))
                self.enemy_buffer.write(np.asarray(ring,dtype='f4').tobytes())
                self.enemy_vao.render(moderngl.TRIANGLES,vertices=len(ring)//6)
        # Gameplay click flash is always shown briefly, even when the
        # permanent debug target marker is disabled.
        flash_age=time.perf_counter()-self.click_flash_started
        flashing=(self.click_flash_position is not None
                  and 0.0<=flash_age<self.click_flash_duration)
        marker_position=(self.click_flash_position if flashing else
                         self.target if self.show_target else None)
        if marker_position is not None:
            tx,ty=marker_position
            marker=[]
            for k in range(32):
                a=k*math.tau/32;b=(k+1)*math.tau/32
                for angle,radius in ((a,3.5),(a,4.6),(b,4.6),(a,3.5),(b,4.6),(b,3.5)):
                    xx=tx+math.cos(angle)*radius;yy=ty+math.sin(angle)*radius
                    # Fade by color intensity; no extra OpenGL state changes.
                    intensity=(1.0-0.72*flash_age/self.click_flash_duration) if flashing else 1.0
                    marker.extend((xx,yy,height(xx,yy)+.45,
                                   intensity,.85*intensity,.18*intensity))
            md=np.asarray(marker,dtype='f4')
            self.player_buffer.write(md.tobytes())
            self.player_vao.render(moderngl.TRIANGLES,vertices=len(marker)//6)
        if self.click_flash_position is not None and not flashing:
            self.click_flash_position=None
        # HUD via pyglet; GPU terrain is independent of HUD rendering.
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func=(moderngl.SRC_ALPHA,moderngl.ONE_MINUS_SRC_ALPHA)
        self.draw_combat_overlay()
        self.rpg_label.text=f'Lv {self.level} XP {self.xp}/{self.xp_next} | HP {self.hp}/{self.hp_max} | Kills {self.enemy_kills} | {self.rpg_message}'
        self.rpg_label.draw()
        self.draw_sheets()
        self.draw_item_tooltip()
        self.draw_bottom_hud()
        self.label.y=self.height-12
        elapsed=(time.perf_counter()-start)*1000
        self.frame_ms=elapsed
        self.fps_frames+=1
        fps_now=time.perf_counter()
        fps_interval=fps_now-self.fps_last
        if fps_interval>=0.5:
            self.fps=self.fps_frames/fps_interval
            self.fps_frames=0
            self.fps_last=fps_now
        self.label.text=f'DiabloClone GPU 0.9.19.1 | {self.fps:.0f} FPS | CPU {elapsed:.1f}ms | Upload {self.upload_ms:.1f}ms | Draw {self.render_ms:.1f}ms | Chunks {self.visible_chunks} | {self.status}'
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func=(moderngl.SRC_ALPHA,moderngl.ONE_MINUS_SRC_ALPHA)
        # All telemetry is sent to the external monitor.
        self.draw_debug()
        if pending:
            self.stream_status.text=f'Chunks {pending} | Worker {len(self.pending_jobs)}/{self.workers} | GPU-Queue {len(self.ready_jobs)} | Cache {len(self.mesh_cache)} / Treffer {self.cache_hits}'
            # Streaming status is displayed in the monitor window.
        if self.fade_start is not None:
            fraction=(time.perf_counter()-self.fade_start)/self.fade_duration
            if fraction>=1:
                self.fade_start=None
            else:
                self.fade_cover.width=self.width
                self.fade_cover.height=self.height
                self.fade_cover.opacity=max(0,min(255,int(255*(1-fraction))))
                self.fade_cover.draw()
        self.ctx.disable(moderngl.BLEND)
        self.ctx.enable(moderngl.DEPTH_TEST)



# Debug overlay 0.9.19.1. Does not alter terrain, pathfinding or chunks.
HEX_EDGE_COLORS = {
    'wild': (55, 220, 105), 'road': (184, 126, 66),
    'river': (65, 145, 255), 'cliff': (150, 150, 150),
}


def hex_debug_ports(q, r):
    template = scenario_for(q, r)
    return tuple(template[1]) if template is not None else scenario_ports(q, r)


def hex_debug_edges(q, r):
    ports = hex_debug_ports(q, r)
    results = []
    for d, (dq, dr) in enumerate(HEX_DIRS):
        opposite = hex_debug_ports(q+dq, r+dr)[(d+3) % 6]
        results.append((ports[d], opposite, ports[d] == opposite))
    return tuple(results)


def draw_hex_debug(self):
    if not self.debug_flags.get('hex_edges', False):
        return
    # Draw only player hex and direct neighbors to limit Pyglet draw calls.
    q, r = scene_axial(self.x, self.y)
    selected = [(q, r)] + [(q+dq, r+dr) for dq, dr in HEX_DIRS]
    self.ctx.disable(moderngl.DEPTH_TEST)
    self.ctx.enable(moderngl.BLEND)
    self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
    for hq, hr in selected:
        cx, cy = scene_world(hq, hr)
        # Pointy hex: right-facing side is index zero.
        vertices = []
        for k in range(6):
            angle = math.radians(30 + 60*k)
            wx = cx + SCENE_R*math.cos(angle)
            wy = cy + SCENE_R*math.sin(angle)
            vertices.append(self.debug_project(wx, wy, height(wx, wy)+2.0))
        edges = hex_debug_edges(hq, hr)
        for d, (port, opposite, matching) in enumerate(edges):
            # d0: right, d1: upper-right, d2: upper-left, etc.
            a = vertices[(d-1) % 6]
            b = vertices[d % 6]
            if a is None or b is None:
                continue
            color = HEX_EDGE_COLORS.get(port, (255, 255, 255)) if matching else (255, 45, 45)
            pyglet.shapes.Line(*a, *b, color=color).draw()
            midx = (a[0]+b[0])/2
            midy = (a[1]+b[1])/2
            if -60 <= midx <= self.width+60 and -60 <= midy <= self.height+60:
                pyglet.text.Label(str(d), x=int(midx), y=int(midy),
                    font_size=10, anchor_x='center', anchor_y='center',
                    color=(*color, 255)).draw()
    self.ctx.disable(moderngl.BLEND)
    self.ctx.enable(moderngl.DEPTH_TEST)


_old_hex_debug_draw = Game.draw_debug

def _hex_debug_draw(self):
    _old_hex_debug_draw(self)
    draw_hex_debug(self)

Game.draw_debug = _hex_debug_draw

if __name__=='__main__':
    mp.freeze_support()
    Game()
    pyglet.app.run()
