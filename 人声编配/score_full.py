"""整首"谱版"：副歌 24 句照谱（单句/双句两种句型），主歌用原唱旋律整理成谱的样子
（一字一音、去掉短装饰音、16 分音符量化、句内小空隙连上），不画音高线、不写 Dynamic，表情交给 ACE。
用法：.venv/bin/python 人声编配/score_full.py [新轨名=AI女_谱版] [半音=5] [歌手=singer:14] [scoreverse] [dry]
scoreverse：主歌也完全照谱（人声编配/願愛無憂/verse_score.txt），不用原唱扒的旋律
"""
import json, subprocess, os, sys, numpy as np, mido
C="/Applications/ACE Studio.app/Contents/Helpers/acestudio-cli"; os.environ["ACESTUDIO_CLI_NO_AGENT_HINT"]="1"
def cli(*a):
    r=subprocess.run([C,*a,"--json"],capture_output=True,text=True)
    if r.returncode: raise SystemExit(f"{a[:3]} 失败: {r.stderr[:400]}")
    return json.loads(r.stdout) if r.stdout.strip() else {}
NAME=sys.argv[1] if len(sys.argv)>1 else "AI女_谱版"; SHIFT=int(sys.argv[2]) if len(sys.argv)>2 else 5
SID=sys.argv[3] if len(sys.argv)>3 else "singer:14"; DRY='dry' in sys.argv
bars=json.load(open('钢琴改编/願愛無憂/analysis.json'))['bars']; nb=[len(b['beats']) for b in bars]; SB=np.cumsum([4]+nb)
m=mido.MidiFile('伴奏编配/願愛無憂/願愛無憂_吉他.mid')
tm=[];tick=0;sec=0;tempo=500000
for msg in m.tracks[0]:
    sec+=mido.tick2second(msg.time,480,tempo); tick+=msg.time
    if msg.type=='set_tempo': tm.append((tick,sec,msg.tempo)); tempo=msg.tempo
K=np.array([x[0] for x in tm],float); Sx=np.array([x[1] for x in tm]); TP=np.array([x[2] for x in tm],float)
def t2s(t): i=np.searchsorted(K,t,'right')-1; return Sx[i]+(t-K[i])/480*TP[i]/1e6
def s2t(s): i=np.searchsorted(Sx,s,'right')-1; return K[i]+(s-Sx[i])*1e6/TP[i]*480
LAG=0.054                                            # 吉他（和原乐队）比网格早 54 ms
def g2p(g): return int(round(s2t(t2s(g)-LAG)))      # 网格 tick → 工程 tick
def p2g(p): return s2t(t2s(p)+LAG)                  # 工程 tick → 网格 tick
def bar_beat(u,b): return g2p(SB[u]*480+b*480)
LANG={'Chinese':'CHN','English':'ENG'}
src=next(t for t in cli('track','list')['tracks'] if t['trackName']=='AI_Que He')
OFF=[0,80929]; notes=[]
for ci in (0,1):
    for n in cli("clip","note-content","--track-index",str(src['trackIndex']),"--clip-index",str(ci))['notes']:
        notes.append(dict(s=n['pos']+OFF[ci],e=n['pos']+n['dur']+OFF[ci],p=n['pitch'],l=n['lyric'],lang=LANG.get(n.get('language'),'CHN')))
notes.sort(key=lambda n:n['s'])
# ---- 副歌：照谱 ----
blocks=[(28,36),(60,68),(84,116)]
c,d,e,f=60-5,62-5,64-5,65-5                          # 谱上 1 2 3 4（C 调）→ 先写成原调 G，最后统一 +SHIFT
ODD=[(0,1,c,'愿'),(2,1,d,'爱'),(4,1.5,e,'无'),(5.5,1.5,c,'忧')]
EVEN=[(0,1,c,'愿'),(2,1,d,'爱'),(3,0.5,f,'无'),(3.5,0.25,e,'忧'),(3.75,0.25,f,'-'),(4,2,e,'-')]
chorus=[]; spans=[]
for a,b in blocks:
    spans.append((bar_beat(a,-0.75),bar_beat(b,-0.75)))
    for u in range(a,b,2):
        for bt,ln,p,w in (ODD if (u//2)%2==0 else EVEN):
            s=bar_beat(u,bt); t=bar_beat(u,bt+ln); chorus.append(dict(s=s,e=t,p=p,l=w,lang='CHN'))
inchorus=lambda n:any(a<=n['s']<b for a,b in spans)
rest=[n for n in notes if not inchorus(n)]
# ---- 主歌等：整理成谱的样子 ----
groups=[]
for n in rest:
    if n['l']=='-' and groups and n['s']-groups[-1][-1]['e']<240: groups[-1].append(n)
    else: groups.append([dict(n)])
clean=[]
for g in groups:
    k=[dict(g[0])]
    for x in g[1:]:
        if x['e']-x['s']<240 or x['p']==k[-1]['p']: k[-1]['e']=x['e']
        else: k.append(dict(x))
    for i,x in enumerate(k):
        if i>0: x['l']='-'
        clean.append(x)
Q=120
for x in clean:
    x['s']=g2p(round(p2g(x['s'])/Q)*Q); x['e']=g2p(round(p2g(x['e'])/Q)*Q)
clean.sort(key=lambda n:n['s'])
for a,b in zip(clean,clean[1:]):
    if b['s']<=a['s']: b['s']=a['s']+Q//2
    if b['s']-a['e']<240: a['e']=b['s']                # 不到半拍的空隙连上
    a['e']=min(a['e'],b['s'])
for x in clean: x['e']=max(x['e'],x['s']+Q//2)
for i in range(len(clean)):                           # 离群音（比前后都差 8 半音以上）按八度拉回
    nb_=[clean[j]['p'] for j in (i-1,i+1) if 0<=j<len(clean)]; ref=np.median(nb_)
    while clean[i]['p']-ref>8: clean[i]['p']-=12
    while ref-clean[i]['p']>8: clean[i]['p']+=12
# ---- 主歌按行重新填词：每行歌词占 2 小节（第 12–27、44–59 小节），行首可有 1 拍多弱起 ----
import re
LY=[x.strip() for x in open(os.environ.get('LYRICS','人声编配/願愛無憂/lyrics.txt'))]
T2S=str.maketrans("乾來們別寫對從愛憂懷時會朧東沒淚為無當給華蕩見說這邊雙願飛麗麼","干来们别写对从爱忧怀时会胧东没泪为无当给华荡见说这边双愿飞丽么")
def syl(line): return [t.lower() if t.isascii() else t for t in re.findall(r'[A-Za-z]+|[^\sA-Za-z,，.。?？!！-]',line.translate(T2S))]
Z=np.load(os.environ.get('WORK','人声编配/願愛無憂')+'/orig_f0.npz'); DT,DD=Z['dip_t'],Z['dip_d']
def dip(p):
    t=t2s(p)+0.0; k=np.abs(DT-t)<0.08
    return DD[k].max() if k.any() else 0
verse=[(LY[i],12+2*i) for i in range(8)]+[(LY[12+i],44+2*i) for i in range(8)]
keep=[]; fixed=[]
for line,u in verse:
    a=g2p((SB[u]-1.25)*480); b=g2p((SB[u+2]-1.25)*480)
    ns=[x for x in clean if a<=x['s']<b]; ws=syl(line)
    sy=[x for x in ns]                                   # 每个音先当作一个字
    while len(sy)>len(ws):                               # 多了：起音处最不像新音节的音并进前一个字
        i=min(range(1,len(sy)),key=lambda i:dip(sy[i]['s'])); sy.pop(i)
    while len(sy)<len(ws):                               # 少了：最长的音在最深的凹点（没有就中间）切开
        i=max(range(len(sy)),key=lambda i:sy[i]['e']-sy[i]['s']); x=sy[i]
        cand=[(DD[j],s2t(DT[j]+0.0)) for j in range(len(DT)) if t2s(x['s'])+0.12<DT[j]<t2s(x['e'])-0.12]
        cut=int(max(cand)[1]) if cand else (x['s']+x['e'])//2
        y=dict(x,s=cut); x['e']=cut; ns.insert(ns.index(x)+1,y); sy.insert(i+1,y)
    for x in ns: x['l']='-'
    for x,w in zip(sy,ws): x['l']=w; x['lang']='ENG' if w.isascii() else 'CHN'
    keep+=ns; fixed.append(f"{u}:{len(ns)}音/{len(ws)}字")
# ---- 可选：主歌完全照谱（verse_score.txt，谱小节+3=工程小节，C 调写法）----
SCOREV='scoreverse' in sys.argv
if SCOREV:
    J={'1':60,'2':62,'3':64,'4':65,'5':67,'6':69,'7':71}
    keep=[]
    for l in open(os.environ.get('WORK','人声编配/願愛無憂')+'/verse_score.txt'):
        if not l[0].isdigit(): continue
        b,bt,d,n,w=l.split(); b=int(b)+3; bt=float(bt); d=float(d)
        pc=J[n[0]]+(-12 if '_' in n else 12 if '^' in n else 0)-5      # 先写回原调 G，最后统一 +SHIFT
        keep.append(dict(s=bar_beat(b,bt),e=bar_beat(b,bt+d),p=pc,l=w,lang='ENG' if w.isascii() and w!='-' else 'CHN',score=True))
    print('主歌照谱',len(keep),'个音')
outro=[x for x in clean if x['s']>=bar_beat(116,-0.75)]
dropped=len(clean)-len(keep)-len(outro)
print('主歌按行填词', ' '.join(fixed)); print('丢掉主歌/副歌以外的音', dropped, '；保留尾声', len(outro))
clean=keep+outro
# ---- 音高校正：主歌音符改成原唱在音符中段实际唱的音，对齐到 G 大调音阶（识别出来的音约 20% 不准）----
OM=12*np.log2(np.where(Z['vf'],Z['f0'],np.nan)/440)+69; HOP=Z['t'][1]
SCALE={7,9,11,0,2,4,6}                                 # G A B C D E F#（原调）
def sung(x):
    a=t2s(x['s']); b=t2s(x['e']); a=a+0.3*(b-a); y=OM[int(a/HOP):int(b/HOP)]
    return np.nanmedian(y) if np.isfinite(y).sum()>=4 else np.nan
nfix=0
for x in clean:
    if x.get('score'): continue
    o=sung(x)
    if not np.isfinite(o): continue
    o+=12*round((x['p']-o)/12)                         # 取离原音符最近的八度（避开音高检测的八度错误）
    t=min((q for q in range(int(o)-2,int(o)+3) if q%12 in SCALE),key=lambda q:abs(q-o))
    if t!=x['p']: x['p']=t; nfix+=1
print('主歌按原唱改音高',nfix,'处')
alln=sorted(clean+chorus,key=lambda n:n['s'])
for x in alln: x['p']+=SHIFT
print(f"副歌照谱 {len(chorus)} 个音（{len(chorus)//5} 句左右），其余整理后 {len(clean)} 个音；音域 MIDI {min(x['p'] for x in alln)}–{max(x['p'] for x in alln)}")
json.dump(alln,open(os.environ.get('WORK','人声编配/願愛無憂')+'/score_full_notes.json','w'),ensure_ascii=False)
if DRY: sys.exit()
tr={t["trackName"]:t for t in cli("track","list")["tracks"]}
if NAME in tr: cli("selection","set","--tracks",json.dumps([{"trackUuid":tr[NAME]["trackUuid"]}])); cli("track","delete")
dd=cli("track","duplicate","--track-uuid",src["trackUuid"]); u=dd["trackUuid"]; ti=dd["trackIndex"]
cli("track","rename","--track-uuid",u,"--new-name",NAME)
for ci,cl in enumerate(cli("clip","list","--track-uuid",u)["clips"]):
    cb,ce=cl["clipBegin"],cl["clipEnd"]
    old=cli("clip","note-content","--track-index",str(ti),"--clip-index",str(ci))['notes']
    for i in range(0,len(old),100): cli("note","delete",*sum([["--note-uuid",x['noteUuid']] for x in old[i:i+100]],[]))
    cli("vocalpitch","erase","--clip-uuid",cl["clipUuid"],"--begin","0","--end",str(ce-cb))
    mine=[x for x in alln if cb<=x['s']<ce]
    cli("note","add","--clip-uuid",cl["clipUuid"],"--notes",json.dumps([dict(pos=x['s']-cb,dur=min(x['e'],ce)-x['s'],pitch=x['p'],lyric=x['l'],language=x['lang']) for x in mine],ensure_ascii=False))
    print("片段",ci,"写入",len(mine))
cli("voice","load","--track-uuid",u,"--source",SID); cli("project","save")
print(json.dumps({"trackUuid":u,"trackIndex":ti}))
