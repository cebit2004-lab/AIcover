"""《願愛無憂》副歌填词：每 2 小节一句"愿爱无忧"，按谱的两种句型把四个字放到对应音符上。

单句（每段第 1、3 句）：愿(1) 爱(2) | 无(3，下一小节正拍) 忧(滑到 1)
双句（第 2、4 句）：愿(1) 爱(2) 无(4，约第 3 拍) | 忧(3，长音)
用法：.venv/bin/python 人声编配/chorus_lyrics.py <轨道名> [show|dry|apply]
依赖：钢琴改编/願愛無憂/analysis.json、伴奏编配/願愛無憂/願愛無憂_吉他.mid（速度图）、$WORK/orig_f0.npz
"""
import json, mido, subprocess, os, sys
C="/Applications/ACE Studio.app/Contents/Helpers/acestudio-cli"; os.environ["ACESTUDIO_CLI_NO_AGENT_HINT"]="1"
def cli(*a):
    r=subprocess.run([C,*a,"--json"],capture_output=True,text=True)
    if r.returncode: raise SystemExit(f"{a[:2]} 失败: {r.stderr[:300]}")
    return json.loads(r.stdout) if r.stdout.strip() else {}
TRACK=sys.argv[1]; MODE=sys.argv[2] if len(sys.argv)>2 else 'show'
ti=next(t['trackIndex'] for t in cli('track','list')['tracks'] if t['trackName']==TRACK)
a=json.load(open('钢琴改编/願愛無憂/analysis.json')); bars=a['bars']
m=mido.MidiFile('伴奏编配/願愛無憂/願愛無憂_吉他.mid')
tm=[];tick=0;sec=0;tempo=500000
for msg in m.tracks[0]:
    sec+=mido.tick2second(msg.time,480,tempo); tick+=msg.time
    if msg.type=='set_tempo': tm.append((tick,sec,msg.tempo)); tempo=msg.tempo
def t2s(t):
    i=max(j for j in range(len(tm)) if tm[j][0]<=t); k,s,tp=tm[i]; return s+(t-k)/480*tp/1e6
OFF={0:0,1:80929}; ns=[]
for ci in (0,1):
    for n in cli("clip","note-content","--track-index",str(ti),"--clip-index",str(ci))['notes']:
        n['clip']=ci; n['t']=t2s(n['pos']+OFF[ci]); n['d']=t2s(n['pos']+n['dur']+OFF[ci])-n['t']; ns.append(n)
ns.sort(key=lambda n:n['t'])
beat=0.603
import numpy as np
WORK=os.environ.get('WORK','人声编配/願愛無憂')
Z=np.load(WORK+'/orig_f0.npz'); DT,DD=Z['dip_t'],Z['dip_d']
def dip(t):
    k=np.abs(DT-t)<0.15*beat
    return DD[k].max() if k.any() else 0
units=[b for r in [(28,36),(60,68),(84,92),(92,108),(108,116)] for b in range(r[0],r[1],2)]   # 116 是尾声即兴，不动
setl={}; splits=[]
for u in units:
    s0=bars[u]['start']
    sel=[n for n in ns if s0-0.75*beat<=n['t']<s0+8*beat-0.75*beat]
    rel=lambda n:(n['t']-s0)/beat
    if MODE=='show':
        print(f"小节{u:3d}: "+'  '.join(f"{rel(n):+.2f}({n['d']/beat:.1f}拍,{n['pitch']},{n['lyric']})" for n in sel)); continue
    if not sel: continue
    lab=['-']*len(sel)
    # 按谱：每段副歌 4 句交替两种句型（G 调：1=G 2=A 3=B 4=C）
    #   单句（第 1、3 句）：愿(1) 爱(2) | 无(3，下一小节正拍) 忧(滑到 1，约第 5.5 拍)
    #   双句（第 2、4 句）：愿(1) 爱(2) 无(4，约第 3 拍) | 忧(3，长音)
    odd=(u//2)%2==0
    ia=next((i for i in range(1,len(sel)) if rel(sel[i])>=1.0),None)
    iw=iy=None
    if ia is not None:
        if odd:
            iw=next((i for i in range(ia+1,len(sel)) if rel(sel[i])>=3.3),None)
            if iw is not None:
                iy=next((i for i in range(iw+1,len(sel)) if rel(sel[i])>=5.0 and sel[i]['pitch']<sel[iw]['pitch']-1),None)
                if iy is None and iw+1<len(sel) and rel(sel[iw+1])<6.5: iy=iw+1
        else:
            iw=next((i for i in range(ia+1,len(sel)) if rel(sel[i])>=2.6 and rel(sel[i])<4.6),None)
            if iw is not None:
                tail=[i for i in range(iw+1,len(sel)) if rel(sel[i])<5.0]
                iy=max(tail,key=lambda i:sel[i]['d']) if tail else None
    lab[0]='愿'
    if ia: lab[ia]='爱'
    if iw is not None:
        if iy is None: lab[iw]='无忧'; splits.append(sel[iw])
        else: lab[iw]='无'; lab[iy]='忧'
    lab=[('-' if (i>(iy if iy is not None else iw if iw is not None else 99)) else l) for i,l in enumerate(lab)]
    got=''.join(x for x in lab if x!='-')
    print(f"小节{u:3d}: {got:4s} "+' '.join(f"{rel(n):+.1f}{l}" for n,l in zip(sel,lab)))
    for n,l in zip(sel,lab): setl[n['noteUuid']]=(n['clip'],l)
if MODE=='apply':
    for n in splits:
        r=cli("note","split","--note-uuid",n['noteUuid'],"--pos",f"{n['pos']+min(n['dur']//2,720) if (n.get('odd')) else n['pos']+n['dur']//2}t")
        setl.pop(n['noteUuid'],None)
        setl[r['head']['noteUuid']]=(n['clip'],'无'); setl[r['tail']['noteUuid']]=(n['clip'],'忧')
    for c in (0,1):
        s=[(u,l) for u,(cc,l) in setl.items() if cc==c]
        for i in range(0,len(s),60):
            ch=s[i:i+60]
            cli("note","set-lyric",*sum([["--note-uuid",u] for u,_ in ch],[]),"--lyrics",json.dumps([l for _,l in ch],ensure_ascii=False),"--language","CHN")
    print(TRACK,'写入',len(setl))
