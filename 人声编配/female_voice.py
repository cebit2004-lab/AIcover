"""从 AI_Que He 轨（原唱节奏 + 已填词）生成女声轨：Chang Ge v4 的做法。

1. 音符整体移调 SHIFT（默认 +5，G→C）
2. 副歌句内字与字连起来（像第三句），句间留换气；主歌不到半拍的空隙连上
3. 单句的"无"先低两个半音起头
4. 用户音高线 = 音符音高 + 0.75×原唱偏差；字头滑音取原唱的一半深度（0.5–2.2 半音）、70–180 ms；
   连着唱的字从上一个字的实际音高平滑过渡，整条连续
5. Dynamic 参数 = 原唱响度相对 20 秒中位的偏差 × 0.045（±0.5），句尾放轻
用法：.venv/bin/python 人声编配/female_voice.py <新轨道名> [半音数=5] [歌手=singer:14]
"""
import json, subprocess, os, sys, numpy as np, mido, scipy.signal as ss
S=os.environ.get('WORK','人声编配/願愛無憂')
C="/Applications/ACE Studio.app/Contents/Helpers/acestudio-cli"; os.environ["ACESTUDIO_CLI_NO_AGENT_HINT"]="1"
def cli(*a):
    r=subprocess.run([C,*a,"--json"],capture_output=True,text=True)
    if r.returncode: raise SystemExit(f"{a[:3]} 失败: {r.stderr[:400]}")
    return json.loads(r.stdout) if r.stdout.strip() else {}
SHIFT=int(sys.argv[2]) if len(sys.argv)>2 else 5; NAME=sys.argv[1]; SID=sys.argv[3] if len(sys.argv)>3 else "singer:14"
m=mido.MidiFile('伴奏编配/願愛無憂/願愛無憂_吉他.mid')
tm=[];tick=0;sec=0;tempo=500000
for msg in m.tracks[0]:
    sec+=mido.tick2second(msg.time,480,tempo); tick+=msg.time
    if msg.type=='set_tempo': tm.append((tick,sec,msg.tempo)); tempo=msg.tempo
K=np.array([x[0] for x in tm],float); Sx=np.array([x[1] for x in tm]); TP=np.array([x[2] for x in tm],float)
def t2s(t): i=np.searchsorted(K,t,'right')-1; return Sx[i]+(t-K[i])/480*TP[i]/1e6
def s2t(s): i=np.searchsorted(Sx,s,'right')-1; return K[i]+(s-Sx[i])*1e6/TP[i]*480
Z=np.load(S+'/orig_f0.npz'); ft=Z['t']; midi=12*np.log2(np.where(Z['vf'],Z['f0'],np.nan)/440)+69
mf=midi.copy(); ok=np.isfinite(mf); mf[~ok]=0; mf=ss.medfilt(mf,5); mf[~ok]=np.nan
LANG={'Chinese':'CHN','English':'ENG'}
import librosa
_y,_sr=librosa.load('人声分离/願愛無憂/新分离/3_主唱_干声.wav',sr=22050,mono=True); HOPD=512/22050
DB=20*np.log10(librosa.feature.rms(y=_y,frame_length=2048,hop_length=512)[0]+1e-6)
DB=ss.savgol_filter(DB,9,2); voiced=DB>np.percentile(DB,40); DB[~voiced]=np.nan
REF=np.array([np.nanmedian(DB[max(0,i-430):i+430]) if np.isfinite(DB[max(0,i-430):i+430]).any() else np.nan for i in range(len(DB))])
src=next(t['trackIndex'] for t in cli('track','list')['tracks'] if t['trackName']=='AI_Que He')
OFF=[0,80929]; notes=[]
for ci in (0,1):
    for n in cli("clip","note-content","--track-index",str(src),"--clip-index",str(ci))['notes']:
        notes.append(dict(s=n['pos']+OFF[ci],e=n['pos']+n['dur']+OFF[ci],pitch=n['pitch']+SHIFT,lyric=n['lyric'],lang=LANG.get(n.get('language'),'CHN'),c=ci))
notes.sort(key=lambda n:n['s'])
bars=json.load(open('钢琴改编/願愛無憂/analysis.json'))['bars']
units=[b for r in [(28,36),(60,68),(84,92),(92,108),(108,116)] for b in range(r[0],r[1],2)]
def unit_of(n):
    t=t2s(n['s'])
    for u in units:
        s0=bars[u]['start']; 
        if s0-0.45<=t<s0+8*0.603-0.45: return u
    return None
for n in notes: n['u']=unit_of(n)
ext=0; lead=0
for i,(a,b) in enumerate(zip(notes,notes[1:])):
    gap=b['s']-a['e']
    if a['u'] is not None and b['u']==a['u']:
        if 0<gap<=800: a['e']=b['s']; ext+=1              # 副歌句内：连到下一个字
    elif b['lyric']=='愿' and a['u'] is not None:
        if gap<120: a['e']=b['s']-120                         # 句与句之间留换气
    elif 0<gap<240: a['e']=b['s']; ext+=1                  # 主歌：不到半拍的小空隙连上
# 单句（第 1、3 句）的“无”：像第三句那样先从低两个半音起，再到本音
for i,n in enumerate(notes[:-1]):
    nx=notes[i+1]
    if n['lyric']=='无' and n['u'] is not None and (n['u']//2)%2==0 and nx['lyric']=='-' and nx['pitch']==n['pitch'] and n['e']-n['s']>=200:
        n['pitch']-=2; n['nodev']=True; lead+=1
print(f"连起来 {ext} 处，“无”加低音起头 {lead} 处，共 {len(notes)} 个音")
d=cli("track","duplicate","--track-index",str(src)); u=d["trackUuid"]; ti=d["trackIndex"]
cli("track","rename","--track-uuid",u,"--new-name",NAME)
for ci,cl in enumerate(cli("clip","list","--track-uuid",u)["clips"]):
    cb=cl["clipBegin"]
    old=cli("clip","note-content","--track-index",str(ti),"--clip-index",str(ci))['notes']
    for i in range(0,len(old),100): cli("note","delete",*sum([["--note-uuid",x['noteUuid']] for x in old[i:i+100]],[]))
    cli("vocalpitch","erase","--clip-uuid",cl["clipUuid"],"--begin","0","--end",str(cl["clipEnd"]-cb))
    mine=[n for n in notes if n['c']==ci]
    cli("note","add","--clip-uuid",cl["clipUuid"],"--notes",json.dumps([dict(pos=n['s']-cb,dur=max(30,n['e']-n['s']),pitch=n['pitch'],lyric=n['lyric'],language=n['lang']) for n in mine],ensure_ascii=False))
    ns=[dict(pos=n['s']-cb,dur=max(30,n['e']-n['s']),pitch=n['pitch'],lyric=n['lyric'],nodev=n.get('nodev',False)) for n in mine]
    pts=[]; K_BODY=0.75
    def orig(sec):
        i=int(round(sec/(ft[1]-ft[0])))
        return mf[i]+0.0 if 0<=i<len(mf) else np.nan
    sn=sorted(ns,key=lambda n:n['pos']); last=None   # last=(tick, value)
    for k,n in enumerate(sn):
        a=n['pos']; b=n['pos']+n['dur']; T=n['pitch']; s0=t2s(a+cb)
        def dev(sec):
            v=orig(sec)+SHIFT-T
            return v if (not n.get('nodev')) and np.isfinite(v) and abs(v)<=4 else np.nan
        syl=n['lyric']!='-'
        connected = last is not None and a-last[0]<=40
        if not connected and last is not None: pts.append([last[0]+1,None])
        tt=[x/1000 for x in range(0,400,10) if np.isfinite(dev(s0+x/1000)) and abs(dev(s0+x/1000))<0.35]
        W=float(np.clip((tt[0] if tt else 0.12)*0.8,0.06,0.18)) if syl else 0.09
        if connected:
            start=last[1]
            if syl and abs(start-T)<0.5: start=T-0.6           # 同音换字：轻轻往下一点再回来，字头不生硬
        else:
            d0=np.nanmedian([dev(s0+x) for x in (0.0,0.01,0.02,0.03)]) if syl else 0
            if not np.isfinite(d0) or abs(d0)<0.3: d0=-1.2
            start=T+float(np.clip(abs(d0)*0.5,0.5,2.2))*np.sign(d0)
        t=a
        while t<b:
            sec=t2s(t+cb); x=(sec-s0)/W
            dv=dev(sec); body=T+(K_BODY*dv if np.isfinite(dv) else 0.0)
            if x<1:
                e=1-(3*x*x-2*x**3) if connected else (1-x)**2
                v=body+(start-body)*e
            else: v=body
            if not pts or t>pts[-1][0]: pts.append([t,round(float(v),3)])
            t+= 12 if sec-s0<0.2 else 24
        last=(pts[-1][0],pts[-1][1]) if pts and pts[-1][1] is not None else None
        if last: last=(b,last[1])
    # 3) 力度（Dynamic）：按原唱响度，句尾放轻
    dyn=[]; prev_end=None
    for k,n in enumerate(sn):
        a=n['pos']; b=n['pos']+n['dur']
        nxt=sn[k+1]['pos'] if k+1<len(sn) else None
        phrase_end = nxt is None or t2s(nxt+cb)-t2s(b+cb)>0.35
        if prev_end is not None and a-prev_end>40: dyn.append([prev_end+1,None])
        t=a
        while t<b:
            sec=t2s(t+cb); i=int(sec/HOPD)
            v=float(np.clip(0.045*(DB[i]-REF[i]),-0.5,0.5)) if 0<=i<len(DB) and np.isfinite(DB[i]) else 0.0
            if phrase_end:
                frac=(t-a)/max(1,b-a)
                if frac>0.6: v-=0.3*(frac-0.6)/0.4
            if not dyn or t>dyn[-1][0]: dyn.append([t,round(v,3)])
            t+=48
        prev_end=b
    while dyn and dyn[-1][1] is None: dyn.pop()
    fn=f"{S}/dyn_{ci}.json"; json.dump(dyn,open(fn,'w'))
    cli("vocalparam","write","--clip-uuid",cl["clipUuid"],"--param","dynamic","--layer","user","--points","@"+fn)
    clean=[]; last=-1
    for p in pts:
        if p[0]>last: clean.append(p); last=p[0]
    while clean and clean[-1][1] is None: clean.pop()
    fn=f"{S}/curve3_{ci}.json"; json.dump(clean,open(fn,'w'))
    cli("vocalpitch","write","--clip-uuid",cl["clipUuid"],"--points","@"+fn)
    print(f"片段{ci}: {len(mine)} 个音，锚点 {sum(1 for p in clean if p[1] is not None)}")
cli("voice","load","--track-uuid",u,"--source",SID)
print(json.dumps({"trackUuid":u,"trackIndex":ti}))
