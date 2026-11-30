"""副歌实验：把 AI女 v4 轨的第一遍副歌（我们的第 28–35 小节 = 谱第 25–32 小节）换成
  A：照谱原样（含休止），不画音高线、力度归零，让 ACE 自己处理表情
  B：四句各做变奏（在谱的和弦与旋律框架内），句内连贯，每句力度不同
用法：.venv/bin/python 人声编配/score_chorus.py A|B
音高是 C 调（谱上 1=C，就是女声现在的调），MIDI 60 = 1
"""
import json, subprocess, os, sys, numpy as np, mido
C="/Applications/ACE Studio.app/Contents/Helpers/acestudio-cli"; os.environ["ACESTUDIO_CLI_NO_AGENT_HINT"]="1"
def cli(*a):
    r=subprocess.run([C,*a,"--json"],capture_output=True,text=True)
    if r.returncode: raise SystemExit(f"{a[:3]} 失败: {r.stderr[:400]}")
    return json.loads(r.stdout) if r.stdout.strip() else {}
MODE=sys.argv[1]
m=mido.MidiFile('伴奏编配/願愛無憂/願愛無憂_吉他.mid')
tm=[];tick=0;sec=0;tempo=500000
for msg in m.tracks[0]:
    sec+=mido.tick2second(msg.time,480,tempo); tick+=msg.time
    if msg.type=='set_tempo': tm.append((tick,sec,msg.tempo)); tempo=msg.tempo
K=np.array([x[0] for x in tm],float); Sx=np.array([x[1] for x in tm]); TP=np.array([x[2] for x in tm],float)
def t2s(t): i=np.searchsorted(K,t,'right')-1; return Sx[i]+(t-K[i])/480*TP[i]/1e6
def s2t(s): i=np.searchsorted(Sx,s,'right')-1; return K[i]+(s-Sx[i])*1e6/TP[i]*480
BAR28=55200                                   # 第 28 小节网格起点
def at(beat): return int(round(s2t(t2s(BAR28+beat*480)-0.054)))   # 吉他已提前 54 ms，人声同步
c,d,e,f,g,G3=60,62,64,65,67,55
# (起拍, 拍数, 音高, 字)；每句 8 拍，第 n 句从 8n 拍开始
if MODE=='A':   # 照谱：单句 1 0 2 0 | 3 3_1_ 1 0 ；双句 1 0 2 4_3_4_ | 3 - 0 0
    odd=[(0,1,c,'愿'),(2,1,d,'爱'),(4,1.5,e,'无'),(5.5,1.5,c,'忧')]
    even=[(0,1,c,'愿'),(2,1,d,'爱'),(3,0.5,f,'无'),(3.5,0.25,e,'忧'),(3.75,0.25,f,'-'),(4,2,e,'-')]
    lines=[odd,even,odd,even]; dyn=[0,0,0,0]
else:           # 变奏：同一框架（C G | Am F），每句换个说法，字与字连着
    lines=[
      [(0,1.9,c,'愿'),(2,1.9,d,'爱'),(4,1.5,e,'无'),(5.5,0.5,d,'忧'),(6,1.25,c,'-')],                       # 平稳起句，忧带一个经过音落下
      [(-0.5,0.5,G3,'愿'),(0,1.9,c,'-'),(2,1,d,'爱'),(3,0.5,e,'-'),(3.5,0.5,f,'无'),(4,0.25,e,'忧'),(4.25,0.25,f,'-'),(4.5,2,e,'-')],  # 弱起从低音挑上来
      [(0.5,1.4,c,'愿'),(2,0.5,d,'爱'),(2.5,1.4,e,'-'),(4,1,g,'无'),(5,0.5,e,'-'),(5.5,1.75,c,'忧')],      # 晚半拍进，爱往上带，无冲到高音
      [(0,1,e,'愿'),(1,0.9,c,'-'),(2,1.5,d,'爱'),(3.5,0.5,f,'无'),(4,0.5,g,'忧'),(4.5,2.5,e,'-')],        # 收尾句：起得高一点，忧先顶一下再回到 3
    ]
    dyn=[-0.25,0.05,-0.15,0.3]                # 每句的力度：轻 / 正常 / 带气声 / 推起来
tr={t["trackName"]:t for t in cli("track","list")["tracks"]}
src=tr["AI女_Chang Ge_C调"]
name={"A":"AI女_谱原样","B":"AI女_变奏"}[MODE]
if name in tr:
    cli("selection","set","--tracks",json.dumps([{"trackUuid":tr[name]["trackUuid"]}])); cli("track","delete")
dd=cli("track","duplicate","--track-uuid",src["trackUuid"]); u=dd["trackUuid"]; ti=dd["trackIndex"]
cli("track","rename","--track-uuid",u,"--new-name",name)
cl=cli("clip","list","--track-uuid",u)["clips"][0]; cu=cl["clipUuid"]
lo,hi=at(-0.75),at(32-0.75)                   # 副歌 4 句的范围（前后各留一点弱起）
old=[n for n in cli("clip","note-content","--track-index",str(ti),"--clip-index","0")["notes"] if lo<=n['pos']<hi]
if old: cli("note","delete",*sum([["--note-uuid",n['noteUuid']] for n in old],[]))
cli("vocalpitch","erase","--clip-uuid",cu,"--begin",str(lo),"--end",str(hi))
new=[]
for k,ln in enumerate(lines):
    for b,l,p,w in ln:
        s=at(8*k+b); t=at(8*k+b+l); new.append(dict(pos=s,dur=t-s,pitch=p,lyric=w,language='CHN'))
cli("note","add","--clip-uuid",cu,"--notes",json.dumps(new,ensure_ascii=False))
pts=[]
for k in range(4):
    pts+= [[at(8*k-0.5),dyn[k]],[at(8*k+7.5)-1,dyn[k]]]
pts=sorted(dict((p[0],p) for p in pts).values())
fn=f"/tmp/dyn_{MODE}.json" if False else os.path.join(os.environ.get('WORK','人声编配/願愛無憂'),f"dyn_score_{MODE}.json")
json.dump(pts,open(fn,'w')); cli("vocalparam","write","--clip-uuid",cu,"--param","dynamic","--layer","user","--points","@"+fn)
print(name,"：删 %d 个音，写入 %d 个音"%(len(old),len(new)), json.dumps({"trackUuid":u}))
