"""Music harness: propose -> render -> measure -> keep and mutate the best -> export for a human to judge.
Usage: python harness/harness.py --style trance|house|acid|melodic --first 8 --rounds 3 --each 5 [--ref track.wav]
--ref: a 16-bit WAV of a track you like; its tonal balance replaces the built-in target.
Needs: pip install playwright numpy && playwright install chromium"""
import argparse,base64,json,random,copy,wave,pathlib,time
import numpy as np
from playwright.sync_api import sync_playwright
SR=44100
BANDS=[(30,120),(120,400),(400,2000),(2000,6000),(6000,16000)]
TARGET=np.array([-3.,-7.,-8.,-13.,-16.])   # starting guess for club music, dB share per band. Replace with --ref.
def balance(x,sr=SR):
    m=x.mean(1);n=8192;w=np.hanning(n);P=np.zeros(n//2+1)
    for i in range(0,len(m)-n,n): P+=np.abs(np.fft.rfft(m[i:i+n]*w))**2
    f=np.fft.rfftfreq(n,1/sr);e=np.array([P[(f>=a)&(f<b)].sum() for a,b in BANDS]);return 10*np.log10(e/e.sum()+1e-9)
rms=lambda x:20*np.log10(np.sqrt((x**2).mean())+1e-9)
def clamp(v): return float(max(0,min(1,v)))
def measure(x,bpm,tune,target):
    bar=int(240/bpm*SR);sec=lambda a,b:x[a*bar:b*bar]
    drop,brk,intro=sec(24,32),sec(16,20),sec(0,4)
    m={'peak':float(np.abs(x).max()),'drop_db':float(rms(drop)),'lift_db':float(rms(drop)-rms(brk)),
       'balance':[round(float(v),1) for v in balance(drop)],'crest_db':float(20*np.log10(np.abs(drop).max()+1e-9)-rms(drop))}
    m['balance_err']=float(np.abs(np.array(m['balance'])-target).mean())
    lead=tune['lead'];lead=lead or [0];j=np.abs(np.diff(lead));m['lead_steps']=float((j<=4).mean()) if len(j) else 0.;m['lead_notes']=len(set(lead));m['arp_notes']=len(set(tune['arp']))
    # hard gates: broken, whatever the rest says
    m['fail']=[n for n,bad in [('clipping',m['peak']>=.999),('too quiet',m['drop_db']<-26),('no lift at drop',m['lift_db']<1),('dead section',rms(intro)<-45)] if bad]
    p={'balance':clamp(1-m['balance_err']/8),'lift':clamp(m['lift_db']/6),'punch':clamp(1-abs(m['crest_db']-13)/8),
       'lead':.6*clamp(m['lead_steps']/.8)+.4*clamp(1-abs(m['lead_notes']-6)/5),'arp':clamp((m['arp_notes']-1)/4)}
    m['parts']={k:round(v,2) for k,v in p.items()}
    m['score']=0. if m['fail'] else round(100*(.35*p['balance']+.2*p['lift']+.15*p['punch']+.2*p['lead']+.1*p['arp']),1)
    return m
def mutate(c,R,big=False):
    c=copy.deepcopy(c);s=.2 if big else .09
    for i in range(1,7): c['k'][i]=min(.95,max(.05,c['k'][i]+R.gauss(0,s)))
    if big or R.random()<.3: c['seed']=R.randrange(10**6)
    return c
def save(path,x):
    with wave.open(str(path),'wb') as w: w.setnchannels(2);w.setsampwidth(2);w.setframerate(SR);w.writeframes((np.clip(x,-1,1)*32767).astype('<i2').tobytes())
def main():
    a=argparse.ArgumentParser();a.add_argument('--page',default=str(pathlib.Path(__file__).resolve().parent.parent/'dist/trance-console.html'));a.add_argument('--style',default='trance');a.add_argument('--first',type=int,default=8);a.add_argument('--rounds',type=int,default=3);a.add_argument('--each',type=int,default=5);a.add_argument('--seed',type=int,default=1);a.add_argument('--start',type=int,default=0);a.add_argument('--modules',help='optional node_modules folder for offline use');a.add_argument('--ref');a.add_argument('--out',default='out');o=a.parse_args()
    R=random.Random(o.seed);out=pathlib.Path(o.out);out.mkdir(parents=True,exist_ok=True);target=TARGET
    if o.ref:
        w=wave.open(o.ref);assert w.getsampwidth()==2,'reference must be a 16-bit WAV';x=np.frombuffer(w.readframes(w.getnframes()),'<i2').reshape(-1,w.getnchannels())/32768;target=balance(x,w.getframerate())
    with sync_playwright() as p:
        g=p.chromium.launch().new_page()
        if o.modules: g.route('https://unpkg.com/**',lambda q:q.fulfill(path=o.modules+'/'+q.request.url.split('unpkg.com/')[1].replace('@1.4.0','').replace('@8.14.0',''),content_type='text/javascript',headers={'Access-Control-Allow-Origin':'*'}))
        g.goto(pathlib.Path(o.page).resolve().as_uri());g.wait_for_function('window.__t&&__t.S.code',timeout=60000)
        base=dict(style=o.style,seed=o.start,k=[.5,.6,.4,.4,.5,.5,.7,.5])
        done=[]
        def run(c,rnd):
            r=g.evaluate("c=>__t.render(c)",c);x=np.frombuffer(base64.b64decode(r['pcm']),'<i2').reshape(-1,2)/32768
            m=measure(x,r['bpm'],r['tune'],target);done.append((m['score'],len(done),c,m,x));done.sort(key=lambda d:-d[0])
            for d in range(3,len(done)): done[d]=done[d][:4]+(None,)
            with open(out/'log.jsonl','a') as f: f.write(json.dumps(dict(round=rnd,config=c,metrics=m))+'\n')
            print(rnd,m['score'],m['parts'],m['fail'],flush=True);return m
        run(base,0)
        for _ in range(o.first-1): run(mutate(base,R,True),0)
        for n in range(1,o.rounds+1):
            top=[d[2] for d in done[:3]]
            for i in range(o.each): run(mutate(top[i%len(top)],R),n)
        for i,(s,_,c,m,x) in enumerate(done[:3]): save(out/f'{o.style}-{i+1}.wav',x);(out/f'{o.style}-{i+1}.json').write_text(json.dumps(dict(config=c,metrics=m),indent=1));(out/f'{o.style}-{i+1}.strudel.js').write_text(g.evaluate('c=>__t.program(c.style,c.seed)',c))
        print('best',[d[0] for d in done[:3]])
if __name__=='__main__': main()
