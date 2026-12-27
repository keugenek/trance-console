"""Prompt-based sample generator. Best-of-N over Stable Audio 3 Medium, on CPU.
  python sampler.py                                  opens the app at http://localhost:8420
  python sampler.py -p "punchy trance kick" -n 16    command line, writes the best 8 to samples/
Pipeline: read prompt -> render N -> trim or cut to exact bars -> measure -> judge -> pick a varied best 8."""
import argparse,json,os,re,sys,threading,time,uuid,webbrowser
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from pathlib import Path
import numpy as np, soundfile as sf
from scipy import signal
HERE=Path(__file__).resolve().parent
SA3=Path(os.environ.get('SA3_DIR',HERE/'sa3'))
OUT=HERE/'samples';RATE=OUT/'ratings.jsonl';SR=44100
NOTES=['C','C#','D','D#','E','F','F#','G','G#','A','A#','B'];FLAT={'Db':'C#','Eb':'D#','Gb':'F#','Ab':'G#','Bb':'A#'}

# ---------- 1. read the prompt ----------
# kind: words that mean it, one-shot length to render, wording the model knows, (low share min, centroid min Hz, centroid max Hz), tonal
KINDS={
 'kick':(r'kick|bass ?drum',1.5,'single kick drum hit, one-shot, dry',(.45,0,900),False),
 'snare':(r'snare|rim',1.5,'single snare drum hit, one-shot',(0,700,9000),False),
 'clap':(r'clap|snap',1.5,'single hand clap hit, one-shot',(0,1000,9000),False),
 'hat':(r'hi-?hats?|\bhats?\b|cymbal|ride|shaker',1.5,'single hi-hat hit, one-shot',(0,5000,20000),False),
 'perc':(r'perc|\btoms?\b|conga|bongo|cowbell|woodblock|click',1.5,'single percussion hit, one-shot',(0,150,12000),False),
 'riser':(r'riser|uplifter|build.?up|sweep',6,'riser sound effect building tension',(0,300,16000),False),
 'impact':(r'impact|boom|downlifter|crash|\bhit\b',5,'single cinematic impact with long tail',(0,40,9000),False),
 'bass':(r'bass|808|reese|acid|303',2.5,'single bass synth note, one-shot',(.3,0,1800),True),
 'stab':(r'stab|chord|piano|organ|supersaw',2.5,'single synth chord stab, one-shot',(0,150,8000),True),
 'pad':(r'\bpad\b|atmos|ambient|texture|drone|strings',8,'sustained synth pad, one note',(0,80,7000),True),
 'lead':(r'lead|pluck|arp|synth|bell',2.5,'single synth note, one-shot',(0,150,9000),True),
 'vocal':(r'vocal|voice|choir|vox',2.5,'short vocal chop, one-shot',(0,200,7000),True),
 'fx':(r'',3,'sound effect',(0,40,16000),False)}
def parse(p,mode='auto',bars=None):
    l=p.lower();kind=next(k for k,v in KINDS.items() if re.search(v[0],l) and not(k=='kick' and 'no kick' in l))
    m=re.search(r'(\d{2,3})\s*-?bpm',l);bpm=int(m[1]) if m else None
    m=re.search(r'\b([A-Ga-g])\s?(#|b|sharp|flat)?\s*(minor|major|min|maj)\b',p);key=None
    if m:
        a={'sharp':'#','flat':'b',None:''}.get(m[2],m[2]);n=m[1].upper()+a;n={'E#':'F','B#':'C','Cb':'B','Fb':'E'}.get(n,FLAT.get(n,n));key=(n,'minor' if m[3].lower().startswith('min') else 'major')
    b=re.search(r'(\d)\s*-?bars?\b',l);bars=bars or (int(b[1]) if b else 2)
    loop={'auto':bool(re.search(r'loop|groove|\bbeat\b|\bbars?\b|riff|progression|bassline|arp',l)),'loop':True,'one-shot':False}[mode]
    if loop and not bpm: bpm=138 if 'trance' in l else 124 if 'house' in l else 128
    drums=loop and (bool(re.search(r'drum|beat|perc|top',l)) or kind in('kick','snare','clap','hat','perc'))
    return dict(prompt=p.strip(),kind='drums' if drums else kind,loop=loop,bpm=bpm,key=key,bars=max(1,min(8,bars)),tonal=not drums and (KINDS[kind][4] or bool(key)))
def expand(q):
    p=q['prompt']
    if q['loop']:
        t=[('TrackType: Instrument' if not q['kind']=='drums' else 'TrackType: Instrument, Instruments: Drums'),p]
        if str(q['bpm']) not in p: t.append(f"{q['bpm']} BPM")
        t.append('seamless loop, steady tempo, clean studio recording')
        return ', '.join(t)
    return f"TrackType: SFX, {p}, {KINDS[q['kind']][2]}, clean studio sample, high quality"

# ---------- 2. render ----------
class Engine:
    def __init__(s,threads=None,precision='w8a8'):
        if not (SA3/'scripts').exists(): sys.exit(f'Stable Audio 3 not found in {SA3}. Run setup first.')
        sys.path[:0]=[str(SA3/'scripts'),str(SA3)]
        import sa3_tflite as T
        s.T=T;s.P=T.P;s.th=threads or max(1,(os.cpu_count() or 4)//(1 if (os.cpu_count() or 4)<5 else 2));s.prec=precision;s.cp='fp32' if precision=='fp32' else 'w8a8';s.t5=s.dit=s.dec=s.enc=None
    def load(s):
        T=s.T
        if not s.t5: s.t5=s.P.T5GemmaTFLite(T.ensure_local('models/tflite/t5gemma/encoder_fp16.tflite' if not hasattr(T,'T5_REL') else T.T5_REL),s.th);s.tok=s.P.Tokenizer()
        if not s.dec: s.dec=T.RungDecoder(T.ensure_local(T.dec_rel('same-l',s.cp)),threads=s.th)
    def __call__(s,prompt,seconds,seed,steps=8,init=None,change=1.):
        s.load();T,P=s.T,s.P;ids,mask=s.tok(prompt);h=s.t5(ids,mask);L=T.valid_T_lat(seconds);m=mask.astype(np.float32)
        kw=dict(cfg=1.,apg=1.,null_hidden=None,null_mask=None,local_add_cond=None,batched=True)
        if s.dit is None: s.dit=T.make_dit_backend(str(T.ensure_local(T.dit_rel('medium',s.prec))),L,h,m,float(seconds),s.th,**kw)
        else: s.dit.set_conditioning(L,h,m,float(seconds),**kw)
        x,n=P.make_noise(L,steps,seed)
        if init is not None:
            if not s.enc: s.enc=T.RungEncoder(T.ensure_local(T.enc_rel('same-l',s.cp)),threads=s.th)
            N=L*4096;a=np.pad(init[:,:N],((0,0),(0,max(0,N-init.shape[1])))).astype(np.float32);x=s.enc.encode(a[None])[:,:,:L]*(1-change)+x*change
        z=P.sample(s.dit,x.astype(np.float32),n,P.build_pingpong_schedule(steps,change),None,None)
        return np.asarray(s.dec.decode(z)[0][:,:int(seconds*SR)],dtype=np.float64)

# ---------- 3. cut and clean ----------
def flux(x,hop=256):
    f,t,Z=signal.stft(x.mean(0),SR,nperseg=1024,noverlap=1024-hop,boundary=None,padded=False);M=np.log1p(200*np.abs(Z));d=np.maximum(0,np.diff(M,axis=1)).sum(0)
    return np.maximum(0,d-signal.medfilt(d,31))           # value i is the rise around sample (i+1)*hop+512
def grid_score(e,bpm,div=4):
    """How well onsets sit on a 1/16 grid at this tempo. Returns (score, offset of the grid in samples)."""
    st=60/bpm/div*SR/256;n=len(e);w=np.exp(2j*np.pi*np.arange(n)/st);v=(e*w).sum()/(e.sum()+1e-9)
    return abs(v),(np.angle(v)%(2*np.pi))/(2*np.pi)*st*256
def master(x,kind):
    x=x-x.mean(1,keepdims=True);x=signal.sosfiltfilt(signal.butter(2,22,'high',fs=SR,output='sos'),x)
    if kind in('kick','bass'):                              # club systems sum the lows: keep them in the middle
        lo=signal.sosfiltfilt(signal.butter(2,120,'low',fs=SR,output='sos'),x);x=x-lo+lo.mean(0)
    return x/(np.abs(x).max()+1e-9)*10**(-1/20)
def cut_shot(x,kind):
    e=np.abs(x).max(0);p=e.max()
    if p<1e-3: return None,{'why':'silent'}
    slow=kind in('pad','riser');on=int(np.argmax(e>p*(.02 if slow else .08)));on=max(0,on-(0 if slow else int(.002*SR)))
    r=np.sqrt(signal.fftconvolve(x.mean(0)**2,np.ones(441)/441,'same').clip(0));hits=0
    if kind in('kick','snare','clap','hat','perc','bass','stab','lead'):   # a second loud attack means it is not a one-shot
        h=441;d=20*np.log10(r[on::h]/r.max()+1e-4);again=[]                # level every 10 ms; a new hit is a jump of 7 dB to within 14 dB of the peak
        for k in range(9,len(d)-1):
            if d[k]>-14 and d[k]-d[max(0,k-5):k].min()>7 and (not again or k-again[-1]>8): again.append(k)
        hits=len(again)
        if hits: b=again[0];b=max(8,b-5+int(d[b-5:b].argmin()));x=x[:,:on+b*h];hits=0 if d[b]<-36 else hits       # it had died away first: a clean cut, no penalty
    end=on+int(np.nonzero(r[on:x.shape[1]]>r.max()*10**(-54/20))[0][-1])+1;y=x[:,on:end].copy()
    if y.shape[1]<.03*SR: return None,{'why':'too short'}
    a=min(44,y.shape[1]);y[:,:a]*=np.linspace(0,1,a);f=int(min(y.shape[1]*.25,.35*SR if hits==0 else .04*SR));y[:,-f:]*=np.cos(np.linspace(0,np.pi/2,f))**2
    return y,{'extra_hits':hits}
def cut_loop(x,q):
    e=flux(x);B=q['bpm'];tempos=B*np.linspace(.96,1.04,161);sc=[grid_score(e,t)[0] for t in tempos];i=int(np.argmax(sc));real=float(tempos[i]);info={'tempo_found':round(real,2),'grid':round(float(sc[i]),2)}
    off=real/B-1
    if q['kind']=='drums' and .002<abs(off)<.02 and sc[i]>.25:         # small drift on drums: varispeed it back
        x=signal.resample(x,int(x.shape[1]*real/B),axis=1);e=flux(x);off=0
    g=grid_score(e,B)[1];sixt=60/B/4*SR;beat=sixt*4;L=int(round(q['bars']*4*beat));fade=int(.03*SR if q['kind']!='pad' else .25*SR)
    first=np.argmax(np.abs(x).max(0)>.05*np.abs(x).max());cand=[int(g+768+k*sixt) for k in range(0,200)];cand=[c for c in cand if c>=first-sixt*.5 and c+L<=x.shape[1]]
    if not cand: return None,{'why':'too short to loop'}
    E=np.concatenate([[0]*3,e]);lowx=signal.sosfiltfilt(signal.butter(2,150,'low',fs=SR,output='sos'),x.mean(0))**2;best=None
    for c in cand:                                             # a good start has an attack on it and a continuation that matches it
        k=c//256;w=int(beat);att=E[max(0,k-2):k+4].max()/(E.max()+1e-9);low=lowx[c:c+w//2].mean()/(lowx.max()+1e-9)
        a,b=x[:,c:c+w].mean(0),x[:,c+L:c+L+w].mean(0);n=min(len(b),w)
        sim=0
        if n>.5*w: A,Bb=[np.log1p(100*np.abs(signal.stft(v[:n],SR,nperseg=2048)[2])).mean(1) for v in(a,b)];sim=float(np.corrcoef(A,Bb)[0,1])
        v=att+3*low+.7*sim-.02*(c-cand[0])/beat
        if best is None or v>best[0]: best=(v,c,sim)
    _,s,sim=best;s=max(0,s-88);y=x[:,s:s+L].copy()                 # 2 ms early so the first attack is whole
    if y.shape[1]<L: y=np.pad(y,((0,0),(0,L-y.shape[1])))
    pre=x[:,max(0,s-fade):s];pre=np.pad(pre,((0,0),(fade-pre.shape[1],0)));r=np.linspace(0,1,fade);y[:,-fade:]=y[:,-fade:]*(1-r)+pre*r    # end leads into what came before the start
    info.update(seam=round(sim,2),drift=round(abs(off)*100,2));return y,info
def pitch(x):
    m=x.mean(0);a=int(.04*SR);m=m[a:a+int(.5*SR)] if len(m)>a+4096 else m;m=m-m.mean()
    if len(m)<2048: return None
    r=signal.fftconvolve(m,m[::-1])[len(m)-1:];lo,hi=int(SR/1200),min(int(SR/30),len(r)-2)
    if hi<=lo: return None
    w=r[lo:hi]/(np.linspace(1,0,len(r)+1)[lo:hi]+.05);pk,_=signal.find_peaks(w)
    if not len(pk): return None
    good=pk[w[pk]>.88*w[pk].max()];k=good[0]+lo;c=r[k]/(r[0]+1e-9)
    if c<.45: return None
    d=(r[k+1]-r[k-1])/(2*(2*r[k]-r[k-1]-r[k+1])+1e-9);n=69+12*np.log2(SR/(k+d)/440);return float(n)
def chroma(x):
    f,_,Z=signal.stft(x.mean(0),SR,nperseg=8192);P=(np.abs(Z)**2).mean(1);ok=(f>60)&(f<2500);c=np.zeros(12);np.add.at(c,np.round(69+12*np.log2(f[ok]/440)).astype(int)%12,P[ok]**.5);return c/(c.sum()+1e-9)
KK={'major':[6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88],'minor':[6.33,2.68,3.52,5.38,2.6,3.53,2.54,4.75,3.98,2.69,3.34,3.17]}
def find_key(x):
    c=chroma(x);return max(((float(np.corrcoef(c,np.roll(KK[m],k))[0,1]),NOTES[k],m) for m in KK for k in range(12)))
def in_key(x,key):
    s=[0,2,3,5,7,8,10] if key[1]=='minor' else [0,2,4,5,7,9,11];c=chroma(x);r=NOTES.index(key[0]);c=np.maximum(0,c-np.median(c)*.5);return float(sum(c[(r+i)%12] for i in s)/(c.sum()+1e-9))

# ---------- 4. judge ----------
class Judge:
    """CLAP: does the sound match the words, and does it match its kind better than the other kinds?"""
    LAB={'kick':'a kick drum','snare':'a snare drum','clap':'a hand clap','hat':'a hi-hat cymbal','perc':'a percussion hit','bass':'a synth bass note','stab':'a synth chord stab','pad':'an ambient synth pad','lead':'a synth lead','vocal':'a human voice','riser':'a noise riser sweep','impact':'a deep cinematic impact','drums':'a drum loop'}
    def __init__(s):
        s.ok=False
        try:
            import torch;from transformers import ClapModel,ClapProcessor
            n='laion/clap-htsat-unfused';   # not larger_clap_music: its published conversion maps every text to one point
            s.t=torch;s.p=ClapProcessor.from_pretrained(n);s.m=ClapModel.from_pretrained(n).eval();s.lab=s.text(list(s.LAB.values()))
            if s.lab.std(0).mean()<1e-3: raise RuntimeError('judge model is collapsed')
            s.ok=True
        except Exception as e: print('CLAP judge off, using measurements only:',str(e)[:140])
    def _n(s,r):
        r=r if hasattr(r,'numpy') else r.pooler_output;r=r.detach().numpy();return r/np.linalg.norm(r,axis=1,keepdims=True)
    def text(s,l):
        with s.t.no_grad(): return s._n(s.m.get_text_features(**s.p(text=l,return_tensors='pt',padding=True)))
    def audio(s,x):
        y=signal.resample_poly(x.mean(0),160,147).astype(np.float32)
        with s.t.no_grad(): return s._n(s.m.get_audio_features(**s.p(audio=y,sampling_rate=48000,return_tensors='pt')))[0]
def taste():
    """Direction from binned to kept sounds. Needs three of each before it says anything."""
    if not RATE.exists(): return {}
    by={}
    for l in RATE.read_text().splitlines():
        r=json.loads(l)
        if r.get('emb'): by[r['id']]=r
    g={}
    for r in by.values(): g.setdefault(r['kind'],{0:[],1:[]})[int(r['keep'])].append(r['emb'])
    return {k:(lambda d:d/np.linalg.norm(d))(np.mean(v[1],0)-np.mean(v[0],0)) for k,v in g.items() if min(len(v[0]),len(v[1]))>=3}
cl=lambda v:float(min(1,max(0,v)))
def measure(x,q,info):
    m=dict(info);P=np.abs(np.fft.rfft(x.mean(0)*np.hanning(x.shape[1])))**2;f=np.fft.rfftfreq(x.shape[1],1/SR);T=P.sum()+1e-12
    m['centroid']=round(float((f*P).sum()/T));m['low']=round(float(P[f<150].sum()/T),2);side=((x[0]-x[1])**2).mean();mid=((x[0]+x[1])**2).mean()+1e-12;m['side']=round(float(side/(side+mid)),2)
    pk=np.abs(x).max();run=np.abs(x)>pk*.999;m['flat_top']=int(max((len(s) for s in ''.join('1' if v else '0' for v in run.max(0)).split('0')),default=0));m['seconds']=round(x.shape[1]/SR,3);p={}
    p['clean']=cl(1-(m['flat_top']-3)/12)*cl(1-(m['side']-.45)/.3)
    if q['loop']:
        p['timing']=cl((m['grid']-.1)/.4)*cl(1-(m['drift']-.3)/1.5);p['seam']=cl((m['seam']-.5)/.45)
        if q['kind']=='pad': p['timing']=.7
    else:
        lo,a,b=KINDS[q['kind']][3];c=m['centroid'];p['shape']=cl(m['low']/lo if lo else 1)*(1 if a<=c<=b else cl(1-abs(np.log2(max(c,1)/(a if c<a else b)))));p['single']=1/(1+.5*m.get('extra_hits',0))
        if q['kind']=='riser': e=(x**2).mean(0);h=len(e)//3;p['rise']=cl(np.log10((e[-h:].mean()+1e-9)/(e[:h].mean()+1e-9)))
        p['length']=cl(m['seconds']/{'kick':.2,'clap':.12,'snare':.15,'hat':.06,'perc':.08,'bass':.4,'stab':.3,'lead':.25,'vocal':.25,'pad':4,'riser':3,'impact':1.5}.get(q['kind'],.2))
        if q['kind']in('kick','snare','clap','hat','perc'):
            k=int(np.abs(x).max(0).argmax());p['attack']=cl(1-(k/SR-.03)/.08)
    if q['tonal'] and q['key'] and q['loop']: p['key']=cl((in_key(x,q['key'])-.6)/.3)
    m['parts']={k:round(v,2) for k,v in p.items()};return m
def make(q,n,eng,judge,seed=None,init=None,change=1.,keep=8,log=lambda i,n:None):
    OUT.mkdir(exist_ok=True);rs=np.random.default_rng(seed);seeds=[int(v) for v in rs.integers(1,2**31-1,n)];text=expand(q);bar=240/q['bpm'] if q['bpm'] else 0
    secs=(q['bars']+1.5)*bar+.5 if q['loop'] else KINDS[q['kind']][1];C=[];why={};tx=judge.text([q['prompt']])[0] if judge.ok else None;D=taste()
    for i,sd in enumerate(seeds):
        log(i,n);raw=eng(text,secs,sd,init=init,change=change);x,info=(cut_loop(raw,q) if q['loop'] else cut_shot(raw,q['kind']))
        if x is None: why[info['why']]=why.get(info['why'],0)+1;continue
        x=master(x,q['kind'])
        if q['tonal'] and not q['loop']:
            p=pitch(x)
            if p:
                if q['key']:                                       # tune the note to the root of the key, never more than 6 semitones
                    t=NOTES.index(q['key'][0]);d=(t-p+6)%12-6;x=master(signal.resample(x,int(x.shape[1]*2**(-d/12)),axis=1),q['kind']);p+=d
                info['note']=NOTES[int(round(p))%12]+str(int(round(p))//12-1)
        if q['tonal'] and q['loop']: _,k,md=find_key(x);info['key_found']=f'{k} {md}'
        m=measure(x,q,info);rule=float(np.prod([max(.02,v) for v in m['parts'].values()])**(1/len(m['parts'])));s=100*rule
        emb=None
        if judge.ok:
            emb=judge.audio(x);m['match']=round(float(emb@tx),3);m['kind_ok']=1.
            if q['kind'] in judge.LAB: z=np.exp(12*(judge.lab@emb));names=list(judge.LAB);m['kind_ok']=round(float(z[names.index(q['kind'])]/z.max()),2)
            s=100*(.45*rule+.35*cl(m['match']/.6)+.2*m['kind_ok'])
            if q['kind'] in D: m['taste']=round(float(emb@D[q['kind']]),3);s+=60*m['taste']
        m['score']=round(s,1);C.append(dict(x=x,m=m,seed=sd,emb=emb))
    log(n,n);C.sort(key=lambda c:-c['m']['score']);pick=[]
    while C and len(pick)<keep:                                    # best first, but skip near-copies of what is already picked
        j=max(range(len(C)),key=lambda i:C[i]['m']['score']-(25*max([0]+[cl((float(C[i]['emb']@p['emb'])-.85)/.15) for p in pick]) if C[i]['emb'] is not None else 0));pick.append(C.pop(j))
    pick.sort(key=lambda c:-c['m']['score']);slug=re.sub(r'[^a-z0-9]+','-',re.sub(r'\d+\s*-?bpm|\b\d\s*-?bars?\b|\b[a-g]\s?(#|b|sharp|flat)?\s*(minor|major|min|maj)\b','',q['prompt'].lower())).strip('-')[:40];run=time.strftime('%m%d-%H%M%S');res=[]
    for i,c in enumerate(pick):
        tag=(f"_{q['bpm']}bpm" if q['loop'] else '')+('_'+(c['m'].get('note') or c['m'].get('key_found','')).replace(' ','').replace('#','s') if q['tonal'] and (c['m'].get('note') or c['m'].get('key_found')) else '')
        name=f'{slug}{tag}_{run}-{i+1}.wav';sf.write(OUT/name,c['x'].T,SR,subtype='PCM_24')
        res.append(dict(id=name,file=name,kind=q['kind'],loop=q['loop'],seed=c['seed'],m=c['m'],emb=None if c['emb'] is None else [round(float(v),4) for v in c['emb']],q=q))
    with open(OUT/'log.jsonl','a') as f:
        for r in res: f.write(json.dumps(r)+'\n')
    return res,why

# ---------- 5. app ----------
ITEMS={};JOBS={};LOCK=threading.Lock()
def serve(eng,judge,port,open_it):
    def job(id,q,n,init,change):
        J=JOBS[id]
        try:
            with LOCK: r,why=make(q,n,eng,judge,init=init,change=change,log=lambda i,n:J.update(done=i))
            for v in r: ITEMS[v['id']]=v
            J.update(state='ready',items=[{k:v for k,v in x.items() if k!='emb'} for x in r],dropped=why)
        except Exception as e: import traceback;traceback.print_exc();J.update(state='failed',error=str(e)[:300])
    class H(BaseHTTPRequestHandler):
        def log_message(s,*a): pass
        def send(s,b,t='application/json',c=200):
            b=b if isinstance(b,bytes) else json.dumps(b).encode();s.send_response(c);s.send_header('Content-Type',t);s.send_header('Content-Length',str(len(b)));s.end_headers();s.wfile.write(b)
        def good(s): return s.headers.get('Host','').split(':')[0] in('localhost','127.0.0.1')
        def do_GET(s):
            if not s.good(): return s.send({'error':'local only'},c=403)
            if s.path=='/': return s.send((HERE/'app.html').read_bytes(),'text/html; charset=utf-8')
            if s.path.startswith('/job/'): return s.send(JOBS.get(s.path[5:],{'state':'failed','error':'unknown job'}))
            f=OUT/Path(s.path).name
            if s.path.startswith('/wav/') and f.suffix=='.wav' and f.is_file(): return s.send(f.read_bytes(),'audio/wav')
            s.send({'error':'not found'},c=404)
        def do_POST(s):
            if not s.good() or 'application/json' not in s.headers.get('Content-Type',''): return s.send({'error':'refused'},c=403)
            try: b=json.loads(s.rfile.read(min(int(s.headers.get('Content-Length',0)),10**5)))
            except ValueError: return s.send({'error':'bad request'},c=400)
            if s.path=='/make':
                src=ITEMS.get(b.get('like') or '');init=None;change=1.
                if src: q=src['q'];x,_=sf.read(OUT/src['file'],always_2d=True);init=x.T;init=np.tile(init,(1,3)) if q['loop'] else init;change=min(1.,max(.2,float(b.get('change',.6))))
                else:
                    if not str(b.get('prompt','')).strip(): return s.send({'error':'Type a prompt first.'},c=400)
                    q=parse(str(b['prompt'])[:400],b.get('mode') if b.get('mode') in('loop','one-shot') else 'auto',int(b['bars']) if b.get('bars') else None)
                n=max(8,min(64,int(b.get('n',16))));id=uuid.uuid4().hex[:10];JOBS[id]=dict(state='working',done=0,n=n,q=q);threading.Thread(target=job,args=(id,q,n,init,change),daemon=True).start();return s.send({'job':id})
            if s.path=='/rate' and b.get('id') in ITEMS:
                r=ITEMS[b['id']];keep=bool(b.get('keep'))
                with open(RATE,'a') as f: f.write(json.dumps(dict(id=r['id'],kind=r['kind'],keep=keep,emb=r['emb']))+'\n')
                d=OUT/'kept'/r['file']
                if keep: d.parent.mkdir(exist_ok=True);d.write_bytes((OUT/r['file']).read_bytes())
                elif d.exists(): d.unlink()
                return s.send({'ok':True,'learning':r['kind'] in taste()})
            s.send({'error':'not found'},c=404)
    S=ThreadingHTTPServer(('127.0.0.1',port),H);u=f'http://localhost:{port}';print('Sample generator is running at',u,'- close this window to stop it.')
    if open_it: webbrowser.open(u)
    S.serve_forever()
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('-p','--prompt');a.add_argument('-n',type=int,default=16);a.add_argument('--mode',default='auto',choices=['auto','loop','one-shot']);a.add_argument('--bars',type=int);a.add_argument('--seed',type=int);a.add_argument('--keep',type=int,default=8);a.add_argument('--threads',type=int);a.add_argument('--precision',default='w8a8',choices=['w8a8','fp32']);a.add_argument('--port',type=int,default=8420);a.add_argument('--no-browser',action='store_true');o=a.parse_args()
    eng=Engine(o.threads,o.precision);judge=Judge()
    if o.prompt:
        q=parse(o.prompt,o.mode,o.bars);print({k:v for k,v in q.items() if k!='prompt'},'\n ',expand(q));t=time.time();r,why=make(q,o.n,eng,judge,o.seed,keep=o.keep)
        for v in r: m=v['m'];print(f"{m['score']:6}  {v['file']}  {m['seconds']}s",{k:m[k] for k in('match','kind_ok','note','key_found','tempo_found','grid','drift','seam','extra_hits','centroid','low','taste') if k in m},m['parts'])
        print('dropped',why,f'{time.time()-t:.0f}s')
    else: serve(eng,judge,o.port,not o.no_browser)
