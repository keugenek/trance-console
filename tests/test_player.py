"""Plays the built page in headless Chromium: python tests/test_player.py
Needs: pip install playwright && playwright install chromium, and internet for Strudel (or STRUDEL_MODULES=path/to/node_modules)."""
import os
from pathlib import Path
from playwright.sync_api import sync_playwright
PAGE=(Path(__file__).resolve().parent.parent/'dist/trance-console.html').as_uri();MOD=os.environ.get('STRUDEL_MODULES')
PEAK="""async ms=>{const m=__t.N().meter,b=new Float32Array(m.fftSize);let p=0,e=performance.now()+ms;while(performance.now()<e){m.getFloatTimeDomainData(b);for(const x of b)p=Math.max(p,Math.abs(x));await new Promise(r=>setTimeout(r,20))}return p}"""
with sync_playwright() as p:
    g=p.chromium.launch(args=['--autoplay-policy=no-user-gesture-required']).new_page(viewport={'width':1200,'height':1000});errors=[];g.on('pageerror',lambda e:errors.append(str(e)))
    if MOD: g.route('https://unpkg.com/**',lambda q:q.fulfill(path=MOD+'/'+q.request.url.split('unpkg.com/')[1].replace('@1.4.0','').replace('@8.14.0',''),content_type='text/javascript',headers={'Access-Control-Allow-Origin':'*'}))
    g.goto(PAGE);g.wait_for_function('window.__t&&__t.S.code',timeout=60000)
    bad=g.evaluate("(()=>{let b=0;for(const s of ['trance','house','acid','melodic'])for(let i=0;i<40;i++)if(!__t.apply(__t.program(s,i)))b++;return b})()");assert bad==0,f'{bad} generated programs do not run'
    g.click('#play')
    for s in ['trance','house','acid','melodic']:
        g.select_option('#style',s);g.wait_for_timeout(2200);v=g.evaluate(PEAK,1500);assert .1<v<.95,(s,v);print(s,'peak',round(v,2))
    before=g.evaluate('__t.S.code')
    for code in ['kick: s("bd*4").nope(2)','kick: s("bd*4").constructor("x")()','lead: fetch("x")','kick: window.location']:
        g.fill('#code',code);g.click('#run');assert g.evaluate('__t.S.code')==before,code
    g.select_option('#style','trance');g.locator('.st[data-i="0"][data-s="14"]').click();assert 'kick: s("bd").struct("x ~ ~ ~ x ~ ~ ~ x ~ ~ ~ x ~ x ~")' in g.evaluate('__t.S.code')
    g.evaluate('()=>__t.midi([0x99,37,100])');g.evaluate('()=>__t.midi([0xb0,70,0])');assert g.evaluate('__t.S.want[1]===0&&__t.S.k[0]===0')
    assert not errors,errors
print('all passed')
