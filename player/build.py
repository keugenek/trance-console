"""Puts the sound kit into the player: python player/build.py -> dist/trance-console.html
kit.json maps a sound name to files. "m" is the MIDI note the file was recorded at; leave it out for unpitched sounds."""
import base64,json
from pathlib import Path
here=Path(__file__).resolve().parent;kit=json.loads((here/'kit/kit.json').read_text())
data={n:[{'d':base64.b64encode((here/'kit'/x['file']).read_bytes()).decode(),**({'m':x['m']} if 'm' in x else {})} for x in l] for n,l in kit.items()}
src=(here/'player.src.html').read_text(encoding='utf-8');mark='/*KIT*/{}'
assert src.count(mark)==1
out=here.parent/'dist/trance-console.html';out.parent.mkdir(exist_ok=True);out.write_text(src.replace(mark,json.dumps(data,separators=(',',':'))),encoding='utf-8',newline='\n');print(out,out.stat().st_size//1024,'KB')
