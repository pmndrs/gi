import struct,json
from pathlib import Path
src=Path('artifacts/native/capsaicin/scenes/two-room.glb')
raw=src.read_bytes()
n=struct.unpack_from('<I',raw,12)[0]
j=json.loads(raw[20:20+n])
j['extensions']['KHR_lights_punctual']['lights'][0]['range']=10000
j['cameras'][0]['perspective'].update(znear=.05,zfar=2000.)
out=json.dumps(j,separators=(',',':')).encode()
out+=b' '*((-len(out))%4)
src.with_name('aligned.glb').write_bytes(raw[:8]+struct.pack('<II',len(raw)+len(out)-n,len(out))+b'JSON'+out+raw[20+n:])
