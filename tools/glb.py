import struct,json,sys
b=open(sys.argv[1],'rb').read(); L=struct.unpack_from('<I',b,12)[0]; j=json.loads(b[20:20+L])
for m in j['materials']: print(m['name'],json.dumps(m.get('extensions')),'occlusion' if 'occlusionTexture' in m else '')
print([a['name'] for a in j.get('animations',[])],'joints',[len(s['joints']) for s in j.get('skins',[])])
