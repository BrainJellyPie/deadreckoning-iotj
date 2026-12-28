"""Downloads the input data from Zenodo and compares the checksums. Files that are complete are kept. usage: download_data.py [gofer pt medeu purpleair feds]  ->  $DR_CACHE/raw"""
import hashlib, os, sys, urllib.request
RAW = os.environ['DR_CACHE'] + '/raw/'; FILES = dict(
    gofer=[(14642378, 'GOFER.zip', '8d495af1e4a0ed77df35b5a15d5ebb04')],
    pt=[(16279793, 'ZENODO_PT-FireSprd_v2.0.zip', '55b13e6e947114c1f14d5a7e23dcb4c7')],
    medeu=[(18200075, 'FireSpread_MedEU.zip', 'dc4de320f20b1f05cbd3bee4b688168b')],
    purpleair=[(15501245, '404_buchholz.zip', '4ebbb26d8372ec8bf42589d54d89a6a5')],
    feds=[(15261836, f'feds_western_us_{y}_af_postprocessed.parquet', m) for y, m in ((2014, 'b17a1e6d1b604af7bcaf8400fd8a94b5'), (2015, '3295d8813fc7079dbef53af571e66499'), (2016, 'aec9d39b39f2929fd530999a95f947e6'), (2017, 'e126db742c351f2a36513a7589583a88'), (2018, 'af247e00540ed1e17ebeabe4fd5ce3f3'))])


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        while b := f.read(1 << 20): h.update(b)
    return h.hexdigest()


os.makedirs(RAW, exist_ok=True)
for k in sys.argv[1:] or FILES:
    for record, name, checksum in FILES[k]:
        if not (os.path.exists(RAW + name) and md5(RAW + name) == checksum):
            print('downloading', name, flush=True); urllib.request.urlretrieve(f'https://zenodo.org/api/records/{record}/files/{name}/content', RAW + name + '.part'); assert md5(RAW + name + '.part') == checksum, name + ': wrong checksum'; os.replace(RAW + name + '.part', RAW + name)
        print('complete', name, flush=True)
