"""CPU-only official pinned Chronos download; run on the 5090 host."""
from pathlib import Path
import hashlib
import json
import subprocess
import time
import re
from concurrent.futures import ThreadPoolExecutor

ROOT = Path('/data0/haoxiang/models/chronos-t5-large-tstm')
REVISION = '0e46c9c7e2e9f74b53db0617fdfcfe42a413e54a'
FILES = {'config.json': (1117, None), 'generation_config.json': (142, None),
         'model.safetensors': (2835915592, 'dad1e592a5ba771788d47fd3868f174eeb07e7ca0c4d6dc5ab77674952f452e1')}


def ranged_download(url, partial, size):
    """Small bounded requests avoid a stalled long-lived CDN connection."""
    parts = ROOT/'parts4m'
    parts.mkdir(exist_ok=True)
    chunk = 4*1024*1024
    url = url.replace('https://huggingface.co/', 'https://hf-mirror.com/')
    def fetch(start):
        end = min(size, start+chunk)-1
        path = parts/f'{start:012d}'
        headers = path.with_suffix('.headers')
        complete = path.with_suffix('.ok')
        wanted = end-start+1
        if complete.exists() and path.exists() and path.stat().st_size == wanted:
            return path
        for attempt in range(12):
            result = subprocess.run(['curl','-fL','-sS','--connect-timeout','10',
                '--max-time','90','-r',f'{start}-{end}','-D',str(headers),
                '-o',str(path),url+f'?download=true&chunk={start}'])
            correct_range = (headers.exists() and re.search(
                rf'content-range:\s*bytes\s+{start}-{end}/{size}',
                headers.read_text(errors='replace'), re.I))
            if result.returncode == 0 and path.stat().st_size == wanted and correct_range:
                complete.write_text('verified range and length')
                return path
            time.sleep(1+attempt)
        raise RuntimeError(f'Failed range {start}-{end}')
    starts = list(range(0,size,chunk))
    with ThreadPoolExecutor(max_workers=32) as pool:
        for index, path in enumerate(pool.map(fetch, starts),1):
            if index%16 == 0 or index==len(starts):
                print('ranges',index,'/',len(starts),flush=True)
    with partial.open('wb') as out:
        for start in starts:
            with (parts/f'{start:012d}').open('rb') as stream:
                for block in iter(lambda: stream.read(8*1024*1024),b''):
                    out.write(block)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, (size, expected) in FILES.items():
        target = ROOT / name
        partial = target.with_suffix(target.suffix + '.partial')
        if not target.exists():
            url = f'https://huggingface.co/amazon/chronos-t5-large/resolve/{REVISION}/{name}'
            print('downloading', name, size, flush=True)
            if size > 1024**3:
                ranged_download(url,partial,size)
            else:
                subprocess.run(['curl','-fL','--retry','3','--max-time','60',
                                '-C','-','-o',str(partial),url],check=True)
            if partial.stat().st_size != size:
                raise ValueError(f'{name}: unexpected byte length')
            partial.replace(target)
        digest = hashlib.sha256()
        with target.open('rb') as stream:
            for block in iter(lambda: stream.read(8*1024*1024), b''):
                digest.update(block)
        actual = digest.hexdigest()
        if target.stat().st_size != size or expected and actual != expected:
            raise ValueError(f'{name}: checksum/size verification failed')
        results[name] = {'bytes': size, 'sha256': actual}
        print('verified', name, results[name], flush=True)
    manifest = {'repository': 'amazon/chronos-t5-large', 'revision': REVISION,
                'files': results, 'verified_at_unix': time.time()}
    (ROOT/'download_manifest.json').write_text(json.dumps(manifest, indent=2))
    print('COMPLETE', json.dumps(manifest), flush=True)


if __name__ == '__main__':
    main()
