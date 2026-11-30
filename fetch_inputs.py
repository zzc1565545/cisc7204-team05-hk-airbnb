from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen
import hashlib
import json
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
SOURCES = {
    'listings.csv.gz': 'https://data.insideairbnb.com/china/hk/hong-kong/2026-06-27/data/listings.csv.gz',
    'reviews.csv.gz': 'https://data.insideairbnb.com/china/hk/hong-kong/2026-06-27/data/reviews.csv.gz',
    'lid.176.bin': 'https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin',
}

def fetch(pair):
    name, url = pair
    folder = ROOT / ('models' if name.endswith('.bin') else 'data/raw')
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / name
    if not destination.exists():
        pending = destination.with_suffix(destination.suffix + '.part')
        request = Request(url, headers={'User-Agent': 'CISC7204-Team05-academic-project/1.0'})
        with urlopen(request, timeout=90) as response, pending.open('wb') as output:
            while block := response.read(1024 * 1024):
                output.write(block)
        if name.endswith('.gz'):
            assert pending.open('rb').read(2) == b'\x1f\x8b', 'Not a gzip dataset'
        pending.replace(destination)
    sha = hashlib.file_digest(destination.open('rb'), 'sha256').hexdigest()
    result = {'name': name, 'url': url, 'bytes': destination.stat().st_size,
              'sha256': sha, 'path': str(destination),
              'retrieved_utc': datetime.now(timezone.utc).isoformat()}
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result

if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=3) as pool:
        manifest = list(pool.map(fetch, SOURCES.items()))
    (ROOT / 'input-manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
