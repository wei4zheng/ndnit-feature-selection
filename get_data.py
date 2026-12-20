"""Download the three public data sets into data/ (two from UCI, one from Mendeley Data)."""
import argparse
import hashlib
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path

UCI = 'https://archive.ics.uci.edu/static/public/'
SETS = {'taiwan_china': UCI+'572/taiwanese+bankruptcy+prediction.zip',
        'poland': UCI+'365/polish+companies+bankruptcy+data.zip'}
SHA256 = {       # files used in the paper
    'taiwan_china/data.csv': '67bf2e7c75490f7ad3f76bbce57d49cdc25967cdab607527b94f944863fa14d8',
    'poland/1year.arff': '978ce71a4809e964dda43d46a368c27a1a36df1e0b6345f215473ec9c3b12add',
    'poland/2year.arff': 'ec67460055735857b84a73d961193e2b7313147c1b93d900f08400e4071bdb7c',
    'poland/3year.arff': '662617d2f90bfd17223595e50a0ac7007f9ee7915cfb519dee0422b31dd13ebc',
    'poland/4year.arff': 'ae11434f0823d6208142ac5a4e83b4f3d7bcf4e827b330a798fdd6590bd9f5cb',
    'poland/5year.arff': 'cb3f6f250ac46bd8d18e9a222f489fe8ee3e396fcec18959f5a0ef8e8169b2fc'}

SLOVAKIA = 'https://data.mendeley.com/public-api/datasets/j89csb932y/files?folder_id=root&version=2'
SLOVAKIA_SHA256 = 'f6fcbb6e3ddee9750b36ef96c0b19e303da08a66d67a13723031508ffbd19802'   # names and contents


def fetch(url):
    request = urllib.request.Request(url, headers={'User-Agent': 'python-urllib'})
    with urllib.request.urlopen(request, timeout=120) as answer:
        return answer.read()


def slovakia(folder):
    """32 CSV files, doi 10.17632/j89csb932y.2."""
    print('downloading', SLOVAKIA, flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    total = hashlib.sha256()
    listing = [f for f in json.loads(fetch(SLOVAKIA)) if f['filename'].endswith('.csv')]
    for f in sorted(listing, key=lambda f: f['filename']):
        details = f['content_details']
        for wait in (3, 5, 10, 20, 40, 0):      # a busy server answers with an error message
            content = fetch(details['download_url'])
            if hashlib.sha256(content).hexdigest() == details['sha256_hash']:
                break
            time.sleep(wait)
        else:
            raise SystemExit(f"{f['filename']}: the server is busy, please try again later")
        (folder/Path(f['filename']).name).write_bytes(content)
        total.update(f['filename'].encode()+content)
    same = total.hexdigest() == SLOVAKIA_SHA256
    print(f'  slovakia: {len(listing)} files', 'ok' if same
          else 'WARNING: differ from the files used in the paper')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path(__file__).resolve().parent/'data')
    p.add_argument('--taiwan_china', default=SETS['taiwan_china'],
                   help='other address of the zip file')
    p.add_argument('--poland', default=SETS['poland'], help='other address of the zip file')
    args = p.parse_args()
    for name in SETS:
        print('downloading', getattr(args, name), flush=True)
        archive = zipfile.ZipFile(io.BytesIO(fetch(getattr(args, name))))
        for member in archive.namelist():
            key = f'{name}/{Path(member).name}'
            if key in SHA256:
                content = archive.read(member)
                file = args.data/key
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(content)
                same = hashlib.sha256(content).hexdigest() == SHA256[key]
                print(' ', key, 'ok' if same else 'WARNING: differs from the file used in the paper')
    slovakia(args.data/'slovakia')


if __name__ == '__main__':
    main()
