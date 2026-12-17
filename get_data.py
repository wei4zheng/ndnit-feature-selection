"""Download the two data sets from the UCI Machine Learning Repository into data/."""
import argparse
import hashlib
import io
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path(__file__).resolve().parent/'data')
    p.add_argument('--taiwan_china', default=SETS['taiwan_china'],
                   help='other address of the zip file')
    p.add_argument('--poland', default=SETS['poland'], help='other address of the zip file')
    args = p.parse_args()
    for name in SETS:
        print('downloading', getattr(args, name), flush=True)
        with urllib.request.urlopen(getattr(args, name)) as answer:
            archive = zipfile.ZipFile(io.BytesIO(answer.read()))
        for member in archive.namelist():
            key = f'{name}/{Path(member).name}'
            if key in SHA256:
                content = archive.read(member)
                file = args.data/key
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(content)
                same = hashlib.sha256(content).hexdigest() == SHA256[key]
                print(' ', key, 'ok' if same else 'WARNING: differs from the file used in the paper')


if __name__ == '__main__':
    main()
