"""Run the experiment for one task, e.g.

    python run.py --task P1 --flags add

Writes one JSON file per outer fold to results/<setting>/. Finished folds are skipped, so an
interrupted run continues where it stopped.
"""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from ndnit import SEED, cuda
from ndnit.data import DATA, LATER, TASKS, load
from ndnit.experiment import flags_fold, fold, init
from ndnit.ranking import METHODS

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('--task', required=True, choices=TASKS)
    p.add_argument('--flags', default='none', choices=('none', 'add', 'only'),
                   help='columns for missing values: none (round 1), add (final version),\n'
                        'only (these columns alone, no selection)')
    p.add_argument('--methods', nargs='+', default=METHODS, choices=METHODS)
    p.add_argument('--radius', type=float, default=.15, help='neighborhood radius')
    p.add_argument('--no-clip', action='store_true', help='omit winsorizing')
    p.add_argument('--folds', type=int, nargs='+', default=range(20), choices=range(20))
    p.add_argument('--out-of-time', action='store_true',
                   help='task S: train on the firms of 2013-2014, test on those of 2015-2016')
    p.add_argument('--backend', default='auto', choices=('auto', 'cpu', 'cuda'),
                   help='where the neighborhoods are counted; the results are identical')
    p.add_argument('--workers', type=int, default=16, help='processes for model fitting')
    p.add_argument('--rankers', type=int, default=2,
                   help='processes for the neighborhoods (about 2 GB of memory each)')
    p.add_argument('--parallel-folds', type=int, default=3)
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--out', type=Path, default=ROOT/'results')
    args = p.parse_args()
    methods = tuple(m for m in METHODS if m in args.methods)
    backend = args.backend
    if backend == 'auto':
        backend = 'cuda' if cuda.available() else 'cpu'
    clip = not args.no_clip
    setting = args.flags
    if args.radius != .15:
        setting += f'_r{args.radius}'
    if not clip:
        setting += '_noclip'
    if args.out_of_time:
        if args.task != 'S':
            p.error('--out-of-time needs --task S')
        setting, args.folds = setting+'_time', [LATER]
    dest = args.out/setting
    dest.mkdir(parents=True, exist_ok=True)
    x, y, cols, altman = load(args.task, args.flags, args.data)
    config = dict(task=args.task, flags=args.flags, radius=args.radius, clip=clip, seed=SEED,
                  methods=list(methods) if args.flags != 'only' else [], altman=altman, columns=cols,
                  data_hash=hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest())
    initargs = (args.task, args.flags, args.radius, clip, backend, args.data)
    print(f'{args.task}: {x.shape[0]} records, {y.sum()} bankrupt, {x.shape[1]} columns; '
          f'neighborhoods on {backend}', flush=True)
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=initargs) as cpu, \
         ProcessPoolExecutor(args.rankers, initializer=init, initargs=initargs) as ranker:
        def execute(f):
            file = dest/f'{args.task}_{f:02}.json'
            if file.exists():
                if json.loads(file.read_text(encoding='utf8'))['config'] != config:
                    raise ValueError(f'{file} was made with other settings; choose another --out')
                print('skip', file.name, flush=True)
                return
            start = perf_counter()
            if args.flags == 'only':
                result = flags_fold(f, len(cols), cpu)
            else:
                result = fold(f, len(cols), altman, cpu, ranker, methods)
            result.update(config=config, seconds=perf_counter()-start)
            tmp = file.with_suffix('.tmp')
            tmp.write_text(json.dumps(result, allow_nan=False), encoding='utf8')
            tmp.replace(file)
            print('done', file.name, f'{result["seconds"]:.0f} s', flush=True)
        with ThreadPoolExecutor(args.parallel_folds) as folds:
            list(folds.map(execute, args.folds))


if __name__ == '__main__':
    main()
