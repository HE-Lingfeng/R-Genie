"""Extract training pairs and test sources from the REditBench Parquet release."""
import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq


def parquet_rows(root, split, images=()):
    shards = sorted((root / 'data').glob(f'{split}-*.parquet'))
    if not shards:
        raise FileNotFoundError(f'No Parquet shards for {split}')
    columns = ['id', 'instruction', 'source_group', 'source_sha256']
    if 'target' in images:
        columns.append('target_sha256')
    columns.extend(f'{name}_image' for name in images)
    for path in shards:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=columns):
            yield from batch.to_pylist()


def validation_ids(train, test, size, seed):
    test_groups = {row['source_group'] for row in test}
    test_hashes = {row['source_sha256'] for row in test}
    groups = defaultdict(list)
    source_groups = {}
    for row in train:
        group, digest = row['source_group'], row['source_sha256']
        if group in test_groups or digest in test_hashes:
            raise ValueError('A source appears in both the published train and test splits')
        if source_groups.setdefault(digest, group) != group:
            raise ValueError('One source image is assigned to multiple source groups')
        groups[group].append(row['id'])
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    selected = set()
    for group in order:
        if len(selected) + len(groups[group]) <= size:
            selected.update(groups[group])
        if len(selected) == size:
            return selected
    raise ValueError('Validation size cannot be met without splitting a source group')


def save_image(root, key, kind, image, expected):
    contents = image['bytes']
    if not contents or hashlib.sha256(contents).hexdigest() != expected:
        raise ValueError(f'SHA-256 mismatch or missing bytes: {key}/{kind}')
    suffix = Path(image['path'] or '').suffix.lower()
    if suffix not in {'.jpg', '.jpeg', '.png', '.webp'}:
        suffix = '.img'
    relative = Path('images') / key / f'{kind}{suffix}'
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(contents)
    return relative.as_posix()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parquet', required=True, type=Path, help='Downloaded Hugging Face snapshot')
    parser.add_argument('--output', type=Path, default=Path('artifacts/reditbench'))
    parser.add_argument('--validation-size', type=int, default=500)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    train = list(parquet_rows(args.parquet, 'train'))
    test = list(parquet_rows(args.parquet, 'test'))
    ids = [row['id'] for row in train + test]
    if (len(ids) != len(set(ids))
            or any(not isinstance(key, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', key) for key in ids)):
        raise ValueError('Input has duplicate or invalid sample IDs')
    if not 0 < args.validation_size < len(train):
        raise ValueError('Validation size must leave at least one fitting sample')
    validation = validation_ids(train, test, args.validation_size, args.seed)

    manifest_dir = args.output / 'manifests'
    if (manifest_dir / 'audit.json').exists():
        raise FileExistsError(f'A prepared dataset already exists at {args.output}')
    manifest_dir.mkdir(parents=True, exist_ok=True)
    counts = {'train': 0, 'validation': 0, 'test': 0}
    with (manifest_dir / 'train.jsonl').open('w') as fitting, \
            (manifest_dir / 'validation.jsonl').open('w') as development, \
            (manifest_dir / 'test.jsonl').open('w') as held_out:
        for split, images in [('train', ('source', 'target')), ('test', ('source',))]:
            for row in parquet_rows(args.parquet, split, images):
                key = row['id']
                for kind in images:
                    row[kind] = save_image(args.output, key, kind, row.pop(f'{kind}_image'), row[f'{kind}_sha256'])
                destination = 'validation' if key in validation else split
                sink = {'train': fitting, 'validation': development, 'test': held_out}[destination]
                sink.write(json.dumps(row, ensure_ascii=False) + '\n')
                counts[destination] += 1
    audit = {'protocol': 'reditbench_parquet_grouped_validation', 'seed': args.seed, 'counts': counts}
    (manifest_dir / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit))


if __name__ == '__main__':
    main()
