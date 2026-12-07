"""Run R-Genie on source photographs and instructions from a held-out manifest."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from PIL import Image

from models import MAGVITv2
from training.data import (
    distributed_device, image_tensor, load_model, load_tokenizer, read_feature,
    read_records, require_weights, sha256, text_batch,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, help='Training run config.yaml')
    parser.add_argument('--checkpoint', required=True, help='Training run best.pt')
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--split', choices=('validation', 'test'), default='test')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()

    device, rank, world = distributed_device()
    config = OmegaConf.load(args.config)
    args.output.mkdir(parents=True, exist_ok=True)
    identity_path = args.output / 'identity.json'
    if identity_path.exists():
        raise FileExistsError('Output already contains completed inference; choose a fresh directory')

    manifest = Path(config.dataset.manifests) / f'{args.split}.jsonl'
    records = read_records(manifest)
    feature_root = Path(config.dataset.features)
    feature_identity_path = feature_root / 'identity.json'
    feature_identity = json.loads(feature_identity_path.read_text())
    identity = {'manifest_sha256': sha256(manifest), 'split': args.split,
                'inference': OmegaConf.to_container(config.inference, resolve=True),
                'source_only': True, 'checkpoint_sha256': sha256(args.checkpoint),
                'feature_manifest_sha256': sha256(feature_identity_path)}
    if feature_identity['manifest_sha256'].get(args.split) != identity['manifest_sha256']:
        raise ValueError('Qwen feature cache does not match the requested manifest')

    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    training_identity = saved['identity']
    if OmegaConf.to_container(config, resolve=True) != training_identity['config']:
        raise ValueError('Inference config differs from the selected training config')
    if identity['feature_manifest_sha256'] != training_identity['feature_manifest_sha256']:
        raise ValueError('Qwen feature cache differs from the selected training run')
    current_base = {p.name: sha256(p) for p in require_weights(config.model.showo_path)}
    if current_base != training_identity['base_weights_sha256']:
        raise ValueError('Show-o base checkpoint differs from training')
    vq_weights = {p.name: sha256(p) for p in require_weights(config.model.vq_path)}
    if vq_weights != training_identity['token_cache']['vq_weight_sha256']:
        raise ValueError('MAGVIT-v2 weights differ from the training token cache')

    model = load_model(config)
    expected = {name for name, param in model.named_parameters() if param.requires_grad}
    if set(saved['model']) != expected:
        raise ValueError('Checkpoint does not match the R-Genie trainable parameters')
    model.load_state_dict(saved['model'], strict=False)
    for param in model.parameters():
        if not param.requires_grad:
            param.data = param.data.to(torch.bfloat16)
    model.to(device).eval()
    tokenizer, special = load_tokenizer(config.model.get('tokenizer_path'))
    vq = MAGVITv2.from_pretrained(config.model.vq_path, low_cpu_mem_usage=False).to(device).eval()
    run_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    predictions = []
    with torch.inference_mode():
        for row in records[rank::world]:
            key = row['id']
            dest = args.output / f'{key}.png'
            receipt = dest.with_suffix('.json')
            if receipt.exists():
                item = json.loads(receipt.read_text())
                if item['run_sha256'] != run_hash or item['sha256'] != sha256(dest):
                    raise ValueError(f'Existing result differs from the requested run: {key}')
                predictions.append(item)
                continue
            source = args.data / row['source']
            if sha256(source) != row['source_sha256']:
                raise ValueError(f'Source image changed: {key}')
            readout, visual = read_feature(feature_root / f'{key}.pt', row, feature_identity['sha256'][key])
            codes = vq.get_code(image_tensor(source)[None].to(device))
            text, valid = text_batch(tokenizer, [row['instruction']], device, config.dataset.max_text_length)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                edited, attention, mask = model.edit(
                    codes, text, valid, special, readout=readout[None].to(device),
                    visual=visual[None].to(device), steps=config.inference.steps,
                    region_ratio=config.inference.region_ratio,
                )
            pixels = vq.decode_code(edited).clamp(-1, 1)[0]
            array = ((pixels.permute(1, 2, 0).cpu().float().numpy() + 1) * 127.5).round().astype('uint8')
            image = Image.fromarray(array).resize((512, 512), Image.Resampling.BICUBIC)
            temporary = dest.with_suffix('.png.tmp')
            image.save(temporary, format='PNG')
            temporary.replace(dest)
            np.savez_compressed(dest.with_name(f'{key}-prior.npz'),
                                attention=attention.cpu().numpy(), mask=mask.cpu().numpy())
            item = {'id': key, 'prediction': dest.name, 'sha256': sha256(dest), 'run_sha256': run_hash}
            temporary = receipt.with_suffix('.tmp')
            temporary.write_text(json.dumps(item) + '\n')
            temporary.replace(receipt)
            predictions.append(item)
            print(f'rank={rank} generated={key}', flush=True)

    shard = args.output / f'predictions-rank{rank}.jsonl'
    shard.write_text(''.join(json.dumps(row) + '\n' for row in predictions))
    if world > 1:
        dist.barrier()
    if rank == 0:
        merged = {
            item['id']: item for worker in range(world)
            for item in read_records(args.output / f'predictions-rank{worker}.jsonl', allow_empty=True)
        }
        if merged.keys() != {row['id'] for row in records}:
            raise ValueError('Missing sharded predictions')
        (args.output / 'predictions.jsonl').write_text(
            ''.join(json.dumps(merged[row['id']]) + '\n' for row in records)
        )
        identity_path.write_text(json.dumps(identity, indent=2) + '\n')

    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
