"""Extract frozen Qwen3.5 source-readout and visual features for R-Genie."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import transformers
from PIL import Image, ImageOps
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

from training.data import read_records, sha256

FRAMING = (
    'Consider the source image and the implicit image-editing instruction below. Identify the visible target '
    'that the instruction refers to, and the requested visual operation. Instruction: '
)
TARGET_CUE = 'The intended visible target object is'


def extract(model, processor, source, instruction, device):
    with Image.open(source) as opened:
        image = ImageOps.exif_transpose(opened).convert('RGB').resize((512, 512), Image.Resampling.BICUBIC)
    messages = [{'role': 'user', 'content': [
        {'type': 'image', 'image': image}, {'type': 'text', 'text': FRAMING + instruction},
    ]}]
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=False,
        tokenize=True, return_dict=True, return_tensors='pt',
    )
    suffix = processor.tokenizer(TARGET_CUE, add_special_tokens=False, return_tensors='pt').input_ids
    inputs['input_ids'] = torch.cat((inputs.input_ids, suffix), dim=1)
    for key, fill in (('attention_mask', 1), ('mm_token_type_ids', 0), ('token_type_ids', 0)):
        if key in inputs:
            inputs[key] = torch.cat((inputs[key], torch.full_like(suffix, fill, dtype=inputs[key].dtype)), dim=1)
    inputs = inputs.to(device)
    image_tokens = inputs.input_ids[0] == model.config.image_token_id
    if int(image_tokens.sum()) != 256:
        raise ValueError('Expected the 16 × 16 Qwen visual token grid')
    captured = []
    hook = model.model.visual.register_forward_hook(
        lambda _module, _args, output: captured.append(output.pooler_output.detach())
    )
    try:
        with torch.inference_mode():
            output = model.model(**inputs, use_cache=False, return_dict=True)
    finally:
        hook.remove()
    if len(captured) != 1 or tuple(captured[0].shape) != (256, 2560):
        raise ValueError('Unexpected Qwen3.5-4B visual feature shape')
    readout = output.last_hidden_state[0, -1]
    if tuple(readout.shape) != (2560,) or not torch.isfinite(readout).all() or not torch.isfinite(captured[0]).all():
        raise ValueError('Unexpected or non-finite Qwen3.5-4B features')
    return readout.to(device='cpu', dtype=torch.bfloat16), captured[0].to(device='cpu', dtype=torch.bfloat16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path, help='Local Qwen3.5-4B snapshot')
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--manifests', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    finished = args.output / 'identity.json'
    if finished.exists():
        raise FileExistsError(f'Feature cache already exists at {args.output}')

    files = {split: args.manifests / f'{split}.jsonl' for split in ('train', 'validation', 'test')}
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('Qwen feature extraction requires CUDA')
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True,
    ).eval().requires_grad_(False)
    model.model.language_model.config._attn_implementation = 'eager'
    model.model.to(device)

    hashes = {}
    for split, path in files.items():
        rows = read_records(path)
        for row in rows:
            key = row['id']
            source = args.data / row['source']
            if key in hashes or sha256(source) != row['source_sha256']:
                raise ValueError(f'Duplicate ID or changed source image: {key}')
            readout, visual = extract(model, processor, source, row['instruction'], device)
            destination = args.output / f'{key}.pt'
            temporary = destination.with_suffix('.tmp')
            torch.save({'readout': readout, 'visual': visual, 'source_sha256': row['source_sha256'],
                        'instruction_sha256': hashlib.sha256(row['instruction'].encode()).hexdigest()}, temporary)
            temporary.replace(destination)
            hashes[key] = sha256(destination)
        print(f'{split}: cached {len(rows)} source features', flush=True)
    identity = {'source_only': True, 'manifest_sha256': {split: sha256(path) for split, path in files.items()},
                'sha256': hashes, 'transformers': transformers.__version__,
                'model_config_sha256': sha256(args.model / 'config.json')}
    temporary = finished.with_suffix('.tmp')
    temporary.write_text(json.dumps(identity, indent=2) + '\n')
    temporary.replace(finished)


if __name__ == '__main__':
    main()
