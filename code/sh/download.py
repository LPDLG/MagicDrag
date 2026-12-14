import argparse
import hashlib
import json
import os
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
BACKBONES = ('sd15', 'sd2', 'sdxl', 'flux_fill')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def model_paths(root):
    return {
        'base_models': {name: str(root / 'base_models' / ('sd15_inpainting' if name == 'sd15' else name)) for name in BACKBONES},
        'lcm_lora': str(root / 'auxiliary/lcm_lora_sd15'),
        'taesd': str(root / 'auxiliary/taesd'),
        'checkpoints': {name: str(root / 'checkpoints' / f'magicdrag_{name}_best.pt') for name in BACKBONES},
    }


def write_paths(root):
    path = PROJECT / 'paths.local.json'
    current = read_json(path if path.exists() else PROJECT / 'paths.example.json')
    current = {key: value for key, value in current.items() if key in ('base_models', 'lcm_lora', 'taesd', 'train_data', 'eval_data', 'md_model', 'alexnet', 'checkpoints')}
    current.update(model_paths(root))
    for key, relative in [('md_model', 'base_models/sd15_dift'), ('alexnet', 'metrics/alexnet-owt-7be5be79.pth')]:
        if not path.exists():
            current[key] = str(root / relative)
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(current, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def checksum(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate(target, root):
    paths = model_paths(root)
    if target == 'weights':
        for name, entry in read_json(PROJECT / 'configs/weights_manifest.json').items():
            p = Path(paths['checkpoints'][name])
            if not p.is_file() or checksum(p) != entry['sha256']:
                raise RuntimeError(f'Checkpoint missing or SHA-256 mismatch: {p}')
        return
    names = BACKBONES[1:] if target == 'native' else ('sd15',)
    for name in names:
        p = Path(paths['base_models'][name])
        index = read_json(p / 'model_index.json')
        components = ['scheduler', 'tokenizer', 'text_encoder', 'vae']
        components += ['transformer', 'tokenizer_2', 'text_encoder_2'] if name == 'flux_fill' else ['unet']
        if name == 'sdxl':
            components += ['tokenizer_2', 'text_encoder_2']
        for component in components:
            if component not in index or not (p / component).is_dir():
                raise RuntimeError(f'Missing pipeline component: {p / component}')
        for component in ['text_encoder', 'vae', 'transformer' if name == 'flux_fill' else 'unet'] + (['text_encoder_2'] if name in ('sdxl', 'flux_fill') else []):
            if not any((p / component).glob('*.safetensors')) and not any((p / component).glob('*.bin')):
                raise RuntimeError(f'Missing model weights: {p / component}')
        for index_path in p.rglob('*.index.json'):
            for shard in set(read_json(index_path).get('weight_map', {}).values()):
                if not (index_path.parent / shard).is_file():
                    raise RuntimeError(f'Missing weight shard: {index_path.parent / shard}')
    if target == 'sd15':
        for relative in ('auxiliary/lcm_lora_sd15/pytorch_lora_weights.safetensors', 'auxiliary/taesd/config.json', 'auxiliary/taesd/diffusion_pytorch_model.safetensors'):
            if not (root / relative).is_file():
                raise RuntimeError(f'Missing SD1.5 auxiliary file: {root / relative}')


def plan(target, root):
    sources = read_json(PROJECT / 'sh/sources.json')
    jobs = []
    for group in ('sd15', 'native', 'weights') if target == 'all' else (target,):
        if group in ('sd15', 'weights'):
            entry = sources['magicdrag']
            jobs.append(dict(provider='modelscope', group=group, repo=entry['repo'], revision=entry['revision'], destination=str(root), patterns=entry[group]))
        else:
            for name in BACKBONES[1:]:
                entry = sources[name]
                jobs.append(dict(provider='huggingface', group=group, repo=entry['repo'], revision=entry['revision'], destination=model_paths(root)['base_models'][name], patterns=entry['patterns']))
    return jobs


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--only', choices=('all', 'sd15', 'native', 'weights'), default='all')
    parser.add_argument('--model-root', type=Path, default=Path(os.environ.get('MAGICDRAG_MODEL_ROOT', PROJECT.parent / 'MagicDrag_models')))
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    root = args.model_root.expanduser().resolve()
    if root == PROJECT or PROJECT in root.parents:
        parser.error('--model-root must be outside the code directory')
    jobs = plan(args.only, root)
    if args.dry_run:
        print(json.dumps({'downloads': jobs, 'paths': model_paths(root)}, ensure_ascii=False, indent=2))
        return
    for job in jobs:
        print(f"Downloading {job['repo']} -> {job['destination']}", flush=True)
        if job['provider'] == 'modelscope':
            from modelscope import snapshot_download
            snapshot_download(model_id=job['repo'], revision=job['revision'], local_dir=job['destination'], allow_patterns=job['patterns'])
        else:
            from huggingface_hub import snapshot_download
            snapshot_download(repo_id=job['repo'], revision=job['revision'], local_dir=job['destination'], allow_patterns=job['patterns'], token=os.environ.get('HF_TOKEN') or None)
    for group in ('sd15', 'native', 'weights') if args.only == 'all' else (args.only,):
        validate(group, root)
    write_paths(root)
    print(f'Configured {PROJECT / "paths.local.json"}')


if __name__ == '__main__':
    main()
