"""Archive immutable baseline checkpoints in a private Hugging Face model repo."""

import hashlib
import json
from pathlib import Path
import shutil

from huggingface_hub import CommitOperationAdd, HfApi
import torch


def main():
    api = HfApi()
    repo = api.whoami()['name'] + '/vit-detr-alpr-checkpoints'
    source20 = Path('checkpoints/base_step_020000.pt')
    if not source20.exists():
        shutil.copyfile('runs/mixed_pilot/last.pt', source20)
    files = [Path('checkpoints/base_step_015000.pt'), source20]
    entries = []
    for path, expected_step in zip(files, [15000, 20000]):
        state = torch.load(path, map_location='cpu', weights_only=False)
        assert state['step'] == expected_step and 'optimizer' in state
        entries.append({'file': path.name, 'step': expected_step, 'bytes': path.stat().st_size,
                        'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        del state
    card = '''---
library_name: pytorch
tags:
- license-plate-recognition
- object-detection
- vision-transformer
---
# ViT-DETR ALPR baseline checkpoints

Immutable full training snapshots from the completed 20,000-step baseline, at steps 15,000 and 20,000. Each includes model weights, optimizer state, RNG states, vocabulary, and configuration. The model has approximately 34.47M parameters and 16 learned instance queries.

These are custom PyTorch checkpoints, not a Transformers `from_pretrained` model. Use the matching implementation at https://github.com/JinShuo-Li/vit-detr-alpr. They use Python serialization and should be loaded with `weights_only=False` only after trusting the artifact and verifying its digest. No raw training or validation images are included.

The final 20,000-step model achieves 58.62% E2E F1 on the frozen 173-scene independent core at the previously chosen 0.8 threshold. This small curated validation set is not a representative deployment benchmark. This archive does not claim that the model is production ready or that dataset/model redistribution rights have been independently certified.

`checkpoint_manifest.json` records exact file sizes and SHA-256 hashes. Subsequent augmentation training uses a separate run and must not overwrite these baseline snapshots.
'''
    api.create_repo(repo_id=repo, repo_type='model', private=True, exist_ok=True)
    operations = [CommitOperationAdd(path_in_repo=p.name, path_or_fileobj=str(p)) for p in files]
    operations += [CommitOperationAdd(path_in_repo='README.md', path_or_fileobj=card.encode()),
                   CommitOperationAdd(path_in_repo='checkpoint_manifest.json', path_or_fileobj=json.dumps(entries, indent=2).encode())]
    commit = api.create_commit(repo_id=repo, repo_type='model', operations=operations,
                               commit_message='Archive verified baseline step-15000 and step-20000 full checkpoints')
    info = api.model_info(repo, files_metadata=True)
    remote = {f.rfilename: f for f in info.siblings}
    for entry in entries:
        file = remote[entry['file']]
        assert file.size == entry['bytes']
        assert file.lfs and file.lfs.sha256 == entry['sha256']
    receipt = {'repo_url': 'https://huggingface.co/' + repo, 'private': info.private,
               'commit': commit.oid, 'files': entries, 'remote_sha256_verified': True}
    out = Path('reports/checkpoint_archive'); out.mkdir(parents=True, exist_ok=True)
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == '__main__':
    main()
