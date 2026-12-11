"""Sequential, explicit-file Dataset staging for local random reads."""
import json
import shutil
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

NF4_FILES = {
    'LICENSE': 11544, 'README.md': 27108, 'chat_template.jinja': 8952, 'config.json': 4222,
    'generation_config.json': 202, 'merges.txt': 3353259,
    'model-00001-of-00007.safetensors': 2542796928, 'model-00002-of-00007.safetensors': 3967729339,
    'model-00003-of-00007.safetensors': 3973498949, 'model-00004-of-00007.safetensors': 3992447326,
    'model-00005-of-00007.safetensors': 4000148996, 'model-00006-of-00007.safetensors': 98537568,
    'model-00007-of-00007.safetensors': 849400424, 'model.safetensors.index.json': 396308,
    'tokenizer.json': 12809320, 'tokenizer_config.json': 17928, 'vocab.json': 6722759,
}
ULTRA_FOLD_FILES = {
    i: {
        'config.json': 2739, 'configuration_ultrabert.py': 2209, 'model.safetensors': 755137636,
        'modeling_ultrabert.py': 30581, 'tokenizer.json': 3523731, 'tokenizer_config.json': 814,
    }
    for i in range(5)
}


@contextmanager
def staged_dataset_tree(source, files, *, label, input_root='/kaggle/input', temp_root='/tmp'):
    source = Path(source)
    input_root = Path(input_root)
    temp_root = Path(temp_root)
    assert source.is_dir() and source.resolve().is_relative_to(input_root.resolve())
    assert label and label.replace('-', '').isalnum()
    assert files and all('/' not in name and '..' not in name and size > 0 for name, size in files.items())
    total = sum(files.values())
    for name, size in files.items():
        item = source / name
        assert item.is_file() and item.stat().st_size == size, (label, name, size)
    free = shutil.disk_usage(temp_root).free
    if free <= total + 512 * 2**20 and Path('/kaggle/temp').is_dir():
        alt_free = shutil.disk_usage('/kaggle/temp').free
        if alt_free > free:
            temp_root = Path('/kaggle/temp')
            free = alt_free
    assert free > total + 512 * 2**20, ('Insufficient scratch disk for explicit staging', label, total, free)
    destination = Path(tempfile.mkdtemp(prefix='ntl-stage-' + label + '-', dir=temp_root))
    assert destination.resolve().is_relative_to(temp_root.resolve())
    start = time.monotonic()
    try:
        for name, size in files.items():
            target = destination / name
            with (source / name).open('rb') as reader, target.open('wb') as writer:
                while block := reader.read(16 * 1024 * 1024):
                    writer.write(block)
            assert target.stat().st_size == size
            print(json.dumps({
                'stage': label, 'file': name, 'bytes': size,
                'elapsed_seconds': round(time.monotonic() - start, 2),
            }), flush=True)
        yield destination
    finally:
        assert destination.resolve().is_relative_to(temp_root.resolve())
        shutil.rmtree(destination, ignore_errors=True)
        print(json.dumps({'stage': label, 'event': 'STAGING_CLEANED'}), flush=True)
