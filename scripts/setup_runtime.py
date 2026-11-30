"""Link identical installed native payloads into isolated validation sources."""

from pathlib import Path
import shutil

ROOT = Path(__file__).parent
installed = Path('/vllm-workspace/vllm/vllm')
for label in ('runtime_base', 'runtime_opt'):
    dest = ROOT / label / 'vllm'
    for source in installed.rglob('*.so'):
        link = dest / source.relative_to(installed)
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(source)
    if (installed / '_version.py').exists():
        shutil.copy2(installed / '_version.py', dest / '_version.py')
print('Native payload links prepared')
