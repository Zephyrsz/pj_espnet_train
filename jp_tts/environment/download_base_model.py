"""Download the fixed Japanese VITS base via the upstream model zoo."""
import json
from pathlib import Path

from espnet_model_zoo.downloader import ModelDownloader

root = Path('/app/jp_tts_tr')
downloader = ModelDownloader(cachedir=root / 'models')
paths = downloader.download_and_unpack('kan-bayashi/jsut_vits_accent_with_pause', quiet=True)
(root / 'artifacts/base-model-paths.json').write_text(json.dumps(paths, indent=2)+'\n')
print(json.dumps(paths, indent=2))
