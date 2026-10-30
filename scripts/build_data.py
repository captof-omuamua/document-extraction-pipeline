"""Build all evaluation data: CORD v2 export and the synthetic GST invoice set.

Run: python scripts/build_data.py   (CORD download ~2 GB; GST rendering ~5-10 min)
"""

import time

from docx_extract.config import settings
from docx_extract.cord import export
from docx_extract.gst import build

if __name__ == "__main__":
    raw = settings.data_dir / "raw" / "cord-v2"
    if not raw.exists():
        from huggingface_hub import snapshot_download

        snapshot_download("naver-clova-ix/cord-v2", repo_type="dataset", local_dir=raw)
    print("CORD:", export(raw, settings.data_dir / "cord"), flush=True)
    t = time.time()
    print("GST:", build(settings.data_dir / "gst"), f"in {time.time() - t:.0f}s", flush=True)
