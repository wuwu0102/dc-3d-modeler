from __future__ import annotations

import json
from pathlib import Path

from datacenter_modeler.providers.base import ReconstructionProvider, ReconstructionProviderError


class NerfstudioPlaceholderProvider(ReconstructionProvider):
    name = "nerfstudio_placeholder"

    def run(self, project_dir: Path) -> dict:
        cfg = project_dir / "reconstruction" / "nerfstudio_request_placeholder.json"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(json.dumps({"provider": self.name, "status": "placeholder", "message": "Connect Nerfstudio pipeline here."}, indent=2), encoding="utf-8")
        raise ReconstructionProviderError("Nerfstudio provider is a placeholder only. Configure real pipeline.")
