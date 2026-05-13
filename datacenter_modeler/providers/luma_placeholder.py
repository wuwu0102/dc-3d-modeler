from __future__ import annotations

import json
from pathlib import Path

from datacenter_modeler.providers.base import ReconstructionProvider, ReconstructionProviderError


class LumaPlaceholderProvider(ReconstructionProvider):
    name = "luma_placeholder"

    def run(self, project_dir: Path) -> dict:
        cfg = project_dir / "reconstruction" / "luma_request_placeholder.json"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(json.dumps({"provider": self.name, "status": "placeholder", "message": "Connect Luma AI API here."}, indent=2), encoding="utf-8")
        raise ReconstructionProviderError("Luma provider is a placeholder only. Configure real API integration.")
