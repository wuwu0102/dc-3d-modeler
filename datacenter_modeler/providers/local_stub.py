from __future__ import annotations

import shutil
from pathlib import Path

from datacenter_modeler.providers.base import ReconstructionProvider, ReconstructionProviderError


class LocalStubProvider(ReconstructionProvider):
    name = "local_stub"

    def run(self, project_dir: Path) -> dict:
        input_dir = project_dir / "input"
        recon_dir = project_dir / "reconstruction"
        recon_dir.mkdir(parents=True, exist_ok=True)
        copied = []
        for p in sorted(input_dir.iterdir()):
            if p.suffix.lower() in {".ply", ".obj", ".glb"}:
                dst = recon_dir / p.name
                shutil.copy2(p, dst)
                copied.append(str(dst.relative_to(project_dir)))

        if copied:
            return {"status": "reconstructed", "provider": self.name, "reconstruction_files": copied}

        has_video = any(p.suffix.lower() in {".mp4", ".mov"} for p in input_dir.iterdir())
        if has_video:
            raise ReconstructionProviderError("video reconstruction provider not configured yet")
        raise ReconstructionProviderError("No real scan output found (.ply/.obj/.glb). Please import scan files first.")
