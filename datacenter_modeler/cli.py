from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

from datacenter_modeler.annotation import add_equipment
from datacenter_modeler.calibration import apply_calibration
from datacenter_modeler.core_engine_adapter import CoreEngineAdapterError, find_latest_scan_output, run_reconstruction
from datacenter_modeler.export_dxf import export_floorplan_dxf, export_floorplan_svg
from datacenter_modeler.export_ifc import export_layout_ifc
from datacenter_modeler.export_obj import export_layout_obj
from datacenter_modeler.heat_load import calculate_heat_load, save_heat_report_json, save_heat_report_md
from datacenter_modeler.import_scan import scan_to_layout
from datacenter_modeler.io import ensure_output_dir, load_layout, save_layout
from datacenter_modeler.package_outputs import create_output_package
from datacenter_modeler.providers.base import ReconstructionProviderError
from datacenter_modeler.providers.local_stub import LocalStubProvider
from datacenter_modeler.providers.luma_placeholder import LumaPlaceholderProvider
from datacenter_modeler.providers.nerfstudio_placeholder import NerfstudioPlaceholderProvider
from datacenter_modeler.validation import validate_outputs

BASE_DIR = Path(__file__).resolve().parent
EXAMPLE_LAYOUT = BASE_DIR / "examples" / "sample_datacenter_layout.json"
PROJECTS_DIR = BASE_DIR / "projects"


def _export_all(layout, out):
    out.mkdir(parents=True, exist_ok=True)
    export_floorplan_dxf(layout, out / "datacenter_floorplan.dxf")
    export_floorplan_svg(layout, out / "datacenter_floorplan.svg")
    export_layout_obj(layout, out / "datacenter_model.obj", out / "datacenter_model.mtl")
    export_layout_ifc(layout, out / "datacenter_model.ifc")
    report = calculate_heat_load(layout)
    save_heat_report_md(report, out / "heat_load_report.md")
    save_heat_report_json(report, out / "heat_load_report.json")
    (out / "validation_report.md").write_text(validate_outputs(layout, out), encoding="utf-8")
    create_output_package(out)


def _provider(name):
    m = {
        "local_stub": LocalStubProvider(),
        "luma_placeholder": LumaPlaceholderProvider(),
        "nerfstudio_placeholder": NerfstudioPlaceholderProvider(),
    }
    return m[name]


def _manifest_path(project_dir):
    return project_dir / "manifest.json"


def _load_manifest(project_dir):
    return json.loads(_manifest_path(project_dir).read_text(encoding="utf-8"))


def _save_manifest(project_dir, manifest):
    _manifest_path(project_dir).write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _project_dir(project_id):
    d = PROJECTS_DIR / project_id
    if not d.exists():
        raise ValueError(f"Project not found: {project_id}")
    return d


def create_project(name):
    pid = datetime.utcnow().strftime("%Y%m%d-%H%M%S") + f"-{name.replace(' ', '-')}"
    pdir = PROJECTS_DIR / pid
    for d in ["input", "reconstruction", "calibrated", "exports", "viewer"]:
        (pdir / d).mkdir(parents=True, exist_ok=True)
    manifest = {"project_id": pid, "name": name, "status": "created", "inputs": [], "reconstruction_files": [], "exports": []}
    _save_manifest(pdir, manifest)
    return pid, pdir


def main() -> None:
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="command", required=True)
    s.add_parser("demo-all")
    cal = s.add_parser("calibrate"); cal.add_argument("--layout"); cal.add_argument("--project"); cal.add_argument("--reference-type", required=True); cal.add_argument("--measured", type=float, required=True); cal.add_argument("--actual", type=float, required=True)
    stc = s.add_parser("scan-to-cad"); stc.add_argument("--scan", required=True); stc.add_argument("--reference-type", required=True); stc.add_argument("--measured", type=float, required=True); stc.add_argument("--actual", type=float, required=True)
    s.add_parser("find-scan-output"); s.add_parser("run-reconstruction")
    vtc = s.add_parser("video-to-cad"); vtc.add_argument("--reference-type", required=True); vtc.add_argument("--measured", type=float, required=True); vtc.add_argument("--actual", type=float, required=True)
    cp = s.add_parser("create-project"); cp.add_argument("--name", required=True)
    ims = s.add_parser("import-scan"); ims.add_argument("--project", required=True); ims.add_argument("--file", required=True)
    imv = s.add_parser("import-video"); imv.add_argument("--project", required=True); imv.add_argument("--file", required=True)
    rec = s.add_parser("reconstruct"); rec.add_argument("--project", required=True); rec.add_argument("--provider", choices=["local_stub", "luma_placeholder", "nerfstudio_placeholder"], required=True)
    ep = s.add_parser("export-project"); ep.add_argument("--project", required=True)
    bv = s.add_parser("build-viewer"); bv.add_argument("--project", required=True)
    ma = s.add_parser("mvp-all"); ma.add_argument("--scan", required=True); ma.add_argument("--reference-type", required=True); ma.add_argument("--measured", type=float, required=True); ma.add_argument("--actual", type=float, required=True)
    ae = s.add_parser("add-equipment")
    ae.add_argument("--layout", required=True)
    for a in ["type", "name", "x", "y", "z", "width", "depth", "height", "rotation-deg", "power-kw", "cooling-kw", "note"]:
        ae.add_argument(f"--{a}", required=a in {"type", "name", "x", "y", "z", "width", "depth", "height"})
    ea = s.add_parser("export-all"); ea.add_argument("--layout", required=True)
    args = p.parse_args()

    out = ensure_output_dir()
    if args.command == "create-project":
        pid, pdir = create_project(args.name); print(f"project_id={pid}\npath={pdir}")
    elif args.command == "import-scan":
        src = Path(args.file); pdir = _project_dir(args.project)
        if src.suffix.lower() not in {".ply", ".obj", ".glb", ".npz", ".json"}: raise ValueError("Unsupported scan format")
        dst = pdir / "input" / src.name; shutil.copy2(src, dst)
        m = _load_manifest(pdir); m["inputs"].append(str(dst.relative_to(pdir))); m["status"] = "scan_imported"; _save_manifest(pdir, m); print(dst)
    elif args.command == "import-video":
        src = Path(args.file); pdir = _project_dir(args.project)
        if src.suffix.lower() not in {".mp4", ".mov"}: raise ValueError("Unsupported video format")
        dst = pdir / "input" / src.name; shutil.copy2(src, dst)
        m = _load_manifest(pdir); m["inputs"].append(str(dst.relative_to(pdir))); m["status"] = "waiting_for_reconstruction"; _save_manifest(pdir, m); print(dst)
    elif args.command == "reconstruct":
        pdir = _project_dir(args.project); m = _load_manifest(pdir)
        try: m.update(_provider(args.provider).run(pdir))
        except ReconstructionProviderError as e: m["status"] = "reconstruction_failed"; _save_manifest(pdir, m); print(str(e)); return
        _save_manifest(pdir, m); print("reconstruction completed")
    elif args.command == "calibrate" and args.project:
        pdir = _project_dir(args.project); m = _load_manifest(pdir)
        rf = m.get("reconstruction_files") or []
        if not rf: raise ValueError("No reconstruction files found. Run reconstruct first.")
        layout = scan_to_layout(pdir / rf[0], pdir / "calibrated" / "layout_from_recon.json")
        scaled = apply_calibration(layout, args.reference_type, args.measured, args.actual)
        save_layout(scaled, pdir / "calibrated" / "layout_scaled.json")
        m["status"] = "calibrated"; m["scale"] = {"reference_type": args.reference_type, "measured": args.measured, "actual": args.actual}; _save_manifest(pdir, m)
    elif args.command == "export-project":
        pdir = _project_dir(args.project); m = _load_manifest(pdir)
        layout = load_layout(pdir / "calibrated" / "layout_scaled.json")
        _export_all(layout, pdir / "exports")
        z = pdir / "exports" / f"{m['project_id']}_exports.zip"
        with ZipFile(z, "w") as zz:
            for f in (pdir / "exports").glob("*"):
                if f != z: zz.write(f, f.name)
        m["status"] = "exported"; m["exports"] = [str(x.relative_to(pdir)) for x in sorted((pdir / "exports").glob("*"))]; _save_manifest(pdir, m)
    elif args.command == "build-viewer":
        pdir = _project_dir(args.project); m = _load_manifest(pdir)
        glb = next((x for x in (pdir / "reconstruction").glob("*.glb")), None)
        html = ["<html><body><h1>MVP Viewer</h1>", f"<pre>{json.dumps(m, indent=2)}</pre>"]
        if glb: html.append(f"<model-viewer src='../reconstruction/{glb.name}' camera-controls auto-rotate></model-viewer><script type='module' src='https://unpkg.com/@google/model-viewer/dist/model-viewer.min.js'></script>")
        else: html.append("<p>No GLB found. OBJ/PLY download only in reconstruction folder.</p>")
        html.append("</body></html>")
        (pdir / "viewer" / "index.html").write_text("".join(html), encoding="utf-8")
        m["status"] = "viewer_built"; _save_manifest(pdir, m)
    elif args.command == "mvp-all":
        pid, _ = create_project("mvp-all")
        main_args = [
            ("import-scan", {"project": pid, "file": args.scan}),
            ("reconstruct", {"project": pid, "provider": "local_stub"}),
        ]
        for cmd, kv in main_args:
            ns = argparse.Namespace(command=cmd, **kv)
            if cmd == "import-scan":
                src = Path(ns.file); pdir = _project_dir(ns.project); dst = pdir / "input" / src.name; shutil.copy2(src, dst); m = _load_manifest(pdir); m["inputs"].append(str(dst.relative_to(pdir))); m["status"] = "scan_imported"; _save_manifest(pdir, m)
            else:
                pdir = _project_dir(ns.project); m = _load_manifest(pdir); m.update(LocalStubProvider().run(pdir)); _save_manifest(pdir, m)
        pdir = _project_dir(pid); m = _load_manifest(pdir); layout = scan_to_layout(pdir / m["reconstruction_files"][0], pdir / "calibrated" / "layout_from_recon.json"); scaled = apply_calibration(layout, args.reference_type, args.measured, args.actual); save_layout(scaled, pdir / "calibrated" / "layout_scaled.json"); _export_all(scaled, pdir / "exports")
        (pdir / "viewer" / "index.html").write_text("<html><body>MVP done</body></html>", encoding="utf-8"); m["status"] = "mvp_complete"; _save_manifest(pdir, m); print(pid)
    elif args.command == "demo-all":
        if out.exists(): shutil.rmtree(out)
        out.mkdir(parents=True, exist_ok=True); shutil.copy2(EXAMPLE_LAYOUT, out / "datacenter_layout.json"); layout = load_layout(out / "datacenter_layout.json"); layout = apply_calibration(layout, "door-height", 1.72, 2.10); save_layout(layout, out / "datacenter_layout_scaled.json"); _export_all(layout, out); print("CAD 2D\nRevit / 3D\nReports\nPackage")
    elif args.command == "scan-to-cad":
        sp = Path(args.scan)
        if not sp.exists(): print("Scan file not found."); return
        layout = scan_to_layout(sp, out / "datacenter_layout_from_scan.json"); scaled = apply_calibration(layout, args.reference_type, args.measured, args.actual); save_layout(scaled, out / "datacenter_layout_scaled.json"); _export_all(scaled, out)
    elif args.command == "find-scan-output":
        res = find_latest_scan_output(".")
        print(f"Path: {res}" if res else "No scan output found. Please run core_engine demo first, or put scan files in datacenter_modeler/input/")
    elif args.command == "run-reconstruction":
        try: scan_path = run_reconstruction(".")
        except CoreEngineAdapterError as e: print(f"Reconstruction failed: {e}"); return
        print(f"Reconstruction scan copied to: {scan_path}")
    elif args.command == "video-to-cad":
        try: scan_path = run_reconstruction(".")
        except CoreEngineAdapterError as e: print(f"Reconstruction failed: {e}"); return
        layout = scan_to_layout(scan_path, out / "datacenter_layout_from_scan.json"); scaled = apply_calibration(layout, args.reference_type, args.measured, args.actual); save_layout(scaled, out / "datacenter_layout_scaled.json"); _export_all(scaled, out)
    elif args.command == "add-equipment":
        add_equipment(args.layout, type=args.type, name=args.name, x=float(args.x), y=float(args.y), z=float(args.z), width=float(args.width), depth=float(args.depth), height=float(args.height), rotation_deg=float(args.rotation_deg or 0), power_kw=float(args.power_kw or 0), cooling_kw=float(args.cooling_kw or 0), note=args.note or "")
    elif args.command == "export-all":
        _export_all(load_layout(args.layout), out)

if __name__ == "__main__":
    main()
