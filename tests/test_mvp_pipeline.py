from pathlib import Path
import subprocess
import sys
import json


def test_mvp_pipeline_local_stub_build_viewer():
    scan = Path('sample.obj')
    scan.write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\n', encoding='utf-8')

    r = subprocess.run([sys.executable,'-m','datacenter_modeler.cli','create-project','--name','ci-demo'],capture_output=True,text=True,check=False)
    assert r.returncode == 0
    pid = [x for x in r.stdout.splitlines() if x.startswith('project_id=')][0].split('=',1)[1]

    for cmd in [
        ['import-scan','--project',pid,'--file',str(scan)],
        ['reconstruct','--project',pid,'--provider','local_stub'],
        ['build-viewer','--project',pid],
    ]:
        rr = subprocess.run([sys.executable,'-m','datacenter_modeler.cli',*cmd],capture_output=True,text=True,check=False)
        assert rr.returncode == 0, rr.stderr

    manifest = json.loads((Path('datacenter_modeler/projects')/pid/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['project_id'] == pid
    assert manifest['reconstruction_files']
    assert (Path('datacenter_modeler/projects')/pid/'viewer'/'index.html').exists()
