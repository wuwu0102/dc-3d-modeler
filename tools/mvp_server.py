from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs
import subprocess, sys, cgi
from pathlib import Path

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.send_header('Content-Type','text/html; charset=utf-8'); self.end_headers()
        self.wfile.write(b"""<html><body><h1>DC Modeler MVP</h1>
<form method='post' enctype='multipart/form-data'>Project Name:<input name='name' value='demo-room'/><br/>Scan:<input type='file' name='scan'/><br/>reference:<input name='reference_type' value='door-height'/> measured:<input name='measured' value='1.72'/> actual:<input name='actual' value='2.10'/><button>Run MVP</button></form></body></html>""")
    def do_POST(self):
        form = cgi.FieldStorage(fp=self.rfile, headers=self.headers, environ={'REQUEST_METHOD':'POST'})
        name = form.getvalue('name') or 'demo-room'
        fileitem = form['scan']
        up = Path('datacenter_modeler/uploads'); up.mkdir(parents=True, exist_ok=True)
        scan = up / Path(fileitem.filename).name
        scan.write_bytes(fileitem.file.read())
        cmd = [sys.executable,'-m','datacenter_modeler.cli','mvp-all','--scan',str(scan),'--reference-type',form.getvalue('reference_type'),'--measured',form.getvalue('measured'),'--actual',form.getvalue('actual')]
        r = subprocess.run(cmd, capture_output=True, text=True)
        pid = r.stdout.strip().splitlines()[-1] if r.returncode==0 else 'failed'
        self.send_response(200); self.send_header('Content-Type','text/html; charset=utf-8'); self.end_headers()
        self.wfile.write(f"<html><body><p>project: {pid}</p><pre>{r.stdout}\n{r.stderr}</pre></body></html>".encode())

if __name__ == '__main__':
    HTTPServer(('127.0.0.1',8000), H).serve_forever()
