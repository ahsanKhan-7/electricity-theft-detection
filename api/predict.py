import json
from http.server import BaseHTTPRequestHandler

try:
    from _core import score, load
except ImportError:  # local tests
    from api._core import score, load

MAX_CUSTOMERS = 300
MIN_DAYS = 120
MAX_DAYS = 1100


class handler(BaseHTTPRequestHandler):
    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        meta, _ = load()
        self._send(200, {"ok": True, "features": meta["features"], "threshold": meta["threshold"]})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n > 4_000_000:
                return self._send(413, {"error": "Request too large. Upload fewer customers."})
            body = json.loads(self.rfile.read(n) or b"{}")
            rows = body.get("rows")
            start = body.get("start_date", "2014-01-01")
            if not isinstance(rows, list) or not rows:
                return self._send(400, {"error": "Send {start_date, rows: [[...], ...]}."})
            if len(rows) > MAX_CUSTOMERS:
                return self._send(400, {"error": f"At most {MAX_CUSTOMERS} customers per request."})
            lens = {len(r) for r in rows}
            if len(lens) != 1:
                return self._send(400, {"error": "All rows must have the same number of days."})
            T = lens.pop()
            if T < MIN_DAYS or T > MAX_DAYS:
                return self._send(400, {"error": f"Each row needs between {MIN_DAYS} and {MAX_DAYS} daily readings."})
            res = score(rows, start)
            self._send(200, {"results": res})
        except Exception as e:  # keep the API friendly
            self._send(400, {"error": f"Could not process the data: {type(e).__name__}"})
