#!/usr/bin/env bash
set -euo pipefail

HTML_FILE="$(pwd)/scalespec-slides.html"
PDF_FILE="$(pwd)/scalespec-slides.pdf"

if [ ! -f "$HTML_FILE" ]; then
  echo "Error: $HTML_FILE not found."
  exit 1
fi

HTML_BYTES=$(wc -c < "$HTML_FILE" | tr -d ' ')
echo "HTML size: $(du -h "$HTML_FILE" | cut -f1) (${HTML_BYTES} bytes)"

if [ "$HTML_BYTES" -lt 100000 ]; then
  echo "Error: $HTML_FILE is too small (${HTML_BYTES} bytes) — re-rendering with Quarto..."
  quarto render scalespec-slides.qmd --no-execute-daemon || true
fi

# 1. Try Playwright (Python) if installed — uses Page.pdf() directly without Chrome CLI print bug
if python3 -c "import playwright.sync_api" 2>/dev/null; then
  python3 - "$HTML_FILE" "$PDF_FILE" << 'PY_EOF'
import sys, pathlib
from playwright.sync_api import sync_playwright

html_path, pdf_path = sys.argv[1], sys.argv[2]
url = pathlib.Path(html_path).resolve().as_uri() + "?print-pdf"
with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1600, "height": 900})
    page.goto(url, wait_until="networkidle")
    page.wait_for_timeout(1500)
    page.emulate_media(media="print")
    page.pdf(path=pdf_path, width="1600px", height="900px", print_background=True, margin={"top": "0px", "bottom": "0px", "left": "0px", "right": "0px"})
    browser.close()
PY_EOF
  PDF_BYTES=$(wc -c < "$PDF_FILE" | tr -d ' ')
  if [ "$PDF_BYTES" -gt 100000 ]; then
    echo "Exported $PDF_FILE via Playwright ($(du -h "$PDF_FILE" | cut -f1), ${PDF_BYTES} bytes)"
    exit 0
  fi
fi

# 2. Try Chrome DevTools Protocol (WebSocket Page.printToPDF) — bypasses Chrome 130+ CLI --print-to-pdf blank-page bug
CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
if [ ! -x "$CHROME" ]; then
  CHROME="$(command -v google-chrome || command -v chromium || true)"
fi

if [ -z "$CHROME" ]; then
  echo "Error: Google Chrome / Chromium not found."
  exit 1
fi

PROFILE_DIR="$(mktemp -d)"
DEBUG_PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')"

"$CHROME" \
  --headless=new \
  --user-data-dir="$PROFILE_DIR" \
  --remote-debugging-port="$DEBUG_PORT" \
  --disable-gpu \
  --no-sandbox \
  --allow-file-access-from-files \
  --window-size=1600,900 \
  "file://${HTML_FILE}?print-pdf" >/dev/null 2>&1 &
CHROME_PID=$!
trap 'kill "$CHROME_PID" 2>/dev/null || true; rm -rf "$PROFILE_DIR"' EXIT

python3 - "$DEBUG_PORT" "$PDF_FILE" << 'CDP_EOF'
import sys, time, json, base64, urllib.request

port, pdf_path = sys.argv[1], sys.argv[2]
ws_url = None
for _ in range(50):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=1) as resp:
            targets = json.loads(resp.read().decode())
            pages = [t for t in targets if t.get("type") == "page"]
            if pages and "webSocketDebuggerUrl" in pages[0]:
                ws_url = pages[0]["webSocketDebuggerUrl"]
                break
    except Exception:
        time.sleep(0.1)

if not ws_url:
    sys.exit(1)

time.sleep(3.0)

try:
    import websocket
    ws = websocket.create_connection(ws_url, timeout=30)
    ws.send(json.dumps({
        "id": 1,
        "method": "Page.printToPDF",
        "params": {
            "printBackground": True,
            "paperWidth": 16.6667,
            "paperHeight": 9.375,
            "marginTop": 0,
            "marginBottom": 0,
            "marginLeft": 0,
            "marginRight": 0,
            "preferCSSPageSize": True
        }
    }))
    res = json.loads(ws.recv())
    ws.close()
    data = base64.b64decode(res["result"]["data"])
    with open(pdf_path, "wb") as f:
        f.write(data)
except ImportError:
    sys.exit(2)
CDP_EOF

PDF_BYTES=$(wc -c < "$PDF_FILE" 2>/dev/null | tr -d ' ' || echo 0)
if [ "$PDF_BYTES" -gt 100000 ]; then
  echo "Exported $PDF_FILE via CDP ($(du -h "$PDF_FILE" | cut -f1), ${PDF_BYTES} bytes)"
  exit 0
fi

# 3. Fallback: Chrome CLI without virtual-time-budget (which stalls MathJax3 on macOS)
"$CHROME" \
  --headless=new \
  --user-data-dir="$PROFILE_DIR" \
  --disable-gpu \
  --no-sandbox \
  --allow-file-access-from-files \
  --window-size=1600,900 \
  --timeout=10000 \
  --print-to-pdf="$PDF_FILE" \
  --no-pdf-header-footer \
  "file://${HTML_FILE}?print-pdf"

PDF_BYTES=$(wc -c < "$PDF_FILE" | tr -d ' ')
echo "Exported $PDF_FILE ($(du -h "$PDF_FILE" | cut -f1), ${PDF_BYTES} bytes)"
