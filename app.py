"""The study assistant in your browser.  Run:  python app.py

Only this computer can open it. Type / in the box to see the commands.
"""
import json
import threading
import webbrowser
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import populate_database as index
from query_data import LLM_MODEL, Assistant

PORT = 8501

# (text to insert, what it does). A trailing space means "type something after it".
COMMANDS = [
    ("/load", "index new or changed files, drop removed ones"),
    ("/files", "list the files this mode uses"),
    ("/mode college", "answer from data/ (your current subject)"),
    ("/mode security", "answer from sec_data/ (your permanent library)"),
    ("/marks 2", "2 to 4 sentences"),
    ("/marks 5", "10 points"),
    ("/marks 8", "16 points"),
    ("/marks 10", "long essay answer"),
    ("/marks explain", "simple words with an analogy"),
    ("/marks off", "no set format"),
    ("/context small", "4 chunks per question, fastest"),
    ("/context normal", "8 chunks per question"),
    ("/context large", "14 chunks per question, slowest"),
    ("/abstract false", "show the enhanced prompt"),
    ("/abstract true", "hide the enhanced prompt"),
    ("/quiz ", "5 practice questions, topic optional"),
    ("/summary ", "revision notes on a topic"),
    ("/chunks", "browse chunks, 10 at a time"),
    ("/more", "next 10 chunks"),
    ("/skip ", "jump ahead, for example /skip 400"),
    ("/open ", "show one chunk by number"),
    ("/sources", "chunks behind the last answer"),
    ("/forget", "clear the chat memory"),
    ("/memory", "show the running summary of the chat"),
    ("/memory on", "keep a summary in current_context.md"),
    ("/memory off", "no summary, faster"),
    ("/storage", "show sec_data/ usage"),
    ("/storage ", "set the sec_data/ limit in MB"),
    ("/status", "show all settings"),
    ("/wipe", "delete everything in data/ (asks first)"),
    ("/help", "list the commands"),
]


class WebAssistant(Assistant):
    """Sends output to the page as events instead of printing it."""
    emit = None

    def show_token(self, text):
        self.emit("token", text)

    def show_prompt(self, prompt):
        self.emit("prompt", prompt)

    def show_chunks(self, docs):
        self.emit("chunks", self.boxes(docs), title="Chunks")

    def show_sources(self, docs):
        self.emit("chunks", self.boxes(docs), title="Sources (click to open)")

    @staticmethod
    def boxes(docs):
        return [[index.chunk_label(d), d.page_content] for d in docs]


class Notes:
    """Stands in for the screen, so printed messages reach the page as they happen."""
    def __init__(self, emit):
        self.emit = emit

    def write(self, text):
        self.emit("note", text)

    def flush(self):
        pass


assistant = WebAssistant()
lock = threading.Lock()  # one request at a time


def status():
    library = assistant.library
    manifest = index.read_manifest(library)
    settings = assistant.settings
    return {
        "Mode": settings["mode"],
        "Marks": settings["marks"],
        "Context": settings["context"],
        "Show prompt": "off (abstract true)" if settings["abstract"] == "true" else "ON (abstract false)",
        "Summary memory": settings["memory"],
        "Model": LLM_MODEL,
        "Folder": assistant.folder,
        "Files loaded": f"{len(manifest)} of {len(index.data_files(library))}",
        "Chunks": sum(len(entry["ids"]) for entry in manifest.values()),
        "sec_data used": f"{index.used_mb('security'):.1f} of {settings['sec_limit_mb']} MB",
    }


class Handler(BaseHTTPRequestHandler):
    def local(self):
        """Refuse requests that other websites try to send to this server."""
        allowed = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        origin = self.headers.get("Origin")
        return (self.headers.get("Host") in allowed
                and (origin is None or origin.removeprefix("http://") in allowed))

    def reply(self, kind, body):
        self.send_response(200)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body.encode("utf-8"))

    def do_GET(self):
        if not self.local():
            self.send_error(403)
        elif self.path == "/":
            self.reply("text/html", PAGE.replace("__COMMANDS__", json.dumps(COMMANDS)))
        elif self.path == "/status":
            with lock:
                self.reply("application/json", json.dumps(status()))
        else:
            self.send_error(404)

    def do_POST(self):
        if (not self.local() or self.path != "/chat"
                or self.headers.get("Content-Type") != "application/json"):
            self.send_error(403)
            return
        length = min(int(self.headers.get("Content-Length", 0)), 20000)
        line = str(json.loads(self.rfile.read(length)).get("line", "")).strip()

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        connected = True

        def emit(kind, value, **extra):
            nonlocal connected
            if connected:
                try:
                    self.wfile.write((json.dumps({"kind": kind, "value": value, **extra}) + "\n").encode())
                    self.wfile.flush()
                except OSError:  # tab closed: finish the work anyway
                    connected = False

        with lock, redirect_stdout(Notes(emit)):
            assistant.emit = emit
            try:
                if line.lower() in ("/exit", "/quit"):
                    print("Close this tab, then press Ctrl+C in the terminal.")
                else:
                    assistant.handle(line)
            except Exception as error:
                print(f"Error: {error}\nCheck that Ollama is running and both models are pulled.")

    def log_message(self, *args):
        pass


PAGE = r"""<!doctype html>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Study assistant</title>
<style>
  :root { --bg:#fff; --panel:#f3f4f6; --text:#1f2328; --dim:#6b7280; --line:#d6d9de; --accent:#2563eb; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#15171a; --panel:#202328; --text:#e6e7e9; --dim:#9ca3af; --line:#353a42; --accent:#60a5fa; } }
  * { box-sizing:border-box }
  body { margin:0; display:flex; height:100vh; background:var(--bg); color:var(--text); font:15px/1.6 system-ui,sans-serif }
  aside { width:250px; flex:none; padding:16px; background:var(--panel); overflow:auto }
  aside h2 { font-size:16px; margin:0 0 10px }
  .k { color:var(--dim); font-size:12px; margin-top:8px } .v { font-weight:600; word-break:break-word }
  main { flex:1; display:flex; flex-direction:column; min-width:0 }
  #chat { flex:1; overflow:auto; padding:20px }
  .msg { max-width:820px; margin:0 auto 14px; white-space:pre-wrap; overflow-wrap:anywhere }
  .user { background:var(--panel); border-radius:10px; padding:8px 14px }
  .note { color:var(--dim); font:13px/1.5 ui-monospace,monospace }
  pre { white-space:pre-wrap; background:var(--panel); padding:10px; border-radius:8px; font-size:12.5px; max-height:300px; overflow:auto }
  details { border:1px solid var(--line); border-radius:8px; padding:4px 10px; margin:4px 0 } summary { cursor:pointer }
  .dots span { display:inline-block; width:8px; height:8px; margin-right:5px; border-radius:50%; background:var(--dim); animation:b 1.2s infinite }
  .dots span:nth-child(2) { animation-delay:.2s } .dots span:nth-child(3) { animation-delay:.4s }
  @keyframes b { 0%,60%,100% { transform:none; opacity:.4 } 30% { transform:translateY(-6px); opacity:1 } }
  form { position:relative; max-width:860px; width:100%; margin:0 auto; padding:10px 20px 18px }
  input { width:100%; padding:12px 14px; font:inherit; color:inherit; background:var(--bg); border:1px solid var(--line); border-radius:10px }
  input:focus { outline:2px solid var(--accent) }
  #menu { position:absolute; bottom:100%; left:20px; right:20px; max-height:300px; overflow:auto; background:var(--panel); border:1px solid var(--line); border-radius:10px }
  .item { display:flex; gap:14px; padding:6px 12px; cursor:pointer } .item b { min-width:150px; font-family:ui-monospace,monospace }
  .item span { color:var(--dim) } .item.on { background:var(--accent) } .item.on * { color:#fff }
  @media (max-width:640px) { body { flex-direction:column } aside { width:auto; max-height:28vh } }
</style>
<aside><h2>Current settings</h2><div id="status"></div></aside>
<main>
  <div id="chat"><div class="msg note">Type a question, or type / to see the commands.
Up and Down to move, Tab to complete, Enter to choose.</div></div>
  <form id="form"><div id="menu" hidden></div>
    <input id="box" autocomplete="off" placeholder="Ask a question, or type / for commands" autofocus></form>
</main>
<script>
const COMMANDS = __COMMANDS__;
const $ = id => document.getElementById(id);
const box = $("box"), menu = $("menu"), chat = $("chat");
let matches = [], picked = 0, busy = false;

// Text from files and the model is only ever added as text, never as HTML.
function add(parent, tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text !== undefined) el.textContent = text;
  parent.appendChild(el);
  return el;
}
const scroll = () => chat.scrollTop = chat.scrollHeight;

function format(el, text) {   // bold, inline code and code blocks
  el.textContent = "";
  text.split("```").forEach((part, i) => {
    if (i % 2) { add(el, "pre", "", part.replace(/^\w*\n/, "")); return; }
    for (const bit of part.split(/(\*\*[^*\n]+\*\*|`[^`\n]+`)/)) {
      if (bit.startsWith("**") && bit.endsWith("**") && bit.length > 4) add(el, "strong", "", bit.slice(2, -2));
      else if (bit.startsWith("`") && bit.endsWith("`") && bit.length > 2) add(el, "code", "", bit.slice(1, -1));
      else el.appendChild(document.createTextNode(bit));
    }
  });
}

async function refresh() {
  const data = await (await fetch("/status")).json();
  $("status").textContent = "";
  for (const [key, value] of Object.entries(data)) {
    add($("status"), "div", "k", key);
    add($("status"), "div", "v", String(value));
  }
}

function showMenu() {
  const typed = box.value.toLowerCase();
  matches = typed.startsWith("/") ? COMMANDS.filter(c => c[0].startsWith(typed)) : [];
  picked = Math.min(picked, Math.max(matches.length - 1, 0));
  menu.textContent = "";
  menu.hidden = !matches.length;
  matches.forEach(([command, help], i) => {
    const item = add(menu, "div", "item" + (i === picked ? " on" : ""));
    add(item, "b", "", command.trim() + (command.endsWith(" ") ? " …" : ""));
    add(item, "span", "", help);
    item.onmousedown = e => { e.preventDefault(); choose(i); };
  });
  menu.querySelector(".on")?.scrollIntoView({ block: "nearest" });
}
function choose(i) { box.value = matches[i][0]; picked = 0; showMenu(); box.focus(); }

box.addEventListener("input", () => { picked = 0; showMenu(); });
box.addEventListener("keydown", e => {
  if (menu.hidden) return;
  const step = { ArrowDown: 1, ArrowUp: -1 }[e.key];
  if (step) { picked = (picked + step + matches.length) % matches.length; showMenu(); e.preventDefault(); }
  else if (e.key === "Tab") { choose(picked); e.preventDefault(); }
  else if (e.key === "Escape") { menu.hidden = true; }
  else if (e.key === "Enter") {   // complete first; a fully typed command is sent
    const exact = COMMANDS.some(c => c[0].trim() === box.value.trim().toLowerCase());
    if (!exact) { choose(picked); e.preventDefault(); }
  }
});

$("form").addEventListener("submit", async e => {
  e.preventDefault();
  const line = box.value.trim();
  if (!line || busy) return;
  busy = true; box.value = ""; showMenu();
  add(chat, "div", "msg user", line);
  const reply = add(chat, "div", "msg");
  const body = add(reply, "div");
  const dots = add(reply, "div", "dots");
  dots.setAttribute("aria-label", "Thinking");
  for (let i = 0; i < 3; i++) add(dots, "span");
  scroll();

  let answer = "", answerEl = null, noteEl = null, note = "";
  function handle({ kind, value, title }) {
    if (kind === "token") {
      if (!value) return;
      dots.remove();
      answerEl ||= add(body, "div");
      answer += value; format(answerEl, answer);
    } else if (kind === "note") {
      noteEl ||= add(body, "div", "note");
      for (const ch of value) {   // \r means "overwrite this line" (progress)
        if (ch === "\r") note = note.slice(0, note.lastIndexOf("\n") + 1); else note += ch;
      }
      noteEl.textContent = note.trim();
    } else if (kind === "prompt") {
      add(body, "div", "note", "Enhanced prompt:"); add(body, "pre", "", value); noteEl = null; note = "";
    } else if (kind === "chunks") {
      add(body, "div", "note", title);
      for (const [label, text] of value) {
        const d = add(body, "details"); add(d, "summary", "", label); add(d, "div", "", text);
      }
      noteEl = null; note = "";
    }
    scroll();
  }

  try {
    const response = await fetch("/chat", { method: "POST",
      headers: { "Content-Type": "application/json" }, body: JSON.stringify({ line }) });
    if (!response.ok) throw new Error("request refused");
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += value;
      const lines = buffer.split("\n"); buffer = lines.pop();
      lines.filter(Boolean).forEach(l => handle(JSON.parse(l)));
    }
  } catch (error) {
    add(body, "div", "note", "Could not reach the assistant. Is app.py still running?");
  }
  dots.remove(); busy = false; scroll(); refresh();
});
refresh();
</script>
"""


def main():
    for library in index.LIBRARIES:
        index.data_files(library)  # creates the folders on first run
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://127.0.0.1:{PORT}"
    print(f"Open {url}  (Ctrl+C to stop)")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Bye!")


if __name__ == "__main__":
    main()
