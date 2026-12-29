"""Interactive study assistant.  Run:  python query_data.py   then type /help"""
import json
import random
import shutil

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

import populate_database as index

LLM_MODEL = "qwen3.5:4b"
SETTINGS_FILE = index.BASE_DIR / "settings.json"
HISTORY_TURNS = 4
MEMORY_TURNS = 2  # exact turns kept when the summary file is on
CONTEXT_FILE = index.BASE_DIR / "current_context.md"
SUMMARY_LIMIT = 4000  # characters; past this, the oldest lines are condensed
SWITCH = {"on": True, "off": False}

SUMMARY_PROMPT = (
    "Summarise this exchange in one line of at most 30 words. Name the people and things "
    "instead of writing 'he', 'she' or 'it'. Use only what is in the text. Output only the line."
)
CONDENSE_PROMPT = (
    "Condense these chat notes into at most 80 words. Keep every topic and name. "
    "Output only one paragraph."
)
PAGE_SIZE = 10
CONFIRM = {"yes", "y", "yes."}
# Replies that are not questions. Sending them to the model makes it repeat itself.
FILLER = {"yes", "y", "ye", "yea", "yeah", "yep", "no", "nope", "ok", "okay", "k", "kk",
          "hmm", "hm", "cool", "nice", "thanks", "thank you", "thx"}

# name: (chunks retrieved, model context window)
CONTEXT_SIZES = {"small": (4, 4096), "normal": (8, 8192), "large": (14, 16384)}

POINTS = ("Reply as a numbered list from 1 to {n}, not as a paragraph. Each point is one or two "
          "sentences giving a different fact. If the question assumes something that is wrong, "
          "correct it in point 1, then use the other points for related facts about the topic. "
          "Stop before {n} only if there are no more relevant facts.")

MARKS = {
    "off": "",
    "2": "Answer for a 2-mark exam question: 2 to 4 sentences.",
    "5": "Answer for a 5-mark exam question. " + POINTS.format(n=10),
    "8": "Answer for an 8-mark exam question. " + POINTS.format(n=16),
    "10": "Answer for a 10-mark exam question: introduction, detailed headed points, an example, conclusion.",
    "explain": ("Explain the concept in the simplest everyday language, as if to a complete beginner. "
                "Define any technical word you use. Then give one analogy from daily life and say how "
                "it maps to the concept. The analogy may come from outside the notes."),
}

# "false" prints the full prompt sent to the model
ABSTRACT = {"true": True, "false": False}

PROMPTS = {
    "college": (
        "You are a college exam tutor. Answer using only the notes provided with the question. "
        "If the notes do not contain the answer, say \"I don't have that in my indexed notes yet.\" "
        "Explain clearly and simply. If the question assumes something the notes do not support, "
        "reject that assumption in your first sentence, starting with \"No\" if it is a yes or no "
        "question. Do not add explanations, causes or opinions that are not in the notes."
    ),
    "security": (
        "You are a security and networking assistant. Use the library notes provided with the "
        "question when they cover it. If they do not, answer from your general knowledge and begin "
        "with \"Not from your library:\". Give practical examples and commands where useful. "
        "Focus on defence and authorised testing. Say so when you are unsure."
    ),
}

HELP = """
  /load                    index new or changed files in data/ and sec_data/, drop removed ones
  /files                   list the files the current mode uses
  /wipe                    delete ALL files in data/ (never sec_data/), asks first
  /storage [MB]            show sec_data/ usage, or set its limit
  /forget                  forget the conversation so far (keeps your notes)
  /memory                  show current_context.md, the running summary of the chat
  /memory on|off           turn the summary on or off (off is faster)
  /mode college|security   college uses data/, security uses sec_data/ (remembered)
  /marks 5|8|explain       5 = 10 points, 8 = 16 points, explain = simple words + analogy
  /marks 2|10|off          short answer, long essay answer, or no set format
  /abstract true|false     false shows the enhanced prompt before each answer
  /context small|normal|large   how much of your notes each question uses
  /quiz [topic]            5 practice questions from your notes
  /summary <topic>         revision notes on a topic
  /chunks                  browse the indexed chunks, 10 at a time
    more                   next 10 chunks
    skip 400               jump over the next 400 chunks, then show 10
  /open <number>           show the full text of one chunk
  /sources                 list the chunks behind the last answer
  /status                  show current settings
  /help                    show this list
  /exit                    quit
"""


def load_settings():
    settings = {"mode": "college", "marks": "off", "context": "normal", "abstract": "true", "memory": "on",
                "sec_limit_mb": index.SEC_LIMIT_MB}
    try:
        saved = json.loads(SETTINGS_FILE.read_text())
        limit = saved.get("sec_limit_mb")
        if type(limit) is int and limit > 0:
            settings["sec_limit_mb"] = limit
        for key, allowed in (("mode", PROMPTS), ("marks", MARKS), ("context", CONTEXT_SIZES), ("abstract", ABSTRACT), ("memory", SWITCH)):
            if saved.get(key) in allowed:
                settings[key] = saved[key]
    except (OSError, ValueError, AttributeError, TypeError):
        pass
    return settings


class Assistant:
    def __init__(self):
        self.settings = load_settings()
        self.history = []  # list of (question, answer)
        self.pinned = []  # notes behind the last /quiz or /summary
        self.used = []  # chunks behind the last answer
        self.position = None  # chunks passed so far while browsing
        self.last_prompt = ""
        self.wipe_pending = False

    # How things are displayed. The web page (app.py) replaces these.
    def show_token(self, text):
        print(text, end="", flush=True)

    def show_prompt(self, prompt):
        print(f"\n===== ENHANCED PROMPT =====\n{prompt}\n===== END OF PROMPT =====")

    def show_chunks(self, docs):
        for doc in docs:
            print(f"\n--- {index.chunk_label(doc)} ---\n{doc.page_content}")

    def show_sources(self, docs):
        print("Sources (type /open <number> to expand):")
        for doc in docs:
            print(f"  > {index.chunk_label(doc)}")

    def browse(self, skip=0):
        ids = index.all_chunk_ids(self.library)
        if not ids:
            self.no_notes()
            return
        start = (self.position or 0) + skip
        if start >= len(ids):
            print(f"Nothing there: only {len(ids)} chunks. Type /chunks to start again.")
            return
        page = ids[start:start + PAGE_SIZE]
        self.position = start + len(page)
        self.show_chunks(index.get_chunks(self.library, page))
        print(f"\nShowing {start + 1}-{self.position} of {len(ids)} chunks.")
        if self.position < len(ids):
            print("Type more for the next 10, or skip 400 to jump ahead.")
        else:
            print("That was the last chunk.")

    @property
    def library(self):
        return self.settings["mode"]

    @property
    def folder(self):
        return index.LIBRARIES[self.library].name + "/"

    def no_notes(self):
        print(f"No notes indexed yet. Put files in {self.folder} and type /load")

    def save(self):
        SETTINGS_FILE.write_text(json.dumps(self.settings, indent=2))

    def forget(self):
        """Clear the recent turns. current_context.md is only deleted by /forget and /wipe."""
        self.history, self.pinned, self.used = [], [], []

    def read_context(self):
        try:
            return CONTEXT_FILE.read_text(encoding="utf-8").strip()
        except OSError:
            return ""

    def model(self):
        # The same window size for every call, so Ollama does not reload the model.
        _, num_ctx = CONTEXT_SIZES[self.settings["context"]]
        return ChatOllama(model=LLM_MODEL, num_ctx=num_ctx, reasoning=False)

    def ask_briefly(self, instruction, text, limit):
        reply = self.model().invoke([SystemMessage(content=instruction), HumanMessage(content=text)])
        return " ".join(reply.content.split())[:limit]

    def update_context(self, question, answer):
        """Add one line for this exchange. Earlier lines are not rewritten."""
        if not SWITCH[self.settings["memory"]]:
            return
        print("(updating current_context.md...)")
        asked = " ".join(question.split())[:150]
        try:
            gist = self.ask_briefly(SUMMARY_PROMPT, f"User: {asked}\nAssistant: {answer[:3000]}", 250)
        except Exception as error:
            print(f"Could not summarise, saving the start of the answer instead: {error}")
            gist = ""
        lines = self.read_context().splitlines()
        lines.append(f"- Asked: {asked} | {gist or ' '.join(answer.split())[:200]}")

        if len("\n".join(lines)) > SUMMARY_LIMIT and len(lines) > 3:
            half = len(lines) // 2
            older = "\n".join(lines[:half])
            try:
                condensed = self.ask_briefly(CONDENSE_PROMPT, older, 700)
            except Exception:
                condensed = ""
            lines = [f"- Earlier: {condensed}"] * bool(condensed) + lines[half:]
        CONTEXT_FILE.write_text("\n".join(lines), encoding="utf-8")

    def search(self, query):
        k, _ = CONTEXT_SIZES[self.settings["context"]]
        found = index.search(self.library, query, k)
        if self.history:  # helps follow-ups like "explain that more"
            previous = self.history[-1][0]
            seen = {d.metadata["id"] for d in found}
            extra = index.search(self.library, f"{previous} {query}", 3)
            found += [d for d in extra if d.metadata["id"] not in seen]
        if self.pinned:  # "give me the answers" needs the same notes as the quiz
            found = self.pinned + [d for d in found[:3] if d.metadata["id"] not in {p.metadata["id"] for p in self.pinned}]
        return found

    def generate(self, system, user):
        turns = HISTORY_TURNS
        if SWITCH[self.settings["memory"]] and self.read_context():
            turns = MEMORY_TURNS
            system += ("\n\nRunning summary of this chat, only for understanding follow-up "
                       f"questions. It is not a source of facts:\n{self.read_context()}")
        messages = [SystemMessage(content=system)]
        for question, answer in self.history[-turns:]:
            messages += [HumanMessage(content=question), AIMessage(content=answer[:1500])]
        messages.append(HumanMessage(content=user))

        self.last_prompt = ""
        if not ABSTRACT[self.settings["abstract"]]:
            self.last_prompt = "\n".join(f"--- {m.type} ---\n{m.content}" for m in messages)
            self.show_prompt(self.last_prompt)

        print()
        answer = ""
        for piece in self.model().stream(messages):
            self.show_token(piece.content)
            answer += piece.content
        print("\n")
        return answer

    def run(self, question, docs):
        """Answer a question, using docs as notes when given."""
        system = PROMPTS[self.settings["mode"]]
        user = question
        if docs:
            notes = "\n\n---\n\n".join(d.page_content for d in docs)
            user = f"Notes:\n{notes}\n\n---\n\nQuestion: {question}"
        style = MARKS[self.settings["marks"]]
        if style:  # last in the prompt, where small models follow it best
            user += f"\n\nAnswer format: {style}"
        answer = self.generate(system, user)
        self.used = docs
        self.history = (self.history + [(question, answer)])[-HISTORY_TURNS:]
        if docs:
            self.show_sources(docs)
        self.update_context(question, answer)

    def ask(self, question):
        docs = self.search(question)
        if not docs:
            if self.library == "college":
                self.no_notes()
                return
            print("(Your sec_data/ library is empty, so this is from general knowledge.)")
        self.run(question, docs)

    def study_task(self, instruction, topic):
        """/quiz and /summary always work from the notes, in either mode."""
        k, _ = CONTEXT_SIZES[self.settings["context"]]
        db = index.open_db(self.library)
        if topic:
            docs = index.search(self.library, topic, k)
        else:
            ids = db.get(include=[])["ids"]
            picked = random.sample(ids, min(k, len(ids)))
            docs = db.get_by_ids(picked) if picked else []
        if not docs:
            self.no_notes()
            return
        notes = "\n\n---\n\n".join(d.page_content for d in docs)
        self.forget()  # start fresh so old turns do not leak in
        answer = self.generate(PROMPTS["college"], f"Notes:\n{notes}\n\n---\n\n{instruction}")
        self.used = docs
        self.history = [(instruction, answer)]  # so you can reply to the quiz
        self.pinned = docs
        self.show_sources(docs)
        self.update_context(instruction, answer)

    def wipe(self, confirmed=False):
        folder = index.LIBRARIES["college"]
        files = index.data_files("college")
        print(f"This permanently deletes {len(files)} file(s) in {folder} and their index. "
              "sec_data/ is not touched.")
        if not confirmed:
            self.wipe_pending = True
            print("Type yes to confirm, or anything else to cancel.")
            return
        for item in folder.iterdir():
            if item.is_dir() and not item.is_symlink():
                shutil.rmtree(item)
            else:
                item.unlink()
        index.clear_index("college")
        self.forget()
        CONTEXT_FILE.unlink(missing_ok=True)
        self.position = None
        print("Wiped. Add your new subject files to data/ and type /load")

    def handle(self, line):
        """Handle anything typed. Returns False when it is time to quit."""
        line = "".join(c for c in line if c.isprintable()).strip()
        if not line:
            return True
        if self.wipe_pending:
            self.wipe_pending = False
            if line.lower() in CONFIRM:
                self.wipe(confirmed=True)
                return True
            print("Wipe cancelled. Nothing was deleted.")
            if line.lower() in FILLER:
                return True
        words = line.lower().split()
        if self.position is not None:  # browsing chunks
            if words in (["more"], ["/more"]):
                self.browse()
                return True
            if len(words) == 2 and words[0] in ("skip", "/skip") and words[1].isdecimal():
                self.browse(int(words[1]))
                return True
        if line.startswith("/"):
            return self.command(line)
        if line.lower().rstrip("!.? ") in FILLER or not any(c.isalnum() for c in line):
            print("That does not look like a question. Ask something, or type /help.")
            return True
        self.position = None  # a question ends browsing
        self.ask(line)
        return True

    def command(self, line):
        """Handle a /command. Returns False when it is time to quit."""
        name, _, arg = line.partition(" ")
        name, arg = name.lower(), arg.strip()

        if name in ("/exit", "/quit"):
            return False
        if name == "/help":
            print(HELP)
        elif name == "/load":
            changed = False
            for library in index.LIBRARIES:
                limit = self.settings["sec_limit_mb"] if library == "security" else None
                changed = index.sync_library(library, limit) or changed
            if changed:
                self.forget()
                self.position = None
        elif name == "/files":
            files = index.data_files(self.library)
            loaded = index.read_manifest(self.library)
            for path in files:
                shown = index.file_name(self.library, path)
                mark = "" if shown in loaded else "   (not loaded)"
                print(f"  {shown}  {path.stat().st_size / 1024 ** 2:.1f} MB{mark}")
            if not files:
                print(f"{self.folder} is empty.")
        elif name == "/storage":
            if arg:
                if not (arg.isdecimal() and int(arg) > 0):
                    print("Use /storage <MB>, for example /storage 800")
                    return True
                self.settings["sec_limit_mb"] = int(arg)
                self.save()
            used, limit = index.used_mb("security"), self.settings["sec_limit_mb"]
            filled = min(20, round(20 * used / limit))
            print(f"sec_data/ [{'#' * filled}{'-' * (20 - filled)}] {used:.1f} of {limit} MB used")
            if used > limit:
                print("Over the limit: new files will not be loaded until you remove some.")
        elif name == "/wipe":
            self.wipe(confirmed=arg.lower() == "yes")
        elif name == "/forget":
            self.forget()
            CONTEXT_FILE.unlink(missing_ok=True)
            print("Conversation forgotten. Your notes are still loaded.")
        elif name == "/memory" and not arg:
            print(f"Summary is {self.settings['memory']}.")
            print(self.read_context() or "current_context.md is empty.")
        elif name in ("/mode", "/marks", "/context", "/abstract", "/memory"):
            key = name[1:]
            allowed = {"mode": PROMPTS, "marks": MARKS, "context": CONTEXT_SIZES,
                       "abstract": ABSTRACT, "memory": SWITCH}[key]
            if arg.lower() not in allowed:
                print(f"Use {name} {'|'.join(allowed)}   (now: {self.settings[key]})")
            else:
                self.settings[key] = arg.lower()
                self.save()
                if key == "mode":
                    self.forget()
                    self.position = None
                print(f"{key} set to {arg.lower()}")
        elif name == "/quiz":
            self.study_task("Write 5 exam-style questions from these notes. "
                            "Do not give the answers until I ask.", arg)
        elif name == "/summary":
            if arg:
                self.study_task(f"Write concise revision notes on: {arg}", arg)
            else:
                print("Use /summary <topic>")
        elif name == "/chunks":
            self.position = 0
            self.browse()
        elif name == "/open":
            number = arg.lstrip("#")
            ids = [i for i in index.all_chunk_ids(self.library)
                   if number.isdecimal() and index.chunk_number(i) == int(number)]
            if ids:
                self.show_chunks(index.get_chunks(self.library, ids))
            else:
                print("Use /open <chunk number>, for example /open 12")
        elif name == "/sources":
            if self.used:
                self.show_sources(self.used)
            else:
                print("No notes used for the last answer.")
        elif name == "/status":
            for key, value in self.settings.items():
                print(f"  {key}: {value}")
            print(f"  model: {LLM_MODEL}")
            print(f"  files in {self.folder}: {len(index.data_files(self.library))}")
            print(f"  indexed chunks: {len(index.all_chunk_ids(self.library))}")
        else:
            print("Unknown command. Type /help")
        return True


def main():
    assistant = Assistant()
    for library in index.LIBRARIES:
        index.data_files(library)  # creates the folders on first run
    print(f"Study assistant ready ({assistant.settings['mode']} mode). Type /help for commands.")
    while True:
        try:
            line = input(f"\n[{assistant.settings['mode']}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        try:
            if not assistant.handle(line):
                break
        except KeyboardInterrupt:
            print("\nStopped.")
        except Exception as error:
            print(f"Error: {error}\nCheck that Ollama is running and both models are pulled.")
    print("Bye!")


if __name__ == "__main__":
    main()
