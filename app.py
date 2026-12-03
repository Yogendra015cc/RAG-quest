
import json
import webbrowser
from http.server import HTTPServer, BaseHTTPRequestHandler

from rag_engine import RAGEngine


HOST = "127.0.0.1"
PORT = 8501

engine = None


HTML = r"""
<!DOCTYPE html>
<html lang="en">

<head>

<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">

<title>RAG Quest | Enterprise Intelligence</title>

<style>

* {
    box-sizing: border-box;
}

body {
    margin: 0;
    background: #090e1a;
    color: #e2e8f0;
    font-family: "Segoe UI", Arial, sans-serif;
}

header {
    padding: 24px 6%;
    border-bottom: 1px solid #263449;
    background: #0f172a;
    display: flex;
    justify-content: space-between;
    align-items: center;
}

h1 {
    margin: 0;
    font-size: 28px;
    color: #60a5fa;
}

.subtitle {
    color: #94a3b8;
    font-size: 14px;
    margin-top: 5px;
}

.online {
    color: #4ade80;
    background: #14532d55;
    padding: 9px 15px;
    border-radius: 20px;
    font-size: 13px;
}

main {
    max-width: 1250px;
    padding: 25px;
    margin: auto;
}

.stats {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
    gap: 15px;
    margin-bottom: 25px;
}

.stat {
    background: #141e30;
    padding: 22px;
    border: 1px solid #263449;
    border-radius: 12px;
}

.stat strong {
    display: block;
    font-size: 26px;
    color: #60a5fa;
    margin-bottom: 6px;
}

.stat span {
    color: #94a3b8;
    font-size: 13px;
}

.panel {
    background: #141e30;
    border: 1px solid #263449;
    padding: 25px;
    border-radius: 14px;
    margin-bottom: 20px;
}

h2 {
    margin-top: 0;
    font-size: 20px;
}

textarea {
    width: 100%;
    min-height: 110px;
    resize: vertical;
    padding: 15px;
    border: 1px solid #334155;
    border-radius: 9px;
    color: white;
    background: #090e1a;
    font-size: 16px;
    font-family: inherit;
}

textarea:focus {
    outline: 2px solid #2563eb;
}

button {
    border: none;
    border-radius: 8px;
    padding: 13px 22px;
    color: white;
    background: #2563eb;
    cursor: pointer;
    font-size: 14px;
    font-weight: 600;
}

button:hover {
    background: #1d4ed8;
}

button:disabled {
    opacity: 0.45;
    cursor: not-allowed;
}

.actions {
    display: flex;
    gap: 12px;
    flex-wrap: wrap;
    margin-top: 15px;
}

.secondary {
    background: #263449;
}

.examples {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin-top: 15px;
}

.example {
    background: #1e293b;
    border: 1px solid #334155;
    color: #93c5fd;
    font-weight: normal;
    font-size: 12px;
    padding: 9px 12px;
}

#status {
    margin-top: 18px;
    color: #93c5fd;
    font-size: 14px;
}

#answer {
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    line-height: 1.8;
    font-size: 15px;
}

.evidence {
    padding: 15px;
    background: #0f172a;
    border: 1px solid #334155;
    border-radius: 8px;
    margin-bottom: 10px;
}

summary {
    color: #93c5fd;
    cursor: pointer;
    overflow-wrap: anywhere;
}

.evidence pre {
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    color: #cbd5e1;
    font-family: inherit;
    font-size: 13px;
    line-height: 1.6;
}

.source-label {
    color: #94a3b8;
    font-size: 11px;
    text-transform: uppercase;
    margin-bottom: 8px;
}

.pipeline {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    margin: 20px 0;
}

.pipeline span {
    padding: 8px 12px;
    background: #1e293b;
    border-radius: 6px;
    color: #93c5fd;
    font-size: 12px;
}

.note {
    font-size: 12px;
    color: #94a3b8;
    line-height: 1.6;
}

footer {
    color: #64748b;
    text-align: center;
    padding: 20px;
    font-size: 12px;
}

</style>

</head>

<body>

<header>

<div>
    <h1>RAG Quest</h1>
    <div class="subtitle">
        Enterprise Intelligence & Investigation System
    </div>
</div>

<div class="online">Local AI</div>

</header>

<main>

<div class="stats">

    <div class="stat">
        <strong>52,266</strong>
        <span>Knowledge records</span>
    </div>

    <div class="stat">
        <strong>11</strong>
        <span>Database tables</span>
    </div>

    <div class="stat">
        <strong>520</strong>
        <span>Indexed entities</span>
    </div>

    <div class="stat">
        <strong>Qwen 7B</strong>
        <span>Local language model</span>
    </div>

</div>

<section class="panel">

    <h2>New Investigation</h2>

    <textarea id="question"
        placeholder="Enter your investigation question..."></textarea>

    <div class="examples">

        <button class="example" id="sample1">
            Financial investigation
        </button>

        <button class="example" id="sample2">
            Security investigation
        </button>

    </div>

    <div class="pipeline">

        <span>Hybrid Search</span>
        &rarr;

        <span>Multi-Hop Retrieval</span>
        &rarr;

        <span>SQL Expansion</span>
        &rarr;

        <span>Reranking</span>
        &rarr;

        <span>LLM</span>
        &rarr;

        <span>Citations</span>

    </div>

    <div class="actions">

        <button id="run">
            Run Investigation
        </button>

        <button id="clear" class="secondary">
            Clear
        </button>

    </div>

    <div id="status">Ready for investigation.</div>

</section>

<section class="panel" id="resultPanel" hidden>

    <h2>Investigation Report</h2>

    <div id="answer"></div>

    <div class="actions">

        <button id="download" class="secondary" disabled>
            Download Report
        </button>

    </div>

</section>

<section class="panel" id="metricsPanel" hidden>

    <h2>Performance & Citation Validation</h2>

    <div class="stats" id="metrics"></div>

    <div class="note">
        Citation validation confirms that generated source IDs
        exist in the retrieved context. It does not independently
        verify every factual claim.
    </div>

</section>

<section class="panel" id="sourcesPanel" hidden>

    <h2>Evidence Explorer</h2>

    <div id="sources"></div>

</section>

</main>

<footer>

RAG Quest | Local RAG | Evidence-Grounded Investigations

</footer>

<script>

const byId = id => document.getElementById(id);

let lastResult = null;
let busy = false;

byId("sample1").onclick = () => {

    byId("question").value =
        "Which creator received a major Q3 payout despite " +
        "failing mandatory onboarding requirements? " +
        "How much was paid, and who approved it?";

};

byId("sample2").onclick = () => {

    byId("question").value =
        "Which cloud storage bucket caused the PII and SDK " +
        "exposure? What files were inside it, and which " +
        "security standard did it violate?";

};


function clearResults() {

    lastResult = null;

    byId("answer").textContent = "";
    byId("metrics").replaceChildren();
    byId("sources").replaceChildren();

    byId("resultPanel").hidden = true;
    byId("metricsPanel").hidden = true;
    byId("sourcesPanel").hidden = true;

    byId("download").disabled = true;

}


byId("clear").onclick = () => {

    if (busy) return;

    byId("question").value = "";

    clearResults();

    byId("status").textContent = "Ready for investigation.";

};


function metric(label, value) {

    const box = document.createElement("div");
    box.className = "stat";

    const strong = document.createElement("strong");
    strong.textContent = value;

    const span = document.createElement("span");
    span.textContent = label;

    box.append(strong, span);

    byId("metrics").appendChild(box);

}


function displayResult(result) {

    lastResult = result;

    byId("answer").textContent = result.answer;

    byId("metricsPanel").hidden = false;
    byId("sourcesPanel").hidden = false;

    byId("metrics").replaceChildren();
    byId("sources").replaceChildren();

    const seconds = value =>
        Number(value || 0).toFixed(2) + "s";

    metric("Total time", seconds(result.total_time));

    metric("Retrieval", seconds(result.retrieval_time));

    metric("Reranking", seconds(result.rerank_time));

    metric("Generation", seconds(result.generation_time));

    metric("Valid citation IDs",
        (result.valid_citations || []).length);

    metric("Invalid citation IDs",
        (result.invalid_citations || []).length);

    metric("Evidence records",
        (result.evidence || []).length);

    metric("Tokens per second",
        Number(result.tokens_per_second || 0).toFixed(2));

    const used = new Set(
        (result.valid_citations || [])
            .map(id => (result.citation_map || {})[id])
    );

    for (const record of result.evidence || []) {

        const details = document.createElement("details");

        details.className = "evidence";

        const summary = document.createElement("summary");

        summary.textContent =
            (used.has(record.citation) ? "CITED | " : "RETRIEVED | ") +
            record.citation;

        const source = document.createElement("p");

        source.className = "source-label";
        source.textContent = record.source;

        const content = document.createElement("pre");

        content.textContent = record.text;

        details.append(summary, source, content);

        byId("sources").appendChild(details);

    }

    byId("download").disabled = false;

}


async function investigate() {

    if (busy) return;

    const question = byId("question").value.trim();

    if (!question) {

        byId("status").textContent =
            "Please enter an investigation question.";

        return;

    }

    busy = true;

    clearResults();

    byId("run").disabled = true;
    byId("clear").disabled = true;
    byId("resultPanel").hidden = false;

    let raw = "";

    const started = Date.now();

    const timer = setInterval(() => {

        const elapsed = Math.floor(
            (Date.now() - started) / 1000
        );

        byId("status").textContent =
            "Processing investigation... " +
            elapsed + " seconds elapsed";

    }, 1000);

    function handleLine(line) {

        if (!line.trim()) return;

        const data = JSON.parse(line);

        if (data.type === "token") {

            raw += data.content;

            byId("answer").textContent = raw;

        } else if (data.type === "result") {

            displayResult(data.result);

        } else if (data.type === "error") {

            throw new Error(data.message);

        }

    }

    try {

        const response = await fetch("/ask", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({question})

        });

        if (!response.ok) {

            throw new Error("Request failed.");

        }

        const reader = response.body.getReader();

        const decoder = new TextDecoder();

        let buffer = "";

        while (true) {

            const {done, value} = await reader.read();

            if (done) break;

            buffer += decoder.decode(
                value, {stream: true}
            );

            const lines = buffer.split("\n");

            buffer = lines.pop();

            for (const line of lines) {

                handleLine(line);

            }

        }

        buffer += decoder.decode();

        if (buffer.trim()) {

            handleLine(buffer);

        }

        if (!lastResult) {

            throw new Error(
                "No final result received."
            );

        }

        byId("status").textContent =
            "Investigation complete.";

    } catch (error) {

        byId("status").textContent =
            "Error: " + error.message;

    } finally {

        clearInterval(timer);

        busy = false;

        byId("run").disabled = false;
        byId("clear").disabled = false;

    }

}


byId("run").onclick = investigate;


byId("question").addEventListener("keydown", event => {

    if (event.ctrlKey && event.key === "Enter") {

        investigate();

    }

});


byId("download").onclick = () => {

    if (!lastResult) return;

    const report =
        "RAG QUEST INVESTIGATION REPORT\n\n" +
        "QUESTION:\n" +
        (lastResult.question || "") +
        "\n\nANSWER:\n" +
        lastResult.answer +
        "\n\nTOTAL TIME: " +
        Number(lastResult.total_time || 0).toFixed(2) +
        " seconds\n\n" +
        "REFERENCED SOURCES:\n" +
        (lastResult.valid_citations || [])
            .map(id => lastResult.citation_map[id])
            .join("\n");

    const blob = new Blob(
        [report],
        {type: "text/plain;charset=utf-8"}
    );

    const url = URL.createObjectURL(blob);

    const a = document.createElement("a");

    a.href = url;
    a.download = "rag_quest_report.txt";

    a.click();

    setTimeout(() => URL.revokeObjectURL(url), 1000);

};

</script>

</body>
</html>
"""


class RequestHandler(BaseHTTPRequestHandler):

    def do_GET(self):

        if self.path != "/":

            self.send_error(404)
            return

        content = HTML.encode("utf-8")

        self.send_response(200)

        self.send_header(
            "Content-Type",
            "text/html; charset=utf-8"
        )

        self.send_header(
            "Content-Length",
            str(len(content))
        )

        self.end_headers()

        self.wfile.write(content)


    def send_event(self, data):

        line = (
            json.dumps(
                data,
                ensure_ascii=False,
                default=str
            ) + "\n"
        ).encode("utf-8")

        self.wfile.write(line)

        self.wfile.flush()


    def do_POST(self):

        if self.path != "/ask":

            self.send_error(404)
            return

        try:

            length = int(
                self.headers.get("Content-Length", 0)
            )

            if length <= 0 or length > 20000:

                self.send_error(400)
                return

            payload = json.loads(
                self.rfile.read(length)
            )

            question = payload.get("question", "")

            if not isinstance(question, str):

                self.send_error(400)
                return

            question = question.strip()

            if not question:

                self.send_error(400)
                return

        except (ValueError, TypeError, AttributeError):

            self.send_error(400)
            return

        self.send_response(200)

        self.send_header(
            "Content-Type",
            "application/x-ndjson; charset=utf-8"
        )

        self.send_header(
            "Cache-Control",
            "no-cache"
        )

        self.send_header(
            "Connection",
            "close"
        )

        self.end_headers()

        try:

            def on_token(token):

                self.send_event({
                    "type": "token",
                    "content": token
                })

            result = engine.ask(
                question,
                on_token=on_token
            )

            self.send_event({
                "type": "result",
                "result": result
            })

        except (BrokenPipeError, ConnectionResetError):

            print("Browser disconnected.")

        except Exception as error:

            try:

                self.send_event({
                    "type": "error",
                    "message": str(error)
                })

            except (
                BrokenPipeError,
                ConnectionResetError
            ):

                pass


if __name__ == "__main__":

    print("=" * 65)
    print("RAG QUEST WEB APPLICATION")
    print("=" * 65)

    engine = RAGEngine()

    server = HTTPServer(
        (HOST, PORT),
        RequestHandler
    )

    url = f"http://{HOST}:{PORT}"

    print("\nApplication running at:", url)

    print("Press Ctrl+C to stop the server.")

    webbrowser.open(url)

    try:

        server.serve_forever()

    except KeyboardInterrupt:

        print("\nStopping application...")

    finally:

        server.server_close()
        engine.close()

        print("Application closed.")
