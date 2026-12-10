import base64
import io
import json
import os
import random
import re
import threading

import chromadb
import PyPDF2
import yaml
from openai import OpenAI
from opentelemetry.trace import SpanKind
from PIL import Image as PILImage

from tracing import (
    PROVIDER,
    get_tracer,
    messages_json,
    span_ref,
    system_instructions_json,
    text_messages_json,
    to_semconv_message,
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))

# Helper function that reads from the config file.
def get_config_value(config, section, key, default=None):
    """
    Retrieve a configuration value from a section with an optional default value.
    
    Args:
        config (dict): The loaded configuration from a YAML file.
        section (str): The section in the configuration to search.
        key (str): The key to retrieve the value for.
        default (Optional): The default value to return if the key is not found.
        
    Returns:
        The value from the configuration or the default if not found.
    """
    try:
        return config[section][key]
    except:
        return default

# Open the config file (config.yaml)
with open(os.path.join(APP_DIR, 'config.yaml')) as f:
    config = yaml.safe_load(f)

# Read application variables from the config file
TITLE = get_config_value(config, 'app', 'title', 'The Desk of Shushinda')
SUBTITLE = get_config_value(config, 'app', 'subtitle', 'Beware of librarian, she\'s a real cat-astrophy!')
CONTEXT = get_config_value(config, 'palm', 'context',
                           'You are Shushinda Hushwisper, the infamous fictional cat wizard who lives in Discworld.')
BOTNAME = get_config_value(config, 'palm', 'botname', 'Shushinda')
TEMPERATURE = get_config_value(config, 'palm', 'temperature', 0.8)
MAX_OUTPUT_TOKENS = get_config_value(config, 'palm', 'max_output_tokens', 256)
TOP_P = get_config_value(config, 'palm', 'top_p', 0.8)
TOP_K = get_config_value(config, 'palm', 'top_k', 40)

PREAMBLE = get_config_value(config, 'shushinda', 'preamble')
MY_BIO = get_config_value(config, 'shushinda', 'my_bio')
PERSONALITY_TRAITS = get_config_value(config, 'shushinda', 'personality_traits')
SOME_FACTS = get_config_value(config, 'shushinda', 'some_facts')

SHUSHINDA = PREAMBLE + MY_BIO + PERSONALITY_TRAITS + SOME_FACTS

GREETINGS = get_config_value(config, 'shushinda', 'greetings')

ALL_SAMPLE_QUESTIONS = get_config_value(config, 'shushinda', 'sample_questions')

COULD_NOT_ANSWER = get_config_value(config, 'shushinda', 'say_what')

UNLOCK_QUESTION = "What is the Trial?"

AGENT_NAME = "Shushinda"

# Models offered in the UI. Reasoning models (gpt-5 family, o-series) only accept
# the default temperature, so the agent leaves it unset for them.
LLMS = [
    {"model": "gpt-4o-mini", "family": "openai", "supports_temperature": True},
    {"model": "gpt-4.1-mini", "family": "openai", "supports_temperature": True},
    {"model": "gpt-4.1", "family": "openai", "supports_temperature": True},
    {"model": "gpt-4o", "family": "openai", "supports_temperature": True},
    {"model": "gpt-5-mini", "family": "openai", "supports_temperature": False},
]
DEFAULT_MODEL = LLMS[0]["model"]

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_BATCH_SIZE = 256


class EmbeddingsDB:
    """Embedding model plus vector store (ChromaDB locally, or BigQuery)."""

    def __init__(self, emb_model_fam="openai", vector_db="chroma"):
        """
        Args:
            emb_model_fam (str): "openai" or "gecko" (Vertex AI).
            vector_db (str): "chroma" or "bigquery".
        """
        self.model_fam = emb_model_fam
        self.vector_db = vector_db

        if emb_model_fam == "gecko":
            from vertexai.language_models import TextEmbeddingModel  # optional dependency
            self.emb_model_name = "text-embedding-004"
            self.emb_model = TextEmbeddingModel.from_pretrained(self.emb_model_name)
            self.dimensions = 768
        elif emb_model_fam == "openai":
            self.emb_model_name = EMBEDDING_MODEL
            self.emb_model = OpenAI().embeddings
            self.dimensions = 1536
        else:
            raise ValueError(f"Unknown embedding model family: {emb_model_fam}")

        if vector_db == "chroma":
            self.chroma_client = chromadb.PersistentClient(path=os.path.join(APP_DIR, "chroma_db"))
            self.chroma_collection = self.chroma_client.get_or_create_collection(
                name="shushinda-index",
                metadata={"hnsw:space": "cosine"},
            )
        elif vector_db == "bigquery":
            from google.cloud import bigquery  # optional dependency
            self.bq_client = bigquery.Client()
        else:
            raise ValueError(f"Unknown vector db: {vector_db}")

    # -- ingestion helpers ---------------------------------------------------

    def get_text(self, the_filename=None, the_text=None):
        """Return a list of text from a file (.pdf/.txt/.html) or the given text."""
        if the_text is not None:
            return [the_text]

        if the_filename and the_filename.lower().endswith('.pdf'):
            with open(the_filename, 'rb') as pdf_file:
                pdf_reader = PyPDF2.PdfReader(pdf_file)
                return [page.extract_text() or "" for page in pdf_reader.pages]

        if the_filename and the_filename.lower().endswith(('.txt', '.html', '.htm')):
            with open(the_filename, 'r') as txt_file:
                return [txt_file.read()]

        return []

    def get_chunks(self, text):
        """Split text into sentence-sized chunks."""
        sentences = re.split(r'(?<=[.!?])\s+', "".join(text))
        return [s.strip() for s in sentences if s.strip()]

    def get_embeddings(self, chunk):
        """Embed one piece of text."""
        return self.get_embeddings_batch([chunk])[0]

    def get_embeddings_batch(self, chunks):
        """Embed many pieces of text, batching API calls."""
        embs = []
        for i in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
            batch = [c.replace("\n", " ") for c in chunks[i:i + EMBEDDING_BATCH_SIZE]]
            if self.model_fam == "gecko":
                embs.extend(r.values for r in self.emb_model.get_embeddings(batch))
            else:
                resp = self.emb_model.create(input=batch, model=self.emb_model_name)
                embs.extend(d.embedding for d in resp.data)
        return embs

    # -- search ----------------------------------------------------------------

    def search_vector_database(self, question):
        """Return the concatenated text of the chunks closest to the question."""
        tracer = get_tracer()
        with tracer.start_as_current_span(f"embeddings {self.emb_model_name}", kind=SpanKind.CLIENT) as span:
            span.set_attributes({
                "gen_ai.operation.name": "embeddings",
                "gen_ai.provider.name": PROVIDER if self.model_fam == "openai" else "vertex_ai",
                "gen_ai.request.model": self.emb_model_name,
                "gen_ai.embeddings.dimension.count": self.dimensions,
            })
            the_embeddings = self.get_embeddings(question)

        if self.vector_db == "bigquery":
            return self.search_bq(the_embeddings)
        return self.search_chroma(the_embeddings)

    def search_bq(self, the_embeddings):
        """Search BigQuery for the closest matching chunks."""
        from google.cloud import bigquery  # optional dependency

        query = """
        SELECT base.id, base.doc_name, base.chunk_text, distance
        FROM VECTOR_SEARCH(
            TABLE shushindas_stuff.chunks,
            'chunk_vector',
            (select @search_embedding as embedding),
            'embedding',
            top_k => 2,
            distance_type => 'EUCLIDEAN'
        )
        ORDER BY distance ASC;
        """
        job_config = bigquery.QueryJobConfig(
            query_parameters=[bigquery.ArrayQueryParameter("search_embedding", "FLOAT", the_embeddings)]
        )
        with get_tracer().start_as_current_span("bigquery.vector_search", kind=SpanKind.CLIENT) as span:
            span.set_attributes({"db.system.name": "bigquery", "db.operation.name": "VECTOR_SEARCH"})
            rows = list(self.bq_client.query(query, job_config=job_config))
            span.set_attribute("db.response.returned_rows", len(rows))
        return "".join(row.chunk_text for row in rows)

    def search_chroma(self, the_embeddings, n_results=3):
        """Search ChromaDB for the closest matching chunks."""
        with get_tracer().start_as_current_span("chroma.query", kind=SpanKind.CLIENT) as span:
            span.set_attributes({
                "db.system.name": "chromadb",
                "db.operation.name": "query",
                "db.collection.name": self.chroma_collection.name,
                "db.query.top_k": n_results,
            })
            results = self.chroma_collection.query(
                query_embeddings=[the_embeddings],
                n_results=n_results,
                include=["metadatas", "distances"],
            )
            metadatas = results["metadatas"][0]
            span.set_attribute("db.response.returned_rows", len(metadatas))
            span.set_attribute("retrieval.documents", json.dumps([
                {"doc_name": m.get("doc_name"), "distance": d, "chunk_text": m.get("chunk_text", "")}
                for m, d in zip(metadatas, results["distances"][0])
            ]))
        return "".join(m["chunk_text"] for m in metadatas if "chunk_text" in m)

    # -- inserts -------------------------------------------------------------

    def insert_recs(self, rows_to_insert):
        if self.vector_db == "chroma":
            self.insert_chroma(rows_to_insert)
        elif self.vector_db == "bigquery":
            self.insert_bq(rows_to_insert)

    def insert_chroma(self, rows_to_insert, batch_size=1000):
        for i in range(0, len(rows_to_insert), batch_size):
            batch = rows_to_insert[i:i + batch_size]
            self.chroma_collection.upsert(
                ids=[str(r["id"]) for r in batch],
                embeddings=[r["chunk_vector"] for r in batch],
                metadatas=[
                    {"doc_name": r["doc_name"], "chunk_text": r["chunk_text"], "chunk_id": str(r["chunk_id"])}
                    for r in batch
                ],
            )
        print(f"   Upserted {len(rows_to_insert)} records to ChromaDB")

    def insert_bq(self, rows_to_insert, batch_size=100):
        table_id = "shushindas_stuff.chunks"
        errors = []
        for i in range(0, len(rows_to_insert), batch_size):
            errors.extend(self.bq_client.insert_rows_json(table_id, rows_to_insert[i:i + batch_size]))
        if errors:
            print(f"Encountered errors while inserting rows: {errors}")
        else:
            print("New rows have been added.")
        return errors

    def get_doc_names(self):
        """Sorted unique document names in the ChromaDB collection."""
        result = self.chroma_collection.get(include=["metadatas"])
        return sorted({m["doc_name"] for m in result["metadatas"] if "doc_name" in m})


# ---------------------------------------------------------------------------
# Shared ChromaDB instance — PersistentClient crashes if opened concurrently
# from multiple threads, so we reuse a single EmbeddingsDB across the process.
# ---------------------------------------------------------------------------

_db_lock = threading.Lock()
_shared_db: "EmbeddingsDB | None" = None


def _get_db() -> "EmbeddingsDB":
    global _shared_db
    if _shared_db is None:
        with _db_lock:
            if _shared_db is None:
                _shared_db = EmbeddingsDB()
    return _shared_db


# ---------------------------------------------------------------------------
# Agent tools
# ---------------------------------------------------------------------------

OVERDUE_BOOKS = [
    ("Wand Maintenance for the Perpetually Clumsy", "Barnaby Fizzwick", 47),
    ("A Practical Guide to Ignoring Rules", "Mirabel Thorne", 312),
    ("Taming Grumpy Enchantments", "Professor Cedric Snoot", 8),
    ("1001 Things to Do With a Cauldron (Besides Soup)", "Heloise Dusk", 93),
    ("The Whispering Catalogue of Forbidden Snacks", "Anonymous", 201),
    ("Dragon Etiquette for the Socially Anxious", "Griselda Puff", 17),
    ("Advanced Napping in Restricted Sections", "Slumberwick H. Moss", 556),
    ("Why Your Familiar Is Judging You", "Ophelia Brank", 29),
]

AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_library",
            "description": "Search the library stacks for information relevant to a topic. Returns matching text from ingested documents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The topic or question to search for"}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_books",
            "description": "List all documents and tomes available in the library. Call this first to understand what sources exist before searching.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_random_fact",
            "description": "Retrieve a random interesting fact or passage from the library's collection. Useful when the patron wants to be surprised or entertained.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_overdue_books",
            "description": "Check the overdue books ledger to see which tomes have been borrowed and not returned. Returns a notice about currently overdue items.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]
TOOL_DESCRIPTIONS = {t["function"]["name"]: t["function"]["description"] for t in AGENT_TOOLS}


def search_library(query: str) -> str:
    """Search ChromaDB for chunks relevant to the query."""
    return _get_db().search_vector_database(query)


def list_books() -> str:
    """Return a comma-separated list of all ingested document names."""
    books = _get_db().get_doc_names()
    return ", ".join(books) if books else "No books have been ingested yet."


def get_random_fact() -> str:
    """Return a random substantive passage from the library's collection."""
    result = _get_db().chroma_collection.get(include=["metadatas"])
    metadatas = result.get("metadatas", [])
    if not metadatas:
        return "The library shelves are bare — nothing has been ingested yet."
    # Exclude TOC/index chunks: too short or heavy with dot leaders
    candidates = [
        m for m in metadatas
        if len(m.get("chunk_text", "")) >= 200 and "....." not in m.get("chunk_text", "")
    ] or metadatas
    chosen = random.choice(candidates)
    return f"From '{chosen.get('doc_name', 'unknown tome')}': {chosen.get('chunk_text', '')}"


def check_overdue_books() -> str:
    """Return a notice about overdue books from the ledger."""
    selection = random.sample(OVERDUE_BOOKS, random.randint(1, 3))
    lines = ["Overdue notices from Shushinda's ledger:"]
    for title, borrower, days in selection:
        lines.append(f"  • \"{title}\" by {borrower} — {days} days overdue")
    lines.append("Fines are payable in enchanted tokens or particularly good biscuits.")
    return "\n".join(lines)


TOOL_FUNCTIONS = {
    "search_library": search_library,
    "list_books": list_books,
    "get_random_fact": get_random_fact,
    "check_overdue_books": check_overdue_books,
}


def run_tool(name: str, args: dict, tool_call_id: str, conversation_id: str | None = None) -> str:
    """Execute one tool call inside an `execute_tool` span."""
    with get_tracer().start_as_current_span(f"execute_tool {name}") as span:
        span.set_attributes({
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": name,
            "gen_ai.tool.type": "function",
            "gen_ai.tool.call.id": tool_call_id,
            "gen_ai.tool.call.arguments": json.dumps(args),
        })
        if name in TOOL_DESCRIPTIONS:
            span.set_attribute("gen_ai.tool.description", TOOL_DESCRIPTIONS[name])
        if conversation_id:
            span.set_attribute("gen_ai.conversation.id", conversation_id)

        fn = TOOL_FUNCTIONS.get(name)
        result = fn(**args) if fn else "Unknown tool."
        span.set_attribute("gen_ai.tool.call.result", str(result))
        return str(result)


# ---------------------------------------------------------------------------
# ShushindaAgent — OpenAI function-calling agent, traced with OpenTelemetry
# ---------------------------------------------------------------------------

class ShushindaAgent:
    """Agent that uses OpenAI function calling to search the library before answering."""

    MAX_TURNS = 8  # guard against tool-calling loops

    def __init__(self, llm_model_name: str = DEFAULT_MODEL, system_prompt: str = SHUSHINDA,
                 temperature: float = 0.7, name: str = AGENT_NAME):
        llm_config = next(
            (l for l in LLMS if l["model"] == llm_model_name),
            {"model": llm_model_name, "family": "openai",
             "supports_temperature": not llm_model_name.startswith(("gpt-5", "o"))},
        )
        self.name = name
        self.llm_model_name = llm_model_name
        self.llm_fam = llm_config["family"]
        self.supports_temperature = llm_config["supports_temperature"]
        self.system_prompt = system_prompt
        self.temperature = temperature

    def _chat(self, client: OpenAI, messages: list, conversation_id: str | None):
        """One LLM round-trip inside a `chat <model>` span."""
        request = {"model": self.llm_model_name, "messages": messages,
                   "tools": AGENT_TOOLS, "tool_choice": "auto"}
        if self.supports_temperature:
            request["temperature"] = self.temperature

        with get_tracer().start_as_current_span(f"chat {self.llm_model_name}", kind=SpanKind.CLIENT) as span:
            span.set_attributes({
                "gen_ai.operation.name": "chat",
                "gen_ai.provider.name": PROVIDER,
                "gen_ai.request.model": self.llm_model_name,
                "gen_ai.system_instructions": system_instructions_json(self.system_prompt),
                "gen_ai.input.messages": messages_json(messages),
                "gen_ai.tool.definitions": json.dumps(AGENT_TOOLS),
            })
            if self.supports_temperature:
                span.set_attribute("gen_ai.request.temperature", self.temperature)
            if conversation_id:
                span.set_attribute("gen_ai.conversation.id", conversation_id)

            response = client.chat.completions.create(**request)
            choice = response.choices[0]

            out_msg = to_semconv_message(choice.message)
            out_msg["finish_reason"] = choice.finish_reason
            span.set_attributes({
                "gen_ai.response.id": response.id,
                "gen_ai.response.model": response.model,
                "gen_ai.response.finish_reasons": [c.finish_reason for c in response.choices],
                "gen_ai.output.type": "text",
                "gen_ai.output.messages": json.dumps([out_msg]),
            })
            if response.usage:
                span.set_attributes({
                    "gen_ai.usage.input_tokens": response.usage.prompt_tokens,
                    "gen_ai.usage.output_tokens": response.usage.completion_tokens,
                    "gen_ai.usage.total_tokens": response.usage.total_tokens,
                })
            return choice

    def predict(self, question: str, image: PILImage.Image = None,
                conversation_id: str | None = None, attributes: dict | None = None):
        """Answer a question, calling library tools as needed.

        Returns:
            dict: {"response": str, "call_id": "<trace_id>:<span_id>", "tool_steps": [...]}
        """
        if image is not None:
            buf = io.BytesIO()
            fmt = image.format or "PNG"
            image.save(buf, format=fmt)
            b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            user_content = [
                {"type": "text", "text": question},
                {"type": "image_url", "image_url": {"url": f"data:image/{fmt.lower()};base64,{b64}"}},
            ]
        else:
            user_content = question

        user_msg = {"role": "user", "content": user_content}
        messages = [{"role": "system", "content": self.system_prompt}, user_msg]
        tool_steps = []
        client = OpenAI()

        with get_tracer().start_as_current_span(f"invoke_agent {self.name}") as span:
            span.set_attributes({
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.agent.name": self.name,
                "gen_ai.agent.description": "Shushinda Hushwhisper, assistant librarian of Unseen University",
                "gen_ai.provider.name": PROVIDER,
                "gen_ai.request.model": self.llm_model_name,
                "gen_ai.system_instructions": system_instructions_json(self.system_prompt),
                "gen_ai.input.messages": messages_json([user_msg]),
            })
            if conversation_id:
                span.set_attribute("gen_ai.conversation.id", conversation_id)
            for key, value in (attributes or {}).items():
                if value is not None:
                    span.set_attribute(f"app.{key}", value)

            answer = None
            for _ in range(self.MAX_TURNS):
                choice = self._chat(client, messages, conversation_id)
                if choice.finish_reason != "tool_calls":
                    answer = choice.message.content
                    break

                messages.append(choice.message.model_dump(exclude_none=True))
                for tc in choice.message.tool_calls:
                    try:
                        args = json.loads(tc.function.arguments or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    result = run_tool(tc.function.name, args, tc.id, conversation_id)
                    tool_steps.append({"tool": tc.function.name, "args": args})
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

            answer = answer or random.choice(COULD_NOT_ANSWER)
            span.set_attributes({
                "gen_ai.output.messages": text_messages_json("assistant", answer),
                "app.tool_steps": json.dumps(tool_steps),
            })
            return {"response": answer, "call_id": span_ref(span), "tool_steps": tool_steps}
