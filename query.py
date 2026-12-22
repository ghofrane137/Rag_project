"""
query.py

RAG pipeline: retrieval -> refusal check -> prompt -> LLM -> validated sources.

"""

import re
import sys

from indexing import get_collection, get_model
from llm import generate_answer

# ============================================================
# CONFIGURATION
# ============================================================

TOP_K = 4

# Cosine distance (0 = identical, higher = less similar).
# Refusal threshold, applied to the CLOSEST passage only.
# Calibrated on a first run (valid questions: best distance up to ~0.48,
# off-topic question: ~0.55). Only one off-topic question was available, so
# add your own off-topic questions and re-check with
#   python evaluation.py --retrieval-only
# Re-calibrate every time you change the chunking or the embedding model.
DISTANCE_THRESHOLD = 0.56

# Passages given to the LLM: those within CONTEXT_MARGIN of the closest one
# (at most TOP_K). A fixed threshold on every passage dropped useful
# secondary passages (e.g. "Justificatif de revenu" for a scholarship question).
CONTEXT_MARGIN = 0.20

# Generation is cut if the model starts inventing a new question.
STOP_SEQUENCES = ["QUESTION :"]

REFUSAL_MESSAGE = "Information non disponible dans les documents fournis."
NO_ANSWER_TOKEN = "INFORMATION_NON_DISPONIBLE"

DATE_KEYS = ("date_publication", "date", "date_de_publication", "publication_date")
VERSION_KEYS = ("version",)
TYPE_KEYS = ("type_document", "type", "type_de_document")


def first_value(metadata, keys):
    """Return the first non-empty metadata value among several possible column names."""

    lowered = {key.lower(): value for key, value in metadata.items()}

    for key in keys:
        value = lowered.get(key)
        if value not in (None, ""):
            return str(value)

    return ""


# ============================================================
# 1. RETRIEVAL
# ============================================================


def retrieve(question, top_k=TOP_K):
    """Return the top_k closest chunks (closest first) with their distance."""

    vector = get_model().encode(question, convert_to_numpy=True)

    results = get_collection().query(
        query_embeddings=[vector.tolist()],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []

    for text, metadata, distance in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        chunks.append(
            {"page_content": text, "metadata": metadata, "distance": float(distance)}
        )

    return chunks


def make_source(source_id, chunk):
    """Build the source record shown to the user for one passage."""

    metadata = chunk["metadata"]

    return {
        "source_id": source_id,
        "document_id": metadata.get("document_id", ""),
        "titre": metadata.get("titre", ""),
        "fichier": metadata.get("fichier", ""),
        "section": metadata.get("section", ""),
        "date": first_value(metadata, DATE_KEYS),
        "version": first_value(metadata, VERSION_KEYS),
        "distance": chunk["distance"],
        "page_content": chunk["page_content"],
    }


# ============================================================
# 2. PROMPT
# ============================================================


def format_source_header(source):
    parts = [f"Document : {source['titre']} ({source['fichier']})"]

    if source["section"]:
        parts.append(f"Section : {source['section']}")
    if source["date"]:
        parts.append(f"Date : {source['date']}")
    if source["version"]:
        parts.append(f"Version : {source['version']}")

    return " | ".join(parts)


def build_prompt(question, sources):

    context = "\n\n".join(
        f"[Source {s['source_id']}]\n{format_source_header(s)}\n{s['page_content']}"
        for s in sources
    )

    return f"""Tu es un assistant pour les étudiants de l'université X.
Réponds à la question en utilisant UNIQUEMENT les passages ci-dessous.

Règles :
1. N'utilise aucune connaissance extérieure et n'invente rien (dates, montants, conditions).
2. Lis TOUS les passages avant de répondre : la réponse peut se trouver dans n'importe lequel.
3. Après chaque information, cite le passage utilisé au format [Source 1], [Source 2].
4. Si plusieurs passages sont utiles, combine-les. Si deux passages se contredisent, \
privilégie le plus récent (date, version) et signale-le.
5. Réponds uniquement à la question posée, en français, en une à trois phrases. \
Ne pose pas de nouvelle question.
6. Si la question appelle une réponse par oui ou non, commence par « Oui » ou « Non », puis donne la règle qui le justifie.
7. Écris toujours des phrases normales en français. N'écris jamais de mots en majuscules reliés par des tirets bas, sauf pour la règle 8.
8. Seulement si aucun passage ne contient l'information demandée, réponds uniquement par : {NO_ANSWER_TOKEN}

EXEMPLE (sans rapport avec les passages réels) :
[Source 1]
Le prêt de matériel audiovisuel dure 7 jours.
Question : Quelle est la durée du prêt de matériel audiovisuel ?
Réponse : Le prêt de matériel audiovisuel dure 7 jours [Source 1].

PASSAGES :

{context}

QUESTION : {question}

RÉPONSE :"""


# ============================================================
# 3. CITATIONS
# ============================================================


def extract_citations(answer):
    """
    Return the unique passage numbers cited in the answer.

    Accepts [Source 1], [Source 1, Source 2], [Sources 1, 2].
    """

    numbers = []

    for match in re.finditer(
        r"\[\s*Sources?\s*([^\]]*)\]", answer, flags=re.IGNORECASE
    ):
        numbers.extend(int(n) for n in re.findall(r"\d+", match.group(1)))

    return list(dict.fromkeys(numbers))


def says_no_answer(answer):
    return bool(
        re.search(r"INFORMATION[_ ]NON[_ ]DISPONIBLE", answer, flags=re.IGNORECASE)
    )


def starts_with_no_answer(answer):
    """True if the answer BEGINS with the refusal token (a real partial answer would not)."""
    return bool(
        re.match(r"\W*INFORMATION[_ ]NON[_ ]DISPONIBLE", answer, flags=re.IGNORECASE)
    )


def remaining_content(answer):
    """Answer text left once citations and the refusal token are removed."""

    text = re.sub(r"\[\s*Sources?[^\]]*\]", " ", answer, flags=re.IGNORECASE)
    text = re.sub(r"INFORMATION[_ ]NON[_ ]DISPONIBLE", " ", text, flags=re.IGNORECASE)

    return re.sub(r"[\W_]+", " ", text).strip()


# ============================================================
# 4. FULL RAG ANSWER
# ============================================================


def refusal_result(reason, best_distance, retrieved, raw_model_output=None):
    return {
        "raw_model_output": raw_model_output,
        "answer": REFUSAL_MESSAGE,
        "sources": [],
        "refused": True,
        "refusal_reason": reason,
        "best_distance": best_distance,
        "retrieved": retrieved,
        "citation_fallback": False,
        "warnings": [],
    }


def generate_rag_answer(question, top_k=TOP_K, threshold=None):
    """
    Answer a question from the corpus.

    Returns a dict with:
        answer             final text shown to the user
        sources            validated sources (file, section, date, version, excerpt)
        refused            True if the answer is the refusal message
        refusal_reason     "distance_threshold" or "model" (None if not refused)
        best_distance      distance of the closest passage
        retrieved          all retrieved passages with distances (for analysis)
        citation_fallback  True if the model cited nothing valid and the
                           retrieved passages are shown as sources instead
        warnings           list of problems (invalid citations, ...)
    """

    if threshold is None:
        threshold = DISTANCE_THRESHOLD

    retrieved_chunks = retrieve(question, top_k)

    retrieved_chunks = retrieve(question, top_k)

    # Keep ALL information returned by ChromaDB.
    # Do not discard the original passage text.

    retrieved = [
        {
            "source": c["metadata"].get("fichier", ""),
            "fichier": c["metadata"].get("fichier", ""),
            "titre": c["metadata"].get("titre", ""),
            "section": c["metadata"].get("section", ""),
            "distance": c["distance"],
            "text": c["page_content"],
            "page_content": c["page_content"],
            "metadata": c["metadata"],
        }
        for c in retrieved_chunks
    ]

    best_distance = retrieved_chunks[0]["distance"] if retrieved_chunks else None

    # Safeguard 1: nothing close enough -> refuse WITHOUT calling the LLM.
    if best_distance is None or best_distance > threshold:
        return refusal_result("distance_threshold", best_distance, retrieved)

    context_chunks = [
        c for c in retrieved_chunks if c["distance"] <= best_distance + CONTEXT_MARGIN
    ]
    sources = [make_source(i + 1, chunk) for i, chunk in enumerate(context_chunks)]

    raw_answer = generate_answer(build_prompt(question, sources), stop=STOP_SEQUENCES)

    cited = extract_citations(raw_answer)
    available = {s["source_id"] for s in sources}
    valid = [n for n in cited if n in available]
    invalid = [n for n in cited if n not in available]

    warnings = []

    if invalid:
        warnings.append("Invalid source numbers cited: " + ", ".join(map(str, invalid)))

    # Safeguard 2: the model itself says the passages do not answer
    # (token at the start, or token without any valid citation),
    # or it returned no real content at all (only citations / nothing).
    if (
        starts_with_no_answer(raw_answer)
        or (says_no_answer(raw_answer) and not valid)
        or len(remaining_content(raw_answer)) < 10
    ):
        result = refusal_result("model", best_distance, retrieved, raw_answer)
        result["warnings"] = warnings
        return result

    # Partial answer: keep it, and write the unavailable part in French.
    answer = re.sub(
        r"INFORMATION[_ ]NON[_ ]DISPONIBLE",
        "Information non disponible dans les documents fournis",
        raw_answer,
        flags=re.IGNORECASE,
    ).strip()

    validated_sources = [s for s in sources if s["source_id"] in valid]
    citation_fallback = False

    # Every answer must show at least one source.
    if not validated_sources:
        validated_sources = sources
        citation_fallback = True
        warnings.append(
            "The model cited no valid passage: closest passages shown instead."
        )

    return {
        "raw_model_output": raw_answer,
        "answer": answer,
        "sources": validated_sources,
        "refused": False,
        "refusal_reason": None,
        "best_distance": best_distance,
        "retrieved": retrieved,
        "citation_fallback": citation_fallback,
        "warnings": warnings,
    }


# ============================================================
# 5. DISPLAY
# ============================================================


def format_distance(result):
    if result["best_distance"] is None:
        return "(no passage retrieved: is the index built?)"
    return f"(best distance: {result['best_distance']:.3f})"


def format_result(result, excerpt_chars=400):
    """Answer + sources + excerpts, as required by the project statement."""

    lines = [result["answer"]]

    if result["sources"]:

        lines.append("\nSources :")

        for s in result["sources"]:

            details = [s["fichier"] or s["titre"]]

            if s["section"]:
                details.append(f"section : « {s['section']} »")
            if s["date"]:
                details.append(f"date : {s['date']}")
            if s["version"]:
                details.append(f"version : {s['version']}")

            lines.append(f"- [Source {s['source_id']}] " + ", ".join(details))

            excerpt = s["page_content"].replace("\n", " ")
            if len(excerpt) > excerpt_chars:
                excerpt = excerpt[:excerpt_chars].rstrip() + "…"

            lines.append(f"    Extrait : « {excerpt} »")

    for warning in result["warnings"]:
        lines.append(f"\n[Avertissement : {warning}]")

    return "\n".join(lines)


if __name__ == "__main__":

    if len(sys.argv) > 1:
        questions = [" ".join(sys.argv[1:])]
    else:
        questions = None

    if questions:
        result = generate_rag_answer(questions[0])
        print(format_result(result))
        print("\n" + format_distance(result))

    else:
        while True:
            question = input("\nQuestion (empty to quit) : ").strip()
            if not question:
                break
            result = generate_rag_answer(question)
            print(format_result(result))
            print("\n" + format_distance(result))
