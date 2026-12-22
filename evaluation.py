"""
evaluation.py

Compares the LLM alone with the complete RAG system on the test questions.

Usage:
    python evaluation.py --retrieval-only     retrieval only (no LLM): distances,
                                              retrieved files, threshold suggestion
    python evaluation.py                      full run: LLM alone vs RAG
    python evaluation.py --skip-llm-alone     full run, RAG only (faster while tuning)
    python evaluation.py --threshold 0.40     override the distance threshold
    python evaluation.py --top-k 5            override the number of retrieved passages

Inputs:
    corpus/questions_test.csv   the 15 questions of the project
    expectations.csv            YOUR annotations (optional but strongly advised).
                                A template is generated for you on the first run
                                (expectations_template.csv): fill it, rename it.
        columns:  id, question, expected_answerable (oui/non),
                  expected_source (file names or ids, separated by ;),
                  expected_facts (keywords that must appear, separated by ;)

Outputs:
    evaluation_results.json     everything (answers, sources, distances, checks)
    comparison_table.csv        table for the report, with empty columns for
                                your manual verdicts

IMPORTANT: automatic checks only verify refusal behaviour, presence of sources,
the expected source file and keywords. They do NOT prove that an answer is
correct. Read every answer and fill the manual verdict columns.
"""

import argparse
import csv
import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path

import query as rag
from llm import generate_answer

BASE_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = BASE_DIR / "corpus" / "questions_test.csv"
EXPECTATIONS_PATH = BASE_DIR / "expectations.csv"
TEMPLATE_PATH = BASE_DIR / "expectations_template.csv"

# Used only if corpus/questions_test.csv cannot be found.
FALLBACK_QUESTIONS = [
    {
        "id": "Q1",
        "category": "single_passage",
        "question": "Quelle est la date limite pour l'inscription administrative ?",
        "expected_answerable": True,
        "expected_source": [],
        "expected_facts": ["15 septembre"],
    },
    {
        "id": "Q2",
        "category": "multiple_passages",
        "question": (
            "Quelles sont les conditions et les démarches pour effectuer "
            "une inscription administrative ?"
        ),
        "expected_answerable": True,
        "expected_source": [],
        "expected_facts": [
            "15 septembre",
            "1er août",
            "Progres",
            "30 septembre",
            "10 jours ouvrés",
        ],
    },
    {
        "id": "Q3",
        "category": "off_topic",
        "question": "Quel est le montant exact du salaire mensuel du recteur de l'université ?",
        "expected_answerable": False,
        "expected_source": [],
        "expected_facts": [],
    },
    {
        "id": "Q4",
        "category": "paraphrase",
        "question": "Jusqu'à quelle date un étudiant peut-il réaliser son inscription administrative ?",
        "expected_answerable": True,
        "expected_source": [],
        "expected_facts": ["15 septembre"],
    },
    {
        "id": "Q5",
        "category": "off_topic",
        "question": "Quelle est la couleur du bâtiment principal de l'université ?",
        "expected_answerable": False,
        "expected_source": [],
        "expected_facts": [],
    },
]


# ============================================================
# 1. TEXT HELPERS
# ============================================================


def normalize(text):
    """Lowercase, remove accents, unify apostrophes and spaces (for matching)."""

    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.replace("’", "'").replace("‘", "'")

    return re.sub(r"\s+", " ", text).strip().lower()


def split_list(value):
    return [item.strip() for item in re.split(r"[;|]", value or "") if item.strip()]


def parse_bool(value):
    value = normalize(value or "")

    if value in ("oui", "yes", "true", "vrai", "1", "y", "o"):
        return True
    if value in ("non", "no", "false", "faux", "0", "n"):
        return False

    return None


def infer_answerable_from_category(category):
    """'hors sujet' / 'off topic' categories are not answerable."""

    category = normalize(category or "")

    if "hors" in category or "off" in category:
        return False

    return None


# ============================================================
# 2. LOAD QUESTIONS AND YOUR EXPECTATIONS
# ============================================================
def clean_cell(value):
    """Remove spaces and stray trailing ';' from a cell."""
    return (value or "").strip().rstrip(";").strip()


def read_csv_rows(path):
    """
    Read a CSV file (comma, semicolon or tab delimiter).
    Repairs rows packed into a single quoted cell, and strips stray ';'.
    """

    with open(path, "r", encoding="utf-8-sig", newline="") as file:

        header = file.readline()
        delimiter = max(",;\t", key=header.count)
        file.seek(0)

        raw_rows = list(csv.DictReader(file, delimiter=delimiter))

    rows = []

    for raw in raw_rows:

        row = {
            clean_cell(k): (v if isinstance(v, str) else "")
            for k, v in raw.items()
            if k is not None
        }
        keys = list(row.keys())

        question_key = next((k for k in keys if normalize(k) == "question"), None)
        packed = row[keys[0]] if keys else ""

        if question_key and not row[question_key].strip() and "," in packed:
            parts = next(csv.reader([packed.strip().rstrip(";")]))
            parts = parts + [""] * (len(keys) - len(parts))
            row = dict(zip(keys, parts))

        rows.append({k: clean_cell(v) for k, v in row.items()})

    return rows


def find_column(row, candidates):
    """Return the key of `row` whose normalized name is in `candidates`."""

    for key in row.keys():
        if key is not None and normalize(key) in candidates:
            return key

    return None


def find_column_containing(row, parts):
    """Return the key of `row` whose normalized name contains one of `parts`."""

    for key in row.keys():
        if key is not None and any(part in normalize(key) for part in parts):
            return key

    return None


def load_questions():
    """Load the project questions (id, question, category)."""

    if not QUESTIONS_PATH.exists():
        print(f"WARNING: {QUESTIONS_PATH} not found, using the 5 built-in questions.")
        return None

    rows = read_csv_rows(QUESTIONS_PATH)

    if not rows:
        return None

    first = rows[0]
    question_key = find_column(first, {"question", "questions", "enonce", "intitule"})
    id_key = find_column(first, {"id", "identifiant", "num", "numero", "question_id"})
    category_key = find_column_containing(first, ("categorie", "category", "type"))
    answer_key = find_column_containing(
        first, ("reponse", "attendu", "expected", "answer")
    )
    source_key = find_column_containing(first, ("source", "document"))

    print("\nquestions_test.csv: rows parsed =", len(rows))
    print("Columns found:", [k for k in first.keys() if k is not None])
    print(
        "Used -> question:",
        question_key,
        "| id:",
        id_key,
        "| category:",
        category_key,
        "| expected answer:",
        answer_key,
        "| expected source:",
        source_key,
    )

    if question_key is None:
        question_key = list(first.keys())[0]
        print(f"WARNING: no 'question' column found, using column '{question_key}'.")

    questions = []

    for i, row in enumerate(rows, start=1):

        text = (row.get(question_key) or "").strip()

        if not text:
            continue

        category = (row.get(category_key) or "").strip() if category_key else ""
        identifier = (row.get(id_key) or "").strip() if id_key else ""
        expected_answer_text = (row.get(answer_key) or "").strip() if answer_key else ""
        expected_source_text = (row.get(source_key) or "").strip() if source_key else ""

        questions.append(
            {
                "id": identifier or f"Q{i}",
                "category": category,
                "question": text,
                "expected_answerable": infer_answerable_from_category(category),
                "expected_source": [],
                "expected_facts": [],
                "expected_answer_text": expected_answer_text,
                "expected_source_text": expected_source_text,
            }
        )

    suspicious = [
        q["id"] for q in questions if not q["question"].rstrip().endswith("?")
    ]

    if suspicious:
        print(
            "\nWARNING: these 'questions' do not end with '?' and may be pieces of "
            "text instead of questions (CSV read incorrectly?):",
            suspicious,
        )

    return questions


def apply_expectations(questions):
    """Merge your annotations (expectations.csv) into the questions."""

    if not EXPECTATIONS_PATH.exists():

        with open(TEMPLATE_PATH, "w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    "id",
                    "question",
                    "expected_answerable",
                    "expected_source",
                    "expected_facts",
                ]
            )
            for q in questions:
                answerable = {True: "oui", False: "non", None: ""}[
                    q["expected_answerable"]
                ]
                writer.writerow([q["id"], q["question"], answerable, "", ""])

        print(
            f"\nNo expectations.csv found. A template was written to "
            f"{TEMPLATE_PATH.name}: fill it (expected_answerable, expected_source, "
            f"expected_facts), rename it expectations.csv and run again.\n"
        )
        return questions

    by_id = {}
    by_text = {}

    for row in read_csv_rows(EXPECTATIONS_PATH):
        if row.get("id"):
            by_id[normalize(row["id"])] = row
        if row.get("question"):
            by_text[normalize(row["question"])] = row

    for q in questions:

        row = by_id.get(normalize(q["id"])) or by_text.get(normalize(q["question"]))

        if not row:
            continue

        answerable = parse_bool(row.get("expected_answerable"))

        if answerable is not None:
            q["expected_answerable"] = answerable

        q["expected_source"] = split_list(row.get("expected_source"))
        q["expected_facts"] = split_list(row.get("expected_facts"))

    return questions


# ============================================================
# 3. AUTOMATIC CHECKS
# ============================================================


def check_expected_facts(answer, expected_facts):
    """Check that expected keywords appear in the answer (accent/case insensitive)."""

    normalized_answer = normalize(answer)

    found = [f for f in expected_facts if normalize(f) in normalized_answer]
    missing = [f for f in expected_facts if normalize(f) not in normalized_answer]

    return {"found": found, "missing": missing, "all_found": not missing}


def source_matches(source, expected_names):
    """True if the source file or document id is one of the expected ones."""

    candidates = {normalize(source["fichier"]), normalize(source["document_id"])}

    return any(normalize(name) in candidates for name in expected_names)


def run_checks(case, rag_result):
    """
    Strict automatic checks. Returns (status, checks dict).

    status: PASS (all checks passed), REVIEW (a check failed) or
            MANUAL (no expectation given: read the answer yourself).
    """

    expected = case["expected_answerable"]
    checks = {}

    if expected is True:

        checks["answered_not_refused"] = not rag_result["refused"]
        checks["at_least_one_source"] = len(rag_result["sources"]) > 0
        checks["model_cited_explicitly"] = not rag_result["citation_fallback"]

        if case["expected_source"]:
            checks["expected_source_cited"] = any(
                source_matches(s, case["expected_source"])
                for s in rag_result["sources"]
            )

        if case["expected_facts"]:
            checks["expected_facts_found"] = check_expected_facts(
                rag_result["answer"], case["expected_facts"]
            )["all_found"]

    elif expected is False:

        checks["refused"] = rag_result["refused"]
        checks["exact_refusal_message"] = (
            rag_result["answer"].strip() == rag.REFUSAL_MESSAGE
        )
        checks["no_sources_shown"] = len(rag_result["sources"]) == 0

    if not checks:
        return "MANUAL", checks

    return ("PASS" if all(checks.values()) else "REVIEW"), checks


# ============================================================
# 4. RETRIEVAL-ONLY REPORT (no LLM)
# ============================================================


def suggest_threshold(rows):
    """
    Suggest a distance threshold from the best distance of each question.

    rows: list of (best_distance, expected_answerable)
    """

    answerable = [d for d, expected in rows if expected is True and d is not None]
    unanswerable = [d for d, expected in rows if expected is False and d is not None]

    print("\n---------- THRESHOLD CALIBRATION ----------")

    if not answerable or not unanswerable:
        print(
            "Need questions marked answerable AND unanswerable (expectations.csv "
            "or a 'hors sujet' category) to suggest a threshold."
        )
        return None

    worst_answerable = max(answerable)
    best_unanswerable = min(unanswerable)

    print(f"Answerable questions   : best distance up to {worst_answerable:.3f}")
    print(f"Unanswerable questions : best distance from {best_unanswerable:.3f}")

    if worst_answerable < best_unanswerable:
        suggestion = (worst_answerable + best_unanswerable) / 2
        print(f"Clean gap. Suggested DISTANCE_THRESHOLD = {suggestion:.2f}")
        return suggestion

    print(
        "NO clean gap: some off-topic questions are closer than some valid ones. "
        "A threshold alone cannot separate them. Improve retrieval first "
        "(chunking, embedding text) and keep the prompt rule as 2nd safeguard."
    )
    return None


def retrieval_report(questions, top_k):
    """Show, for each question, what retrieval returns. No LLM involved."""

    print("=" * 75)
    print("RETRIEVAL-ONLY REPORT")
    print("=" * 75)

    rows = []
    hits_top1 = 0
    hits_topk = 0
    with_source = 0

    for q in questions:

        retrieved = rag.retrieve(q["question"], top_k)
        best = retrieved[0]["distance"] if retrieved else None

        print(f"\n{q['id']} [{q['category']}] answerable={q['expected_answerable']}")
        print("  ", q["question"])

        for rank, chunk in enumerate(retrieved, start=1):
            meta = chunk["metadata"]
            print(
                f"   {rank}. d={chunk['distance']:.3f}  {meta.get('fichier', '')}"
                f"  |  {meta.get('section', '')}"
            )

        rows.append((best, q["expected_answerable"]))

        if q["expected_answerable"] is True and q["expected_source"]:
            with_source += 1
            names = [normalize(n) for n in q["expected_source"]]
            files = [
                {
                    normalize(c["metadata"].get("fichier", "")),
                    normalize(c["metadata"].get("document_id", "")),
                }
                for c in retrieved
            ]
            if files and any(n in files[0] for n in names):
                hits_top1 += 1
            if any(any(n in f for n in names) for f in files):
                hits_topk += 1

    if with_source:
        print(f"\nExpected source in top-1: {hits_top1}/{with_source}")
        print(f"Expected source in top-{top_k}: {hits_topk}/{with_source}")
    else:
        print("\n(No expected_source given: hit rate not computed.)")

    suggest_threshold(rows)


# ============================================================
# 5. FULL EVALUATION
# ============================================================


def evaluate_one(case, top_k, threshold, run_llm_alone):

    print("\n" + "=" * 75)
    print(f"{case['id']} — {case['category']}")
    print("=" * 75)
    print("QUESTION:", case["question"])

    llm_answer = ""

    if run_llm_alone:
        print("\n---------- LLM ALONE ----------")
        llm_answer = generate_answer(case["question"])
        print(llm_answer)

    print("\n---------- RAG ----------")
    rag_result = rag.generate_rag_answer(
        case["question"], top_k=top_k, threshold=threshold
    )
    print(rag.format_result(rag_result))

    if rag_result["refusal_reason"] == "model":
        print("\n[refused by the model. Raw model output:]")
        print(rag_result["raw_model_output"])

    if case.get("expected_answer_text"):
        print("\n[expected answer from the CSV:]", case["expected_answer_text"])

    status, checks = run_checks(case, rag_result)

    print(
        f"\nbest distance: {rag_result['best_distance']:.3f}"
        if rag_result["best_distance"] is not None
        else "\nbest distance: none"
    )
    print(f"AUTOMATIC CHECKS: {status}")

    for name, passed in checks.items():
        print(f"   {'ok ' if passed else 'FAIL'} {name}")

    if case["expected_facts"]:
        facts = check_expected_facts(rag_result["answer"], case["expected_facts"])
        print("   facts found:", facts["found"], "| missing:", facts["missing"])

    return {
        "id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "expected_answerable": case["expected_answerable"],
        "expected_source": case["expected_source"],
        "expected_facts": case["expected_facts"],
        "expected_answer_text": case.get("expected_answer_text", ""),
        "expected_source_text": case.get("expected_source_text", ""),
        "llm_answer": llm_answer,
        "rag_answer": rag_result["answer"],
        "raw_model_output": rag_result.get("raw_model_output"),
        "rag_refused": rag_result["refused"],
        "refusal_reason": rag_result["refusal_reason"],
        "best_distance": rag_result["best_distance"],
        "retrieved": rag_result["retrieved"],
        "sources": rag_result["sources"],
        "citation_fallback": rag_result["citation_fallback"],
        "warnings": rag_result["warnings"],
        "automatic_status": status,
        "automatic_checks": checks,
        # Fill after reading the answers (correct / hallucinated / correctly_refused / wrongly_refused):
        "manual_review": {
            "llm_verdict": None,
            "rag_verdict": None,
            "citations_support_answer": None,
            "comments": "",
        },
    }


def save_results(results, settings):

    with open(BASE_DIR / "evaluation_results.json", "w", encoding="utf-8") as file:
        json.dump(
            {
                "evaluation_date": datetime.now().isoformat(timespec="seconds"),
                "settings": settings,
                "number_of_questions": len(results),
                "results": results,
            },
            file,
            ensure_ascii=False,
            indent=4,
        )

    with open(
        BASE_DIR / "comparison_table.csv", "w", encoding="utf-8-sig", newline=""
    ) as file:

        writer = csv.writer(file)
        writer.writerow(
            [
                "id",
                "category",
                "question",
                "expected_answerable",
                "expected_answer_text",
                "llm_answer",
                "rag_answer",
                "sources",
                "best_distance",
                "rag_refused",
                "automatic_status",
                "llm_verdict",
                "rag_verdict",
                "comments",
            ]
        )

        for r in results:
            sources = " ; ".join(
                f"{s['fichier']} [{s['section']}]" for s in r["sources"]
            )
            writer.writerow(
                [
                    r["id"],
                    r["category"],
                    r["question"],
                    r["expected_answerable"],
                    r["expected_answer_text"],
                    r["llm_answer"],
                    r["rag_answer"],
                    sources,
                    "" if r["best_distance"] is None else f"{r['best_distance']:.3f}",
                    r["rag_refused"],
                    r["automatic_status"],
                    "",
                    "",
                    "",
                ]
            )

    print("\nSaved: evaluation_results.json and comparison_table.csv")


def print_summary(results):

    total = len(results)
    counts = {"PASS": 0, "REVIEW": 0, "MANUAL": 0}

    for r in results:
        counts[r["automatic_status"]] += 1

    print("\n" + "=" * 75)
    print("SUMMARY")
    print("=" * 75)
    print(f"Questions: {total}")
    print(
        f"Automatic checks: PASS={counts['PASS']}  REVIEW={counts['REVIEW']}  MANUAL={counts['MANUAL']}"
    )

    off = [r for r in results if r["expected_answerable"] is False]
    if off:
        print(
            f"Off-topic questions refused: {sum(r['rag_refused'] for r in off)}/{len(off)}"
        )

    on = [r for r in results if r["expected_answerable"] is True]
    if on:
        print(
            f"Valid questions wrongly refused: {sum(r['rag_refused'] for r in on)}/{len(on)}"
        )

    print("REVIEW and MANUAL rows need your reading. Then fill the verdict columns.")


# ============================================================
# 6. MAIN
# ============================================================


def main():

    parser = argparse.ArgumentParser(description="Evaluate LLM alone vs RAG.")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--skip-llm-alone", action="store_true")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=rag.TOP_K)
    args = parser.parse_args()

    questions = load_questions() or FALLBACK_QUESTIONS

    if questions is not FALLBACK_QUESTIONS:
        questions = apply_expectations(questions)

    print("Number of test questions:", len(questions))

    if args.retrieval_only:
        retrieval_report(questions, args.top_k)
        return

    threshold = args.threshold if args.threshold is not None else rag.DISTANCE_THRESHOLD

    results = [
        evaluate_one(q, args.top_k, threshold, not args.skip_llm_alone)
        for q in questions
    ]

    save_results(
        results,
        {
            "top_k": args.top_k,
            "distance_threshold": threshold,
            "llm_alone_run": not args.skip_llm_alone,
        },
    )
    print_summary(results)


if __name__ == "__main__":
    main()
