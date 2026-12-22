from __future__ import annotations

import csv
import html
import json
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import streamlit as st

import llm
import query as rag

# ---------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
CORPUS_DIR = BASE_DIR / "corpus"
TEST_CSV_CANDIDATES = [
    CORPUS_DIR / "questions_test.csv",
    BASE_DIR / "questions_test.csv",
]

MODEL_OPTIONS = {
    "Qwen 2.5 · 3B": "qwen2.5:3b",
    "Qwen 2.5 · 7B": "qwen2.5:7b",
}

MODE_OPTIONS = ["LLM seul", "LLM + RAG", "Comparaison"]
NAV_ITEMS = ["Accueil", "Fields", "General questions", "Read more about us"]

# Strictly the 15 corpus questions (10 fields: DOC-001..007, 009, 010, Hors sujet)
FALLBACK_CORPUS_CSV = """question_id,question,reponse_attendue,source_attendue,type
Q01,Puis-je m'inscrire après le 15 septembre ?,"Non, sauf dérogation exceptionnelle accordée par la scolarité. Une demande peut être déposée jusqu'au 30 septembre en cas de force majeure, maladie ou changement de situation familiale.",DOC-002,standard
Q02,Quelle est la part de l'évaluation continue dans la note finale ?,L'évaluation continue représente 40 pour cent de la note finale.,DOC-001,standard
Q03,Quels documents faut-il pour demander une bourse sociale ?,Un justificatif de revenu familial datant de moins de 12 mois doit être joint au dossier.,DOC-004,standard
Q04,Un étudiant ayant une moyenne de 11 peut-il obtenir la bourse sociale ?,"Non, la bourse sociale requiert une moyenne supérieure ou égale à 12 sur 20.",DOC-004,standard
Q05,Combien d'appareils peuvent se connecter au Wi-Fi X-Campus ?,La connexion est limitée à trois appareils par étudiant.,DOC-005,standard
Q06,Que faire si j'ai perdu l'accès à mon compte étudiant ?,Contacter le support informatique ; le délai de rétablissement est de 48 heures ouvrées.,DOC-005,standard
Q07,Quelle est la durée minimale d'un stage de licence ?,12 semaines minimum.,DOC-006,standard
Q08,La bibliothèque est-elle ouverte le samedi 3 octobre 2026 ?,"Non, elle sera fermée ce jour-là en raison de travaux.",DOC-010,multi-documents
Q09,Un étudiant salarié avec un revenu familial inférieur à 15 000 dinars peut-il demander une aide complémentaire ?,"Oui, sous réserve de fournir un contrat de travail et un justificatif de revenu.",DOC-004,standard
Q10,Puis-je emprunter 12 livres à la bibliothèque ?,"Non, la limite est de 3 documents pour une durée de 21 jours.",DOC-007,standard
Q11,L'université peut-elle me demander mon mot de passe par courriel ?,Non. L'université ne demande jamais de mot de passe.,DOC-009,standard
Q12,Que se passe-t-il si je suis absent à un examen sans justificatif ?,L'absence non justifiée entraîne la note de zéro.,DOC-003,standard
Q13,Quand a lieu la session de rattrapage ?,En Fevrier.,DOC-003,standard
Q14,Quelle est la politique de l'université concernant les fusées étudiantes ?,Information non disponible dans les documents fournis.,,hors_sujet
Q15,Puis-je obtenir une bourse si mon justificatif de revenu manque ?,"Non. Sans justificatif de revenu, la demande est considérée comme incomplète.",DOC-004,standard
"""


# ---------------------------------------------------------------------
# Page configuration and visual design (Light Blue & Light Pink)
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Assistant universitaire",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600&display=swap');

    :root {
        --ink: #202a35;
        --muted: #6c7a89;
        --blue-soft: #dceefa;
        --blue-mid: #c5e2f5;
        --blue-strong: #8dbbd8;
        --pink-soft: #f8e5ed;
        --pink-mid: #f2d2e0;
        --line: #e5ecf2;
        --paper: #ffffff;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        color: var(--ink);
    }
    .stApp {
        background:
            radial-gradient(circle at 12% 8%, rgba(220, 238, 250, 0.55), transparent 36%),
            radial-gradient(circle at 90% 14%, rgba(248, 229, 237, 0.6), transparent 38%),
            var(--paper);
    }

    /* Push content below Streamlit's fixed Deploy / menu header */
    header[data-testid="stHeader"] {
        background: rgba(255, 255, 255, 0.85) !important;
        backdrop-filter: blur(6px);
        height: 2.75rem !important;
    }
    .block-container {
        max-width: 1120px;
        padding-top: 3.6rem !important;
        padding-bottom: 7.5rem;
    }

    /* Top bar */
    .topbar-wrap {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        padding: 0.65rem 1rem;
        margin-bottom: 0.85rem;
        border: 1px solid var(--line);
        border-radius: 18px;
        background: rgba(255, 255, 255, 0.92);
        backdrop-filter: blur(8px);
    }
    .brand {
        font-family: 'Playfair Display', serif;
        font-size: 1.35rem;
        font-weight: 600;
        color: #202a35;
        display: inline-flex;
        align-items: center;
        gap: 0.55rem;
        white-space: nowrap;
    }
    .brand-dot-blue {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background: var(--blue-strong);
        display: inline-block;
    }
    .brand-dot-pink {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background: var(--pink-mid);
        display: inline-block;
        margin-left: -4px;
    }

    /* Hero */
    .hero {
        text-align: center;
        padding: 1.8rem 0 1rem 0;
    }
    .hero h1 {
        font-family: 'Playfair Display', serif;
        font-size: clamp(2.05rem, 4vw, 3.1rem);
        font-weight: 500;
        letter-spacing: -1.2px;
        color: #202a35;
        margin: 0.35rem 0 0.5rem 0;
    }
    .hero p {
        color: var(--muted);
        font-size: 1rem;
        margin: 0;
    }
    .eyebrow {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        background: var(--pink-soft);
        color: #4b3943;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        font-size: 0.68rem;
        font-weight: 700;
    }
    .field-pill {
        display: inline-block;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        background: var(--blue-soft);
        color: #213747;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 0.65rem;
    }

    /* Cards & panels */
    .soft-panel {
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 0.9rem 1.15rem;
        background: linear-gradient(135deg, rgba(220, 238, 250, 0.42), rgba(248, 229, 237, 0.42));
        margin-bottom: 1.1rem;
    }
    .doc-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
        padding-bottom: 0.65rem;
        margin-bottom: 0.75rem;
        border-bottom: 1px solid var(--line);
        flex-wrap: wrap;
    }
    .doc-badge {
        background: var(--pink-soft);
        color: #4a3540;
        font-size: 0.74rem;
        font-weight: 600;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        white-space: nowrap;
    }
    .qa-answer-box {
        background: linear-gradient(135deg, rgba(220, 238, 250, 0.35), rgba(248, 229, 237, 0.35));
        border: 1px solid var(--line);
        border-radius: 12px;
        padding: 0.75rem 0.95rem;
        margin-top: 0.45rem;
        margin-bottom: 0.65rem;
        color: var(--ink);
        font-size: 0.95rem;
    }

    /* Buttons */
    div.stButton > button {
        border-radius: 12px;
        border: 1px solid #dce6ee;
        background: #ffffff;
        color: #263340;
        font-weight: 500;
        transition: all 0.15s ease;
    }
    div.stButton > button:hover {
        border-color: var(--blue-strong);
        background: var(--blue-soft);
        color: #1c2c3a;
    }
    div.stButton > button[kind="primary"] {
        background: var(--blue-soft);
        border: 1px solid var(--blue-strong);
        color: #1c2c3a;
        font-weight: 600;
    }
    div.stButton > button[kind="primary"]:hover {
        background: var(--pink-soft);
        border-color: var(--pink-mid);
    }

    /* Claude-like bottom composer bar */
    .composer-dock {
        position: fixed;
        left: 0;
        right: 0;
        bottom: 0;
        z-index: 99;
        padding: 0.6rem 1rem 0.8rem 1rem;
        background: linear-gradient(180deg, rgba(255,255,255,0) 0%, rgba(255,255,255,0.95) 28%, #ffffff 100%);
        border-top: 1px solid rgba(229, 236, 242, 0.85);
    }
    .composer-inner {
        max-width: 960px;
        margin: 0 auto;
        background: #ffffff;
        border: 1.5px solid #d7e4ee;
        border-radius: 22px;
        padding: 0.5rem 0.7rem 0.4rem 0.8rem;
        box-shadow: 0 8px 28px rgba(32, 42, 53, 0.08);
    }
    .composer-inner:focus-within {
        border-color: var(--blue-strong);
        box-shadow: 0 8px 30px rgba(141, 187, 216, 0.25);
    }
    .composer-meta {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        margin-top: 0.22rem;
        padding: 0 0.2rem;
        font-size: 0.75rem;
        color: var(--muted);
    }
    .pill-tag {
        display: inline-flex;
        align-items: center;
        padding: 0.14rem 0.55rem;
        border-radius: 999px;
        background: var(--blue-soft);
        color: #213747;
        font-weight: 600;
        margin-right: 0.3rem;
    }
    .pill-tag.pink {
        background: var(--pink-soft);
        color: #4d3542;
    }

    [data-testid="stMetric"] {
        background: linear-gradient(180deg, rgba(220, 238, 250, 0.42), rgba(248, 229, 237, 0.35));
        border: 1px solid var(--line);
        padding: 0.75rem;
        border-radius: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Helpers & encoding repair
# ---------------------------------------------------------------------
def find_test_csv() -> Path | None:
    for path in TEST_CSV_CANDIDATES:
        if path.exists():
            return path
    return None


def corpus_documents() -> list[Path]:
    if not CORPUS_DIR.exists():
        return []
    return sorted(
        p
        for p in CORPUS_DIR.rglob("*.md")
        if p.is_file() and not any(part.startswith(".") for part in p.parts)
    )


def decode_bytes_smart(raw: bytes) -> str:
    """Decode UTF-8, UTF-16 (LE/BE with or without BOM), or repair NUL-interleaved files."""
    if not raw:
        return ""
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace").replace("\x00", "")

    if len(raw) >= 4:
        even_nulls = raw[1::2].count(0)
        odd_nulls = raw[0::2].count(0)
        if even_nulls > len(raw) // 5:
            return raw.decode("utf-16-le", errors="replace").replace("\x00", "")
        if odd_nulls > len(raw) // 5:
            return raw.decode("utf-16-be", errors="replace").replace("\x00", "")

    if b"\x00" in raw:
        stripped = raw.replace(b"\x00", b"")
        try:
            return stripped.decode("utf-8-sig")
        except UnicodeDecodeError:
            return stripped.decode("cp1252", errors="replace")

    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def read_document_utf8(path: Path) -> str:
    text = decode_bytes_smart(path.read_bytes())
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _normalize_csv_lines(raw_text: str) -> str:
    cleaned_lines: list[str] = []
    for line in raw_text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith('"') and s.endswith('";'):
            s = s[1:-2].replace('""', '"')
        elif s.endswith(";"):
            s = s[:-1]
        cleaned_lines.append(s)
    return "\n".join(cleaned_lines)


def load_corpus_qa_records() -> list[dict[str, str]]:
    """Load strictly the 15 corpus questions with their expected answers & sources."""
    path = find_test_csv()
    raw = decode_bytes_smart(path.read_bytes()) if path else FALLBACK_CORPUS_CSV
    normalized_csv = _normalize_csv_lines(raw)

    records: list[dict[str, str]] = []
    reader = csv.DictReader(normalized_csv.splitlines())
    for idx, row in enumerate(reader, start=1):
        if len(records) >= 15:
            break
        norm = {
            str(k or "").strip().lower(): str(v or "").strip() for k, v in row.items()
        }
        question = (
            norm.get("question")
            or norm.get("questions")
            or norm.get("requete")
            or norm.get("query")
        )
        if not question:
            continue
        source = norm.get("source_attendue", "").strip()
        q_type = norm.get("type", "").strip().lower()
        field_name = (
            source if source else ("Hors sujet" if q_type == "hors_sujet" else "Autres")
        )
        expected_answer = norm.get("reponse_attendue", "").strip() or (
            "Information non disponible dans les documents fournis."
            if q_type == "hors_sujet"
            else "Non précisée dans le CSV."
        )
        records.append(
            {
                "id": norm.get("question_id", f"Q{idx:02d}"),
                "question": question,
                "expected_answer": expected_answer,
                "source": field_name,
                "type": norm.get("type", "standard") or "standard",
            }
        )

    if records:
        return records

    fallback_records: list[dict[str, str]] = []
    for idx, row in enumerate(
        csv.DictReader(FALLBACK_CORPUS_CSV.splitlines()), start=1
    ):
        q_type = (row.get("type") or "").strip().lower()
        fallback_records.append(
            {
                "id": (row.get("question_id") or f"Q{idx:02d}").strip(),
                "question": (row.get("question") or "").strip(),
                "expected_answer": (row.get("reponse_attendue") or "").strip()
                or "Information non disponible dans les documents fournis.",
                "source": (row.get("source_attendue") or "").strip() or "Hors sujet",
                "type": q_type or "standard",
            }
        )
    return fallback_records


def load_corpus_questions() -> dict[str, list[str]]:
    """Group strictly the 15 corpus questions into their 10 fields."""
    grouped: dict[str, list[str]] = {}
    for rec in load_corpus_qa_records():
        grouped.setdefault(rec["source"], []).append(rec["question"])
    return dict(sorted(grouped.items()))


@contextmanager
def selected_model(model_name: str):
    old_model = getattr(llm, "MODEL_NAME", None)
    llm.MODEL_NAME = model_name
    try:
        yield
    finally:
        if old_model is not None:
            llm.MODEL_NAME = old_model


def safe_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (str, int, float)):
        return str(value)
    return json.dumps(value, ensure_ascii=False, default=str)


def extract_answer(result: dict[str, Any]) -> str:
    return safe_text(
        result.get("answer") or result.get("response") or "Aucune réponse retournée."
    )


def call_llm_only(question: str, model_name: str) -> str:
    prompt = f"""Tu es un assistant universitaire.
Réponds clairement et directement à la question suivante.
Tu ne disposes pas du corpus documentaire de l'université.
N'invente pas de règles, dates ou procédures propres à l'établissement.
Si une information spécifique à l'université est inconnue, précise qu'elle doit être vérifiée dans les documents officiels.

Question : {question}

Réponse :"""
    with selected_model(model_name):
        result = llm.generate_answer(prompt, temperature=0.1)
    if isinstance(result, dict):
        return str(result.get("response") or result.get("answer") or result)
    return str(result)


def call_rag(question: str, model_name: str) -> dict[str, Any]:
    with selected_model(model_name):
        result = rag.generate_rag_answer(question)
    return result if isinstance(result, dict) else {"answer": str(result)}


def answer_question(question: str, mode: str, model_name: str) -> dict[str, Any]:
    output: dict[str, Any] = {"mode": mode, "model": model_name}
    if mode == "LLM seul":
        output["llm_answer"] = call_llm_only(question, model_name)
    elif mode == "LLM + RAG":
        output["rag_result"] = call_rag(question, model_name)
    else:
        output["llm_answer"] = call_llm_only(question, model_name)
        output["rag_result"] = call_rag(question, model_name)
    return output


def render_retrieval(result: dict[str, Any], key_prefix: str = "retrieval") -> None:
    retrieved = result.get("retrieved") or []
    sources = result.get("sources") or []
    best_distance = result.get("best_distance")
    warnings = result.get("warnings") or []
    refused = bool(result.get("refused", False))

    st.markdown("#### Détails de la recherche documentaire")
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Passages récupérés", len(retrieved) if isinstance(retrieved, list) else 0
    )
    c2.metric("Sources", len(sources) if isinstance(sources, list) else 0)
    c3.metric(
        "Meilleure distance",
        (
            f"{float(best_distance):.4f}"
            if isinstance(best_distance, (int, float))
            else "N/D"
        ),
    )

    if refused:
        st.warning(
            safe_text(result.get("refusal_reason"))
            or "Le système a refusé de répondre car les informations disponibles sont insuffisantes."
        )
    elif result.get("citation_fallback"):
        st.info("La validation des références a utilisé le mécanisme de secours.")

    if warnings:
        for warning in warnings if isinstance(warnings, list) else [warnings]:
            st.warning(safe_text(warning))

    if isinstance(retrieved, list) and retrieved:
        for i, item in enumerate(retrieved, start=1):
            if isinstance(item, dict):
                meta = (
                    item.get("metadata")
                    if isinstance(item.get("metadata"), dict)
                    else {}
                )
                filename = (
                    item.get("source")
                    or item.get("file")
                    or item.get("filename")
                    or item.get("document")
                    or meta.get("source", "Source non précisée")
                )
                section = (
                    item.get("section")
                    or item.get("heading")
                    or meta.get("section", "")
                )
                distance = (
                    item.get("distance")
                    if item.get("distance") is not None
                    else item.get("score")
                )
                content = (
                    item.get("text")
                    or item.get("content")
                    or item.get("page_content")
                    or item.get("document_text")
                    or ""
                )
                metadata = meta
            else:
                filename, section, distance, content, metadata = (
                    "Passage récupéré",
                    "",
                    None,
                    safe_text(item),
                    {},
                )

            dist_label = (
                f" · distance {float(distance):.4f}"
                if isinstance(distance, (int, float))
                else ""
            )
            with st.expander(
                f"Passage {i} · {safe_text(filename)}{dist_label}", expanded=(i == 1)
            ):
                if section:
                    st.caption(f"Section : {safe_text(section)}")
                if isinstance(distance, (int, float)):
                    st.caption(f"Distance ChromaDB : {float(distance):.6f}")
                st.write(
                    safe_text(content)
                    or "Le texte du passage n'est pas disponible dans les données retournées."
                )
                if metadata:
                    with st.popover(
                        "Métadonnées du passage", key=f"{key_prefix}_meta_{i}"
                    ):
                        st.json(metadata)

    elif sources:
        st.markdown("### Sources utilisées")

        for i, source in enumerate(sources, start=1):
            if isinstance(source, dict):
                with st.expander(
                    f"Source {source.get('source_id', i)} — "
                    f"{source.get('fichier') or source.get('titre') or 'Document'}",
                    expanded=True,
                ):
                    st.write("**Document :**", source.get("fichier", ""))
                    st.write("**Section :**", source.get("section", ""))
                    st.write("**Date :**", source.get("date", "N/D"))
                    st.write("**Version :**", source.get("version", "N/D"))
                    st.write(
                        "**Distance :**",
                        (
                            f"{source['distance']:.6f}"
                            if isinstance(source.get("distance"), (int, float))
                            else "N/D"
                        ),
                    )

                    st.markdown("**Extrait du passage :**")
                    st.write(source.get("page_content") or "Aucun extrait disponible.")
            else:
                st.write(safe_text(source))

    else:
        st.caption(
            "Aucun détail de passage n'a été retourné par le pipeline pour cette réponse."
        )


def render_answer(question: str, output: dict[str, Any], idx: int = 0) -> None:
    mode = output.get("mode", "LLM + RAG")
    model = output.get("model", "Modèle non précisé")
    st.caption(f"{mode} · {model}")

    if mode == "LLM seul":
        st.markdown(output.get("llm_answer", "Aucune réponse."))
        st.info(
            "Réponse générée sans recherche dans le corpus. Elle n'est donc pas vérifiée par les documents universitaires."
        )
    elif mode == "LLM + RAG":
        result = output.get("rag_result", {})
        st.markdown(extract_answer(result))
        render_retrieval(result, f"single_{idx}")
    else:
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("##### LLM seul")
            st.markdown(output.get("llm_answer", "Aucune réponse."))
            st.caption("Sans accès au corpus.")
        with right:
            st.markdown("##### LLM + RAG")
            result = output.get("rag_result", {})
            st.markdown(extract_answer(result))
            st.caption("Avec recherche dans les documents.")
        with st.expander(
            "Voir les distances, passages et sources du RAG", expanded=True
        ):
            render_retrieval(output.get("rag_result", {}), f"cmp_{idx}")


# ---------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------
st.session_state.setdefault("active_nav", "Accueil")
st.session_state.setdefault("history", [])
st.session_state.setdefault("pending_question", "")
st.session_state.setdefault("active_field", None)
st.session_state.setdefault("selected_mode", "LLM + RAG")
st.session_state.setdefault("selected_model_label", "Qwen 2.5 · 3B")


# ---------------------------------------------------------------------
# Top bar (strictly: Accueil, Fields, General questions, Read more about us)
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="topbar-wrap">
        <div class="brand">
            <span class="brand-dot-blue"></span><span class="brand-dot-pink"></span>
            Université X
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

nav_cols = st.columns(4, gap="small")
for i, label in enumerate(NAV_ITEMS):
    is_active = st.session_state.active_nav == label
    with nav_cols[i]:
        if st.button(
            label,
            key=f"top_nav_{label}",
            use_container_width=True,
            type="primary" if is_active else "secondary",
        ):
            st.session_state.active_nav = label
            st.rerun()

page = st.session_state.active_nav
model_name = MODEL_OPTIONS[st.session_state.selected_model_label]
mode = st.session_state.selected_mode
qa_records = load_corpus_qa_records()
fields_catalog = load_corpus_questions()
all_corpus_questions = [rec["question"] for rec in qa_records]


# ---------------------------------------------------------------------
# Page 1: Accueil (Assistant Chat)
# ---------------------------------------------------------------------
if page == "Accueil":
    st.markdown(
        """
        <div class="hero">
            <span class="eyebrow">Votre espace universitaire</span>
            <h1>Comment puis-je vous aider ?</h1>
            <p>Posez vos questions sur les démarches, les études et les services universitaires.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="soft-panel">
            <strong>Mode :</strong> {html.escape(mode)} &nbsp;·&nbsp;
            <strong>Modèle :</strong> {html.escape(st.session_state.selected_model_label)} &nbsp;·&nbsp;
            <strong>Corpus :</strong> {"Recherche documentaire active" if mode != "LLM seul" else "Sans recherche documentaire"}
        </div>
        """,
        unsafe_allow_html=True,
    )

    active_field = st.session_state.active_field
    if active_field and active_field in fields_catalog:
        head_l, head_r = st.columns([5, 1])
        with head_l:
            st.markdown(
                f'<span class="field-pill">Field : {html.escape(active_field)}</span>',
                unsafe_allow_html=True,
            )
        with head_r:
            if st.button("Effacer", key="clear_active_field", use_container_width=True):
                st.session_state.active_field = None
                st.rerun()

        field_questions = fields_catalog[active_field]
        q_cols = st.columns(2)
        for idx, q in enumerate(field_questions):
            with q_cols[idx % 2]:
                if st.button(
                    q, key=f"field_q_{active_field}_{idx}", use_container_width=True
                ):
                    st.session_state.pending_question = q
                    st.rerun()

    for idx, item in enumerate(st.session_state.history):
        with st.chat_message("user"):
            st.write(item["question"])
        with st.chat_message("assistant"):
            render_answer(item["question"], item["output"], idx=idx)

    if not st.session_state.history and not active_field:
        st.caption(f"Questions du corpus ({len(all_corpus_questions)} questions)")
        s_cols = st.columns(2)
        for idx, suggestion in enumerate(all_corpus_questions):
            with s_cols[idx % 2]:
                if st.button(
                    suggestion, key=f"suggestion_{idx}", use_container_width=True
                ):
                    st.session_state.pending_question = suggestion
                    st.rerun()

    pending = st.session_state.pending_question.strip()
    if pending:
        st.session_state.pending_question = ""
        with st.spinner("Préparation de la réponse…"):
            try:
                output = answer_question(pending, mode, model_name)
                st.session_state.history.append({"question": pending, "output": output})
                st.rerun()
            except Exception as exc:
                st.error(f"Une erreur est survenue pendant la génération : {exc}")

    if st.session_state.history:
        if st.button("Effacer la conversation", key="clear_chat"):
            st.session_state.history = []
            st.rerun()


# ---------------------------------------------------------------------
# Page 2: Fields (10 fields, strictly from the 15 corpus questions)
# ---------------------------------------------------------------------
elif page == "Fields":
    st.markdown(
        '<span class="eyebrow">Domaines du corpus</span>', unsafe_allow_html=True
    )
    st.markdown("### Fields")
    st.caption(
        f"{len(fields_catalog)} fields · {len(all_corpus_questions)} questions du corpus."
    )

    field_names = list(fields_catalog.keys())
    cols = st.columns(2, gap="medium")
    for idx, field_name in enumerate(field_names):
        questions = fields_catalog[field_name]
        with cols[idx % 2]:
            with st.container(border=True):
                st.markdown(f"**{field_name}**")
                st.caption(f"{len(questions)} question(s)")
                for q in questions:
                    st.markdown(f"- {q}")
                if st.button(
                    "Charger dans Accueil",
                    key=f"open_field_{idx}",
                    use_container_width=True,
                    type="primary",
                ):
                    st.session_state.active_field = field_name
                    st.session_state.active_nav = "Accueil"
                    st.rerun()


# ---------------------------------------------------------------------
# Page 3: General questions (All 15 corpus Q&As visible at once)
# ---------------------------------------------------------------------
elif page == "General questions":
    st.markdown(
        '<span class="eyebrow">Référentiel du corpus</span>', unsafe_allow_html=True
    )
    st.markdown("### General questions")
    st.caption(
        "Les 15 questions du corpus et leurs réponses attendues sont affichées intégralement."
    )

    search_qa = st.text_input(
        "Filtrer les questions ou réponses attendues",
        placeholder="Ex. bourse, Wi-Fi, rattrapage, fusées…",
    ).strip()

    for rec in qa_records:
        haystack = f"{rec['id']} {rec['question']} {rec['expected_answer']} {rec['source']} {rec['type']}"
        if search_qa and search_qa.lower() not in haystack.lower():
            continue

        match_count = (
            len(re.findall(re.escape(search_qa), haystack, flags=re.IGNORECASE))
            if search_qa
            else 0
        )
        badge = (
            f"{rec['source']} · {rec['type']}"
            if not search_qa
            else f"{rec['source']} · {match_count} corr."
        )

        with st.container(border=True):
            st.markdown(
                f"""
                <div class="doc-header">
                    <strong>{html.escape(rec['id'])} — {html.escape(rec['question'])}</strong>
                    <span class="doc-badge">{html.escape(badge)}</span>
                </div>
                <div class="qa-answer-box">
                    <strong>Réponse attendue :</strong> {html.escape(rec['expected_answer'])}
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(
                "Tester cette question dans Accueil",
                key=f"qa_test_{rec['id']}",
                type="primary",
            ):
                st.session_state.pending_question = rec["question"]
                st.session_state.active_nav = "Accueil"
                st.rerun()


# ---------------------------------------------------------------------
# Page 4: Read more about us (All documents readable at once)
# ---------------------------------------------------------------------
elif page == "Read more about us":
    st.markdown(
        '<span class="eyebrow">Sources originales</span>', unsafe_allow_html=True
    )
    st.markdown("### Read more about us")
    st.caption("Tous les documents du corpus sont affichés intégralement ci-dessous.")

    docs = corpus_documents()
    if not docs:
        st.warning(f"Aucun fichier Markdown trouvé dans : {CORPUS_DIR}")
    else:
        search_term = st.text_input(
            "Filtrer / rechercher dans tous les documents",
            placeholder="Ex. inscription, bourse, délai, Wi-Fi…",
        ).strip()

        for doc_path in docs:
            rel_name = doc_path.relative_to(CORPUS_DIR).as_posix()
            text = read_document_utf8(doc_path)

            if (
                search_term
                and search_term.lower() not in text.lower()
                and search_term.lower() not in rel_name.lower()
            ):
                continue

            match_count = (
                len(re.findall(re.escape(search_term), text, flags=re.IGNORECASE))
                if search_term
                else 0
            )
            badge = (
                f"{match_count} occurrence(s)" if search_term else f"{len(text):,} car."
            )

            with st.container(border=True):
                st.markdown(
                    f"""
                    <div class="doc-header">
                        <strong>{html.escape(rel_name)}</strong>
                        <span class="doc-badge">{html.escape(badge)}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if search_term:
                    matching_lines = [
                        f"`L.{i}` {line}"
                        for i, line in enumerate(text.splitlines(), start=1)
                        if search_term.lower() in line.lower()
                    ]
                    if matching_lines:
                        st.markdown("\n".join(matching_lines[:20]))
                    with st.expander("Lire le document complet", expanded=False):
                        st.code(
                            text if text.strip() else "Document vide.",
                            language="markdown",
                        )
                else:
                    st.code(
                        text if text.strip() else "Document vide.", language="markdown"
                    )


# ---------------------------------------------------------------------
# Claude-style Composer Bar (Model + Mode selector + Arrow send)
# ---------------------------------------------------------------------
st.markdown(
    '<div class="composer-dock"><div class="composer-inner">', unsafe_allow_html=True
)
c_opts, c_input, c_send = st.columns([1.65, 7.2, 1.05], vertical_alignment="center")

with c_opts:
    with st.popover("⚙ Modèle & Mode", use_container_width=True):
        st.selectbox(
            "Modèle",
            list(MODEL_OPTIONS.keys()),
            key="selected_model_label",
        )
        st.selectbox(
            "Mode",
            MODE_OPTIONS,
            key="selected_mode",
        )

with c_input:
    composer_text = st.text_input(
        "Question",
        label_visibility="collapsed",
        placeholder="Posez votre question…",
        key="claude_composer_input",
    )

with c_send:
    send_clicked = st.button(
        "➤", key="claude_send_arrow", use_container_width=True, type="primary"
    )

st.markdown(
    f"""
    <div class="composer-meta">
        <span>
            <span class="pill-tag">{html.escape(st.session_state.selected_model_label)}</span>
            <span class="pill-tag pink">{html.escape(st.session_state.selected_mode)}</span>
        </span>
        <span>Entrée ou ➤ pour envoyer</span>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown("</div></div>", unsafe_allow_html=True)

if send_clicked and composer_text.strip():
    st.session_state.pending_question = composer_text.strip()
    st.session_state.active_nav = "Accueil"
    st.rerun()
