"""Agent Ecoflux : un LLM qui choisit des outils Python pour lire les données."""
import json

import pandas as pd
import requests
import streamlit as st

SYSTEM = (
    "Tu es l'assistant Ecoflux (capture de CO2 par adsorption). Réponds dans la langue de la question, "
    "brièvement. Pour tout chiffre, appelle un outil et n'invente rien. Les données sont SIMULÉES : "
    "précise-le. Tu ne commandes aucun équipement. Pour la sécurité, renvoie à la supervision compétente."
)


def _resume(data):
    g = data.sort_values("elapsed_min").groupby("experiment_id")
    return g.agg(
        adsorbant=("adsorbent", "first"),
        percee_min=("breakthrough_time_min", "first"),
        co2_capte_g=("co2_captured_g_cumulative", "max"),
        recuperation_pct=("recovery_efficiency_pct", "first"),
    )


def liste_experiences(data):
    return _resume(data).round(2).reset_index().to_dict("records")


def detail_experience(data, experiment_id):
    d = data[data["experiment_id"] == experiment_id].sort_values("elapsed_min")
    if d.empty:
        return {"erreur": "expérience introuvable dans les données filtrées"}
    cols = ["elapsed_min", "breakthrough_ratio", "temperature_c",
            "relative_humidity_pct", "pressure_kpa", "flow_l_min"]
    return {"resume": _resume(d).round(2).to_dict("records")[0],
            "derniere_mesure": d.iloc[-1][cols].to_dict()}


def comparer_adsorbants(data):
    return _resume(data).groupby("adsorbant").mean().round(2).to_dict("index")


TOOLS = {
    "liste_experiences": (liste_experiences, "Résumé de TOUTES les expériences (percée, CO2 capté, récupération). "
                          "À utiliser pour les classements, maximums et minimums.", {}),
    "detail_experience": (detail_experience, "Résumé et dernière mesure d'une expérience.",
                          {"experiment_id": {"type": "string", "description": "ex. EXP-001"}}),
    "comparer_adsorbants": (comparer_adsorbants,
                            "Moyennes par adsorbant : percée, CO2 capté, récupération.", {}),
}
SCHEMAS = [{"type": "function", "function": {
    "name": n, "description": desc,
    "parameters": {"type": "object", "properties": p, "required": list(p)}}}
    for n, (_, desc, p) in TOOLS.items()]


def config():
    try:
        return dict(st.secrets["llm"])
    except Exception:
        return None


def ask(cfg, question, data):
    """Boucle agent : le modèle demande des outils, Python les exécute."""
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    used = []
    for _ in range(4):
        r = requests.post(
            cfg["base_url"].rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {cfg['api_key']}"},
            json={"model": cfg["model"], "messages": messages, "tools": SCHEMAS},
            timeout=60,
        )
        r.raise_for_status()
        msg = r.json()["choices"][0]["message"]
        calls = msg.get("tool_calls")
        if not calls:
            return msg.get("content") or "Aucune réponse.", used
        messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
        for c in calls:
            name = c["function"]["name"]
            try:
                args = json.loads(c["function"]["arguments"] or "{}")
                result = TOOLS[name][0](data, **args)
                used.append(name)
            except Exception as exc:
                result = {"erreur": type(exc).__name__}
            messages.append({"role": "tool", "tool_call_id": c["id"],
                             "content": json.dumps(result, ensure_ascii=False, default=str)})
    return "Je n'ai pas pu conclure, reformulez la question.", used


def render_agent(cfg, data: pd.DataFrame):
    st.caption(f"Agent IA actif (modèle {cfg['model']}). Vérifiez les réponses importantes.")
    question = st.text_input("Votre question", "Compare les deux adsorbants.", max_chars=300)
    if st.button("Demander à l'agent", type="primary"):
        try:
            with st.spinner("Analyse en cours..."):
                answer, used = ask(cfg, question, data)
            st.write(answer)
            if used:
                st.caption("Outils utilisés : " + ", ".join(used))
        except Exception as exc:
            st.error(f"Service IA indisponible ({type(exc).__name__}). Réessayez dans une minute.")
