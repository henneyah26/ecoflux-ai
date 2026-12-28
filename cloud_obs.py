"""Connexion à Huawei Cloud OBS, avec repli sur le fichier local."""
from pathlib import Path
import tempfile

import streamlit as st


@st.cache_data(ttl=300, show_spinner="Lecture des données depuis Huawei OBS...")
def _download(ak: str, sk: str, server: str, bucket: str, key: str) -> str:
    from obs import ObsClient  # paquet : esdk-obs-python

    client = ObsClient(access_key_id=ak, secret_access_key=sk, server=server)
    try:
        target = Path(tempfile.gettempdir()) / "ecoflux_obs_dataset.csv"
        resp = client.getObject(bucket, key, downloadPath=str(target))
        if resp.status >= 300:
            raise RuntimeError(f"{resp.status} {resp.errorCode}")
        return str(target)
    finally:
        client.close()


def get_data_path(local_path: Path) -> tuple[str, bool, str]:
    """Retourne (chemin du CSV, connecté à OBS ?, message)."""
    try:
        cfg = st.secrets["huawei"]
        path = _download(cfg["ak"], cfg["sk"], cfg["obs_server"],
                         cfg["obs_bucket"], cfg.get("obs_key", "dataset.csv"))
        return path, True, "Données lues depuis Huawei OBS."
    except Exception as exc:  # secrets absents, réseau, droits, SDK manquant
        return str(local_path), False, f"Mode local ({type(exc).__name__})."
