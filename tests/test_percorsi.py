# SPDX-FileCopyrightText: 2026 CNR-IBE e ARSIAL
# SPDX-License-Identifier: GPL-3.0-or-later
"""Percorsi: 'esterni' e 'analisi' non impostati sono cartelle accanto a 'dati', non accanto a config.json."""
import json

import pytest

from agrometscan.utils import data_io


@pytest.fixture
def config(tmp_path, monkeypatch):
    """config.json in una cartella temporanea, senza variabili d'ambiente: non tocca quello vero."""
    for nome in ("AGROMETSCAN_DATA", "AGROMETSCAN_ANALISI"):
        monkeypatch.delenv(nome, raising=False)
    file = tmp_path / "pacchetto" / "config.json"
    file.parent.mkdir()
    monkeypatch.setattr(data_io, "_CONFIG_FILE", file)
    return file


def test_primo_uso_esterni_e_analisi_accanto_a_dati(config, tmp_path):
    p = data_io.imposta_percorsi(dati=tmp_path / "lavoro" / "nc")
    assert p["dati"] == (tmp_path / "lavoro" / "nc").resolve()
    assert p["esterni"] == p["dati"].parent / "esterni"
    assert p["analisi"] == p["dati"].parent / "analisi"


def test_cambiare_dati_sposta_anche_le_cartelle_non_impostate(config, tmp_path):
    data_io.imposta_percorsi(dati=tmp_path / "uno" / "nc")
    p = data_io.imposta_percorsi(dati=tmp_path / "due" / "nc")
    assert p["analisi"] == (tmp_path / "due").resolve() / "analisi"


def test_i_percorsi_impostati_restano(config, tmp_path):
    data_io.imposta_percorsi(grezzi=tmp_path / "g", analisi=tmp_path / "a")
    p = data_io.imposta_percorsi(dati=tmp_path / "lavoro" / "nc")
    assert p["grezzi"] == (tmp_path / "g").resolve()
    assert p["analisi"] == (tmp_path / "a").resolve()


def test_le_variabili_d_ambiente_non_finiscono_in_config(config, tmp_path, monkeypatch):
    monkeypatch.setenv("AGROMETSCAN_DATA", str(tmp_path / "container"))
    data_io.imposta_percorsi(grezzi=tmp_path / "g")
    assert json.loads(config.read_text())["dati"] is None


def test_controlla_file_dice_cosa_correggere(tmp_path):
    file = tmp_path / "2000.nc"
    with pytest.raises(FileNotFoundError, match="DIR_ERA5"):
        data_io.controlla_file(file, "DIR_ERA5")
    file.touch()
    assert data_io.controlla_file(file, "DIR_ERA5") == file
