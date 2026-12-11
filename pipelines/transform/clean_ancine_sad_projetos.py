# SPDX-License-Identifier: MIT
"""
ANCINE - Consulta de Projetos Audiovisuais (SAD): ficha publica de cada projeto por SALIC.

Fonte bruta: datasets/ancine-sad-projetos/snapshots/<data>/sad_projetos_<AA>.jsonl,
gerada por pipelines/extract/ancine_sad_projetos.py (varredura de numeros SALIC na
pagina publica de detalhe; a busca por nome tem captcha). Ver a docstring do extrator
para os blocos de numeracao varridos.

Saidas:
  ancine_sad_projetos            1 linha por SALIC: titulo, processo, UF, segmento, sinopse,
                                 situacao, datas e mecanismos (texto)
  ancine_sad_projetos_mecanismos 1 linha por SALIC x mecanismo, com valores em R$
Nenhuma classificacao analitica e feita aqui. A unica marca e `sinopse_generica`: texto
padrao do tipo "Projeto de Producao / Chamada: ... / Ano: ..." ou com menos de 40
caracteres, que nao descreve a obra.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CLEANED = ROOT / "pipelines" / "output" / "cleaned"
SNAPS = ROOT / "datasets" / "ancine-sad-projetos" / "snapshots"

CAMPOS = {
    "salic": "salic", "projeto": "titulo", "processo": "processo", "uf": "uf",
    "segmento": "segmento", "gênero": "genero", "formato": "formato", "sinopse": "sinopse",
    "situação": "situacao", "data da situação": "data_situacao",
    "aprovação inicial": "data_aprovacao_inicial", "primeira liberação": "data_primeira_liberacao",
    "última prorrogação": "data_ultima_prorrogacao", "período de captação": "periodo_captacao",
}


def reais(x: str) -> float | None:
    x = (x or "").replace("R$", "").strip()
    if not x:
        return None
    try:
        return float(x.replace(".", "").replace(",", "."))
    except ValueError:
        return None


def data(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s.replace("", None), format="%d/%m/%Y", errors="coerce").dt.date


def main():
    snap = sorted(p for p in SNAPS.iterdir() if p.is_dir())[-1]
    regs = [json.loads(l) for f in sorted(snap.glob("sad_projetos_*.jsonl"))
            for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    linhas, mecs = [], []
    for r in regs:
        o = {novo: (r.get(velho) or "").strip() for velho, novo in CAMPOS.items()}
        o["salic"] = str(r["salic_consultado"])
        o["mecanismos"] = " | ".join(m["mecanismo"] for m in r.get("mecanismos", []))
        o["url"] = r["url"]
        o["coletado_em"] = r["coletado_em"]
        linhas.append(o)
        for m in r.get("mecanismos", []):
            mecs.append({"salic": o["salic"], "mecanismo": m["mecanismo"], "valor_aprovado": reais(m["aprovado"]),
                         "valor_captado": reais(m["captado"]), "saldo": reais(m["saldo"])})
    p = pd.DataFrame(linhas).drop_duplicates("salic").sort_values("salic")
    p["ano_salic"] = 2000 + p.salic.str[:2].astype(int)
    for c in ["data_situacao", "data_aprovacao_inicial", "data_primeira_liberacao", "data_ultima_prorrogacao"]:
        p[c] = data(p[c])
    p["sinopse_generica"] = (p.sinopse.str.contains(r"^Projeto de .{0,60}Chamada\s*:", regex=True)
                             | (p.sinopse.str.len() < 40))
    p["fonte"] = f"ANCINE SAD - Consulta de Projetos Audiovisuais (snapshot {snap.name})"
    m = pd.DataFrame(mecs)
    m["fonte"] = p.fonte.iloc[0]
    CLEANED.mkdir(parents=True, exist_ok=True)
    for nome, df in [("ancine_sad_projetos", p), ("ancine_sad_projetos_mecanismos", m)]:
        df.to_parquet(CLEANED / f"{nome}.parquet", index=False)
        df.to_csv(CLEANED / f"{nome}.csv", index=False, encoding="utf-8")
    assert p.salic.is_unique
    print(f"{len(p)} projetos ({p.ano_salic.min()}-{p.ano_salic.max()}), {len(m)} linhas de mecanismo, "
          f"{int(p.sinopse_generica.sum())} sinopses genericas")


if __name__ == "__main__":
    main()
