# SPDX-License-Identifier: MIT
"""
BRDE/FSA - raca e genero das pessoas indicadas nos projetos inscritos, por edital.

Fonte bruta: planilha "Posicao_20260324.xlsx" enviada pelo BRDE (agente financeiro
do FSA) em resposta a pedido de Lei de Acesso a Informacao. Posicao em 24/03/2026.
Cabecalho de 4 niveis: FUNCAO (DIRETOR/ROTEIRISTA/PRODUTOR) > DIMENSAO (Raca/Genero)
> CATEGORIA (Branca, Parda... / Homem cisgenero...) > STATUS
("Contratados/em contratacao" | "Nao contratados (inclui arquivados, desistentes,
cancelados e em selecao)").

Saidas:
  brde_diversidade_editais_pessoas  (long: edital x funcao x dimensao x categoria x status)
  brde_diversidade_editais          (1 linha por edital: total de inscricoes)
Nenhuma classificacao analitica (cota/sem cota) e feita aqui: so o dado bruto, arrumado.
"""
from __future__ import annotations

import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CLEANED = ROOT / "pipelines" / "output" / "cleaned"
SNAP = ROOT / "datasets" / "brde-fsa-diversidade-editais" / "snapshots" / "2026-11-18"
ARQ = SNAP / "Posicao_20260324.xlsx"


def slug(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().strip()
    return "_".join(s.replace("/", " ").replace("-", " ").split())


def main():
    d = pd.read_excel(ARQ, header=None)
    fun, dim, cat, st = (d.iloc[i].ffill() if i < 3 else d.iloc[i] for i in range(4))
    corpo = d.iloc[4:].copy()
    corpo = corpo[corpo[0].notna() & (corpo[0].astype(str).str.strip() != "Subtotais")]
    linhas, editais = [], []
    for _, r in corpo.iterrows():
        edital = " ".join(str(r[0]).split())
        editais.append({"edital": edital, "inscricoes_total": int(pd.to_numeric(r[1], errors="coerce") or 0)})
        for j in range(2, d.shape[1]):
            s = str(st[j])
            status = ("contratado" if "Contratados/em" in s else
                      "nao_contratado" if "Não contratados" in s else None)
            if status is None:
                continue
            v = pd.to_numeric(r[j], errors="coerce")
            linhas.append({"edital": edital, "funcao": slug(fun[j]), "dimensao": slug(dim[j]),
                           "categoria": slug(cat[j]), "categoria_original": str(cat[j]).strip(),
                           "status": status, "pessoas": int(0 if pd.isna(v) else v)})
    p = pd.DataFrame(linhas)
    e = pd.DataFrame(editais)
    p["fonte"] = "BRDE via LAI - Posicao_20260324.xlsx"
    e["fonte"] = "BRDE via LAI - Posicao_20260324.xlsx"
    CLEANED.mkdir(parents=True, exist_ok=True)
    for nome, df in [("brde_diversidade_editais_pessoas", p), ("brde_diversidade_editais", e)]:
        df.to_parquet(CLEANED / f"{nome}.parquet", index=False)
        df.to_csv(CLEANED / f"{nome}.csv", index=False, encoding="utf-8")
    # checagem: soma da coluna bate com a linha 'Subtotais' da planilha
    sub = d[d[0].astype(str).str.strip() == "Subtotais"].iloc[0]
    assert int(sub[1]) == int(e.inscricoes_total.sum()), "inscricoes nao fecham com Subtotais"
    print(f"{len(e)} editais, {len(p)} linhas, {p.pessoas.sum():,} registros de pessoa-funcao-dimensao")


if __name__ == "__main__":
    main()
