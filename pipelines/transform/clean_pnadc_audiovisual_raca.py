# SPDX-License-Identifier: MIT
"""
IBGE/PNAD Continua trimestral - ocupados no audiovisual por cor/raca, com e sem carteira.

Entrada: snapshots de pipelines/extract/pnadc_audiovisual_raca.py
Saidas (pipelines/output/cleaned):
  pnadc_audiovisual_ocupados   microdado (1 linha por pessoa-trimestre) dos ocupados com
                               atividade principal na CNAE Domiciliar 59000 (cinema, video,
                               TV, som e musica), 60001 (radio) ou 60002 (televisao), com peso
  pnadc_referencia_raca_uf     agregados expandidos da economia inteira por trimestre x UF x
                               cor/raca: populacao, populacao 14+, ocupados e ocupados
                               por posicao na ocupacao
Formalidade segue a definicao do IBGE (informal = empregado ou domestico sem carteira,
empregador ou conta propria sem CNPJ, trabalhador familiar auxiliar).
Estimativa anual = media dos quatro trimestres (soma dos pesos / 4).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CLEANED = ROOT / "pipelines" / "output" / "cleaned"
DS = ROOT / "datasets" / "ibge-pnadc-audiovisual-raca" / "snapshots"

RACA = {"1": "branca", "2": "preta", "3": "amarela", "4": "parda", "5": "indigena", "9": "ignorado"}
SEXO = {"1": "masculino", "2": "feminino"}
ATIV = {"59000": "cinema_video_tv_som_musica", "60001": "radio", "60002": "televisao"}
POS = {1: "empregado_privado_com_carteira", 2: "empregado_privado_sem_carteira",
       3: "domestico_com_carteira", 4: "domestico_sem_carteira",
       5: "empregado_publico_com_carteira", 6: "empregado_publico_sem_carteira",
       7: "militar_ou_estatutario", 8: "empregador", 9: "conta_propria",
       10: "trabalhador_familiar_auxiliar"}
UF = {"11": "RO", "12": "AC", "13": "AM", "14": "RR", "15": "PA", "16": "AP", "17": "TO",
      "21": "MA", "22": "PI", "23": "CE", "24": "RN", "25": "PB", "26": "PE", "27": "AL",
      "28": "SE", "29": "BA", "31": "MG", "32": "ES", "33": "RJ", "35": "SP", "41": "PR",
      "42": "SC", "43": "RS", "50": "MS", "51": "MT", "52": "GO", "53": "DF"}


def main():
    snap = sorted(p for p in DS.iterdir() if p.is_dir())[-1]
    av = pd.concat([pd.read_parquet(f) for f in sorted(snap.glob("pnadc_av_*.parquet"))], ignore_index=True)
    ref = pd.concat([pd.read_parquet(f) for f in sorted(snap.glob("pnadc_ref_*.parquet"))], ignore_index=True)

    o = pd.DataFrame({
        "ano": av["Ano"].astype(int), "trimestre": av["Trimestre"].astype(int),
        "uf": av["UF"].astype(str).str.strip().map(UF), "upa": av["UPA"], "estrato": av["Estrato"],
        "peso": av["V1028"].astype(float),
        "sexo": av["V2007"].astype(str).str.strip().map(SEXO),
        "idade": pd.to_numeric(av["V2009"], errors="coerce"),
        "raca_cor": av["V2010"].astype(str).str.strip().map(RACA),
        "atividade": av["V4013"].map(ATIV),
        "ocupacao_cod": av["V4010"],
        "ocupado": av["VD4002"].astype(str).str.strip() == "1",
    })
    pos = pd.to_numeric(av["VD4009"], errors="coerce")
    o["posicao_ocupacao"] = pos.map(POS)
    o["negocio_com_cnpj"] = av["V4019"].astype(str).str.strip().map({"1": True, "2": False})
    o["contribui_previdencia"] = av["VD4012"].astype(str).str.strip().map({"1": True, "2": False})
    o["rendimento_habitual"] = pd.to_numeric(av["VD4016"], errors="coerce")
    o["com_carteira"] = pos.isin([1, 3, 5])
    informal = pos.isin([2, 4, 6, 10]) | (pos.isin([8, 9]) & (o["negocio_com_cnpj"] != True))
    o["formal_ibge"] = o["ocupado"] & ~informal
    o["arquivo_origem"] = av["arquivo_origem"]
    o = o[o["ocupado"]].drop(columns="ocupado")

    r = ref.copy()
    r["uf"] = r["UF"].astype(str).str.strip().map(UF)
    r["raca_cor"] = r["V2010"].astype(str).str.strip().map(RACA)
    r["ocupado"] = r["VD4002"].astype(str).str.strip() == "1"
    r["posicao_ocupacao"] = pd.to_numeric(r["VD4009"], errors="coerce").map(POS)
    r["ano"], r["trimestre"] = r["Ano"].astype(int), r["Trimestre"].astype(int)
    k = ["ano", "trimestre", "uf", "raca_cor"]
    pop = r.groupby(k).peso.sum().rename("populacao")
    pop14 = r[r.idade14 == True].groupby(k).peso.sum().rename("populacao_14_mais")
    ocup = r[r.ocupado].groupby(k).peso.sum().rename("ocupados")
    porpos = (r[r.ocupado].pivot_table(index=k, columns="posicao_ocupacao", values="peso",
                                       aggfunc="sum", fill_value=0).add_prefix("ocupados_"))
    rf = pd.concat([pop, pop14, ocup, porpos], axis=1).fillna(0).reset_index()

    for df in (o, rf):
        df["fonte"] = "IBGE, PNAD Continua trimestral, microdados"
    for nome, df in [("pnadc_audiovisual_ocupados", o), ("pnadc_referencia_raca_uf", rf)]:
        df.to_parquet(CLEANED / f"{nome}.parquet", index=False)
        df.to_csv(CLEANED / f"{nome}.csv", index=False, encoding="utf-8")
        print(f"[OK] {nome}: {len(df):,} linhas")
    a = o.groupby("ano").agg(n=("peso", "size"), ocupados=("peso", lambda x: x.sum() / 4))
    print(a.round(0).to_string())


if __name__ == "__main__":
    main()
