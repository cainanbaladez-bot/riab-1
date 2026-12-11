# SPDX-License-Identifier: MIT
"""
RAIS (MTE/PDET) - emprego formal no audiovisual por raca/cor, 2010 em diante.

Entrada: snapshots de pipelines/extract/rais_audiovisual_raca.py
  rais_av_<ano>.parquet     vinculos das subclasses CNAE 59.1x, 59.20, 60.xx, 61.4x
  rais_total_<ano>.parquet  ativos em 31/12 da economia inteira por uf x raca x sexo

Saidas (pipelines/output/cleaned):
  rais_audiovisual_raca        ano x subclasse x uf x raca x sexo x grupo ocupacional x
                               tipo de vinculo x porte x natureza juridica; vinculos ativos
                               em 31/12 e massa de remuneracao de dezembro
  rais_economia_raca_uf_ano    referencia: ativos em 31/12 de toda a economia
Codigos RAIS: raca 1 indigena, 2 branca, 4 preta, 6 amarela, 8 parda, 9 nao identificado,
-1/99 ignorado. Sexo 1 masculino, 2 feminino.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CLEANED = ROOT / "pipelines" / "output" / "cleaned"
DS = ROOT / "datasets" / "br-rais-audiovisual-raca" / "snapshots"

RACA = {"1": "indigena", "2": "branca", "4": "preta", "6": "amarela", "8": "parda",
        "9": "nao_identificado"}
SEXO = {"1": "masculino", "2": "feminino"}
UF = {"11": "RO", "12": "AC", "13": "AM", "14": "RR", "15": "PA", "16": "AP", "17": "TO",
      "21": "MA", "22": "PI", "23": "CE", "24": "RN", "25": "PB", "26": "PE", "27": "AL",
      "28": "SE", "29": "BA", "31": "MG", "32": "ES", "33": "RJ", "35": "SP", "41": "PR",
      "42": "SC", "43": "RS", "50": "MS", "51": "MT", "52": "GO", "53": "DF"}
SEGMENTO = [  # (prefixo da subclasse, segmento, cadeia)
    ("5911102", "Producao publicitaria", "producao"),
    ("5911", "Producao de cinema, video e TV", "producao"),
    ("5912", "Pos-producao", "producao"),
    ("5913", "Distribuicao", "cinema_distribuicao"),
    ("5914", "Exibicao (salas de cinema)", "cinema_exibicao"),
    ("5920", "Gravacao de som e musica", "som"),
    ("6010", "Radio", "radiodifusao"),
    ("6021", "TV aberta", "radiodifusao"),
    ("6022", "Programadoras e TV por assinatura", "tv_assinatura"),
    ("614", "Operadoras de TV por assinatura", "tv_assinatura"),
]


def segmento(sub: pd.Series) -> tuple[pd.Series, pd.Series]:
    seg = pd.Series("Outro", index=sub.index)
    cad = pd.Series("outro", index=sub.index)
    feito = pd.Series(False, index=sub.index)
    for pre, s, c in SEGMENTO:
        m = sub.str.startswith(pre) & ~feito
        seg[m], cad[m], feito = s, c, feito | m
    return seg, cad


def grupo_ocup(cbo: pd.Series) -> pd.Series:
    c = cbo.astype(str).str.replace(r"\D", "", regex=True).str.zfill(6)
    g = pd.Series("Outras ocupacoes", index=c.index)
    regras = [
        (c.str[:1] == "1", "Dirigentes e gerentes"),
        (c.str[:4] == "2621", "Producao e direcao artistica (diretores, produtores)"),
        (c.str[:3].isin(["262", "263", "264"]) & (c.str[:4] != "2621"), "Artistas (atores, musicos, roteiristas, cenografos)"),
        (c.str[:4].isin(["2611", "2612", "2613", "2614", "2615", "2616", "2617"]), "Comunicacao e jornalismo"),
        (c.str[:3] == "374", "Tecnicos de cinema, video, som e cenografia"),
        (c.str[:3].isin(["372", "373"]), "Tecnicos de operacao de radio e TV"),
        (c.str[:1] == "4", "Administrativo"),
        (c.str[:1] == "5", "Servicos, vendas e atendimento"),
        (c.str[:1].isin(["7", "8", "9"]), "Operacao, manutencao e producao industrial"),
        (c.str[:1].isin(["2", "3"]) & ~c.str[:3].isin(["262", "263", "264", "374", "372", "373"]),
         "Outros profissionais e tecnicos"),
    ]
    for m, rot in reversed(regras):
        g[m] = rot
    return g


def tipo_vinculo(tv: pd.Series) -> pd.Series:
    v = pd.to_numeric(tv, errors="coerce")
    return pd.Series(np.select(
        [v.isin([10, 15, 20, 25, 60, 65, 70, 75]), v.isin([30, 31, 35]), v.isin([50, 90, 95, 96, 97]),
         v == 55, v == 40, v == 80],
        ["clt", "estatutario", "temporario_prazo_determinado", "aprendiz", "avulso", "diretor_sem_vinculo"],
        "outro"), index=tv.index)


def porte(t: pd.Series) -> pd.Series:
    v = pd.to_numeric(t, errors="coerce")
    return pd.Series(np.select([v <= 3, v <= 5, v <= 7, v >= 8],
                               ["ate_9", "10_a_49", "50_a_249", "250_ou_mais"], "nd"), index=t.index)


def num(s: pd.Series) -> pd.Series:
    # Ate 2022 o PDET grava "0000001515,59" (virgula decimal); desde 2023 grava "1515.59".
    t = s.astype(str).str.strip()
    br = t.str.contains(",", regex=False)
    t = t.where(~br, t.str.replace(".", "", regex=False).str.replace(",", ".", regex=False))
    return pd.to_numeric(t, errors="coerce")


def code(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lstrip("0").replace({"": "0"})


def main():
    snaps = sorted(p for p in DS.iterdir() if p.is_dir())
    snap = snaps[-1]
    av_out, tot_out = [], []
    for f in sorted(snap.glob("rais_av_*.parquet")):
        ano = int(f.stem[-4:])
        d = pd.read_parquet(f)
        d = d[d["ativo"].astype(str).str.strip() == "1"].copy()
        d["raca_cor"] = code(d["raca"]).map(RACA).fillna("ignorado")
        d["sexo"] = code(d["sexo"]).map(SEXO).fillna("ignorado")
        d["uf"] = d["municipio"].astype(str).str.strip().str[:2].map(UF).fillna("ignorado")
        sub = d["cnae_subclasse"].astype(str).str.zfill(7)
        d["cnae_subclasse"] = sub
        d["segmento"], d["cadeia"] = segmento(sub)
        d["grupo_ocupacional"] = grupo_ocup(d["cbo"])
        d["tipo_vinculo_grupo"] = tipo_vinculo(d["tipo_vinculo"])
        d["porte_estabelecimento"] = porte(d.get("tam_estab", pd.Series(index=d.index, dtype=str)))
        nj = d.get("natureza_juridica", pd.Series("", index=d.index)).astype(str).str.strip()
        d["natureza"] = np.select([nj.str[:1] == "1", nj.str[:1] == "2", nj.str[:1] == "3"],
                                  ["publica", "empresarial", "sem_fins_lucrativos"], "outra")
        rd = num(d["remun_dez"]) if "remun_dez" in d else pd.Series(np.nan, index=d.index)
        d["remun_dez"] = rd.where(rd > 0)
        g = (d.groupby(["cnae_subclasse", "segmento", "cadeia", "uf", "raca_cor", "sexo",
                        "grupo_ocupacional", "tipo_vinculo_grupo", "porte_estabelecimento", "natureza"],
                       dropna=False)
               .agg(vinculos_ativos_31_12=("remun_dez", "size"),
                    vinculos_com_remun_dez=("remun_dez", "count"),
                    massa_remun_dez_nominal=("remun_dez", "sum"))
               .reset_index())
        g.insert(0, "ano", ano)
        av_out.append(g)
        t = pd.read_parquet(snap / f"rais_total_{ano}.parquet")
        t["raca_cor"] = code(t["raca"]).map(RACA).fillna("ignorado")
        t["sexo"] = code(t["sexo"]).map(SEXO).fillna("ignorado")
        t["uf"] = t["uf"].astype(str).str.strip().map(UF).fillna("ignorado")
        t = t.groupby(["uf", "raca_cor", "sexo"]).vinculos_ativos.sum().reset_index()
        t.insert(0, "ano", ano)
        tot_out.append(t.rename(columns={"vinculos_ativos": "vinculos_ativos_31_12"}))
        print(f"{ano}: {int(g.vinculos_ativos_31_12.sum()):,} ativos AV | economia {int(t.vinculos_ativos.sum()):,}")
    av, tot = pd.concat(av_out, ignore_index=True), pd.concat(tot_out, ignore_index=True)
    for df in (av, tot):
        df["fonte"] = "MTE/PDET microdados RAIS vinculos publicos"
    av["massa_remun_dez_nominal"] = av["massa_remun_dez_nominal"].round(2)
    for nome, df in [("rais_audiovisual_raca", av), ("rais_economia_raca_uf_ano", tot)]:
        df.to_parquet(CLEANED / f"{nome}.parquet", index=False)
        df.to_csv(CLEANED / f"{nome}.csv", index=False, encoding="utf-8")
        print(f"[OK] {nome}: {len(df):,} linhas")


if __name__ == "__main__":
    main()
