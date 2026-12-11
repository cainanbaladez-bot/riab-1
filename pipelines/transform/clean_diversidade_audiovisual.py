from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
CLEANED = ROOT / "pipelines" / "output" / "cleaned"
DATASET_DIR = ROOT / "datasets" / "ancine-diversidade-audiovisual"
SNAPSHOT_DATE = "2026-05-23"
SNAPSHOT = DATASET_DIR / "snapshots" / SNAPSHOT_DATE
SOURCE_TABLE = CLEANED / "diversidade_audiovisual_fontes.csv"

SEXO_ROWS = [
    (2011, "feminino", 45262, 113298),
    (2011, "masculino", 68036, 113298),
    (2012, "feminino", 45555, 113357),
    (2012, "masculino", 67802, 113357),
    (2013, "feminino", 44622, 111881),
    (2013, "masculino", 67259, 111881),
    (2014, "feminino", 40411, 99642),
    (2014, "masculino", 59231, 99642),
    (2015, "feminino", 38739, 95784),
    (2015, "masculino", 57045, 95784),
    (2016, "feminino", 37371, 92550),
    (2016, "masculino", 55179, 92550),
    (2017, "feminino", 37173, 91821),
    (2017, "masculino", 54648, 91821),
    (2018, "feminino", 34341, 85200),
    (2018, "masculino", 50859, 85200),
    (2019, "feminino", 35237, 86719),
    (2019, "masculino", 51482, 86719),
    (2020, "feminino", 31687, 79311),
    (2020, "masculino", 47624, 79311),
    (2021, "feminino", 31958, 77632),
    (2021, "masculino", 45674, 77632),
]

RACA_ROWS = [
    (2011, "amarela", 925, 113298),
    (2011, "branca", 72892, 113298),
    (2011, "indigena", 332, 113298),
    (2011, "parda", 28031, 113298),
    (2011, "preta", 5936, 113298),
    (2012, "amarela", 1003, 113357),
    (2012, "branca", 71678, 113357),
    (2012, "indigena", 222, 113357),
    (2012, "parda", 29075, 113357),
    (2012, "preta", 5832, 113357),
    (2013, "amarela", 1107, 111881),
    (2013, "branca", 69523, 111881),
    (2013, "indigena", 189, 111881),
    (2013, "parda", 29660, 111881),
    (2013, "preta", 5599, 111881),
    (2014, "amarela", 992, 99642),
    (2014, "branca", 60189, 99642),
    (2014, "indigena", 189, 99642),
    (2014, "parda", 27422, 99642),
    (2014, "preta", 4886, 99642),
    (2015, "amarela", 971, 95784),
    (2015, "branca", 56338, 95784),
    (2015, "indigena", 179, 95784),
    (2015, "parda", 26895, 95784),
    (2015, "preta", 4897, 95784),
    (2016, "amarela", 974, 92550),
    (2016, "branca", 53531, 92550),
    (2016, "indigena", 194, 92550),
    (2016, "parda", 26461, 92550),
    (2016, "preta", 4903, 92550),
    (2017, "amarela", 921, 91821),
    (2017, "branca", 52348, 91821),
    (2017, "indigena", 160, 91821),
    (2017, "parda", 25961, 91821),
    (2017, "preta", 4981, 91821),
    (2018, "amarela", 793, 85200),
    (2018, "branca", 48173, 85200),
    (2018, "indigena", 121, 85200),
    (2018, "parda", 24284, 85200),
    (2018, "preta", 4838, 85200),
    (2019, "amarela", 747, 86719),
    (2019, "branca", 45369, 86719),
    (2019, "indigena", 124, 86719),
    (2019, "parda", 26191, 86719),
    (2019, "preta", 5187, 86719),
    (2020, "amarela", 718, 79311),
    (2020, "branca", 41841, 79311),
    (2020, "indigena", 108, 79311),
    (2020, "parda", 23538, 79311),
    (2020, "preta", 4688, 79311),
    (2021, "amarela", 715, 77632),
    (2021, "branca", 40948, 77632),
    (2021, "indigena", 118, 77632),
    (2021, "parda", 22358, 77632),
    (2021, "preta", 4712, 77632),
]


def build_sexo_table() -> pd.DataFrame:
    rows = []
    for ano, sexo, empregos, total in SEXO_ROWS:
        rows.append(
            {
                "ano": ano,
                "sexo": sexo,
                "empregos_formais_ativos_31_12": empregos,
                "total_ano": total,
            }
        )
    return pd.DataFrame(rows)


def build_raca_table() -> pd.DataFrame:
    rows = []
    declared_by_year: dict[int, int] = {}
    total_by_year: dict[int, int] = {}
    for ano, raca_cor, empregos, total in RACA_ROWS:
        rows.append(
            {
                "ano": ano,
                "raca_cor": raca_cor,
                "empregos_formais_ativos_31_12": empregos,
                "total_ano": total,
            }
        )
        declared_by_year[ano] = declared_by_year.get(ano, 0) + empregos
        total_by_year[ano] = total
    # Reside na fonte ANCINE como diferenca entre o total do setor e a soma das
    # categorias declaradas (estudo nao publica a linha "nao declarada"
    # explicitamente, mas o total inclui esses vinculos).
    for ano, total in total_by_year.items():
        residuo = total - declared_by_year[ano]
        if residuo <= 0:
            continue
        rows.append(
            {
                "ano": ano,
                "raca_cor": "nao_declarada",
                "empregos_formais_ativos_31_12": residuo,
                "total_ano": total,
            }
        )
    df = pd.DataFrame(rows)
    validate_raca_totals(df)
    return df.sort_values(["ano", "raca_cor"]).reset_index(drop=True)


def validate_raca_totals(df: pd.DataFrame) -> None:
    grouped = df.groupby("ano").agg(
        emp_sum=("empregos_formais_ativos_31_12", "sum"),
        total=("total_ano", "first"),
    )
    diff = (grouped["emp_sum"] - grouped["total"]).abs()
    if diff.max() > 0:
        raise ValueError(
            f"Soma das categorias de raca diverge do total_ano: {diff[diff > 0].to_dict()}"
        )


def validate_sexo_totals(df: pd.DataFrame) -> None:
    grouped = df.groupby("ano").agg(
        emp_sum=("empregos_formais_ativos_31_12", "sum"),
        total=("total_ano", "first"),
    )
    diff = (grouped["emp_sum"] - grouped["total"]).abs()
    if diff.max() > 0:
        raise ValueError(
            f"Soma das categorias de sexo diverge do total_ano: {diff[diff > 0].to_dict()}"
        )


# Tabela 27 do estudo ANCINE Genero e Raca 2011-2021 (p. 120): participacao por raca
# nas funcoes de direcao principal e roteiro principal dos projetos inscritos,
# selecionados e contratados nas chamadas publicas do FSA, 2018 a 2022
# (12 chamadas, 3.799 projetos inscritos; dados de 2022 ate julho). Percentuais
# publicados, transcritos verbatim.
FSA_RACA_FUNCAO = {
    "direcao_principal": {
        "branca": (83.0, 85.7, 87.0), "parda": (9.2, 7.9, 6.4), "preta": (4.6, 3.8, 5.0),
        "amarela": (1.0, 1.0, 0.7), "indigena": (0.3, 0.1, 0.0),
        "sem_informacao": (1.9, 1.5, 0.9)},
    "roteiro_principal": {
        "branca": (83.7, 86.3, 89.3), "parda": (8.9, 7.9, 6.4), "preta": (3.8, 2.2, 2.3),
        "amarela": (0.9, 0.9, 0.6), "indigena": (0.5, 0.4, 0.1),
        "sem_informacao": (2.1, 2.3, 1.2)},
}


def build_fsa_raca_funcao() -> pd.DataFrame:
    rows = []
    for funcao, cats in FSA_RACA_FUNCAO.items():
        for raca, vals in cats.items():
            for etapa, v in zip(("inscritos", "selecionados", "contratados"), vals):
                rows.append({"periodo": "2018-2022", "funcao": funcao, "raca_cor": raca,
                             "etapa": etapa, "percentual": v,
                             "fonte": "ANCINE/OCA, Genero e Raca no Setor Audiovisual 2011-2021, Tabela 27"})
    return pd.DataFrame(rows)


# Informe ANCINE/SAM "Diversidade de Genero e Raca nos Longas-metragens Brasileiros
# Lancados em Salas de Exibicao 2016" (snapshot informe_diversidade_2016.pdf).
# Tabelas 6, 7 e 8 (numero de filmes por raca e genero da funcao, 142 longas; 141 na
# producao executiva) e Graficos 21-22 (direcao e roteiro, obras incentivadas com
# recursos federais x nao incentivadas, percentuais). Raca atribuida pela ANCINE por
# heteroidentificacao conservadora (na duvida, a opcao mais escura).
LONGAS_2016 = [
    # funcao, raca, homens, mulheres, genero_misto, total
    ("direcao", "pessoas_brancas", 107, 28, 3, 138),
    ("direcao", "pessoas_negras", 3, 0, 0, 3),
    ("direcao", "sem_informacao", 1, 0, 0, 1),
    ("roteiro", "pessoas_brancas", 85, 23, 24, 132),
    ("roteiro", "pessoas_negras", 3, 0, 0, 3),
    ("roteiro", "equipe_raca_mista", 5, 0, 0, 5),
    ("roteiro", "sem_informacao", 2, 0, 0, 2),
    ("producao_executiva", "pessoas_brancas", 37, 52, 37, 126),
    ("producao_executiva", "pessoas_negras", 3, 0, 0, 3),
    ("producao_executiva", "equipe_raca_mista", 0, 2, 4, 6),
    ("producao_executiva", "sem_informacao", 4, 2, 0, 6),
]
INCENTIVADAS_2016 = [
    # funcao, incentivo, brancas %, negras %, sem informacao %
    ("direcao", "obras_incentivadas", 100.0, 0.0, 0.0),
    ("direcao", "obras_nao_incentivadas", 93.8, 4.69, 1.6),
    ("roteiro", "obras_incentivadas", 98.1, 1.9, 0.0),
    ("roteiro", "obras_nao_incentivadas", 93.2, 4.1, 2.7),
]


def build_longas_2016() -> pd.DataFrame:
    rows = [{"ano": 2016, "funcao": f, "raca": r, "filmes_homens": h, "filmes_mulheres": m,
             "filmes_genero_misto": g, "filmes_total": t,
             "fonte": "ANCINE/SAM, Informe Diversidade 2016, Tabelas 6-8"}
            for f, r, h, m, g, t in LONGAS_2016]
    return pd.DataFrame(rows)


def build_incentivadas_2016() -> pd.DataFrame:
    rows = []
    for f, inc, b, n, si in INCENTIVADAS_2016:
        for raca, v in (("pessoas_brancas", b), ("pessoas_negras", n), ("sem_informacao", si)):
            rows.append({"ano": 2016, "funcao": f, "incentivo": inc, "raca": raca, "percentual": v,
                         "fonte": "ANCINE/SAM, Informe Diversidade 2016, Graficos 21-22"})
    return pd.DataFrame(rows)


def write_table(df: pd.DataFrame, table_name: str) -> None:
    CLEANED.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEANED / f"{table_name}.csv", index=False, encoding="utf-8")
    df.to_parquet(CLEANED / f"{table_name}.parquet", index=False)
    df.to_csv(SNAPSHOT / f"{table_name}.csv", index=False, encoding="utf-8")
    print(f"[OK] {table_name}: {len(df):,} linhas")


def update_source_table() -> None:
    if not SOURCE_TABLE.exists():
        return
    df = pd.read_csv(SOURCE_TABLE)
    df["status_extracao"] = "extracao_factual_publicada_parcial"
    df["observacao_metodologica"] = (
        "Inventario oficial das fontes. As tabelas factuais "
        "diversidade_audiovisual_emprego_sexo_ano e "
        "diversidade_audiovisual_emprego_raca_ano sao geradas por "
        "pipelines/transform/clean_diversidade_audiovisual.py a partir das "
        "Tabelas 1 e 2 do estudo ANCINE 2011-2021. O estudo completo menciona "
        "planilha anexa para detalhamentos adicionais, nao inventariada neste "
        "snapshot."
    )
    df.to_csv(SOURCE_TABLE, index=False, encoding="utf-8")
    df.to_parquet(SOURCE_TABLE.with_suffix(".parquet"), index=False)


def main() -> int:
    sexo = build_sexo_table()
    validate_sexo_totals(sexo)
    raca = build_raca_table()
    write_table(sexo, "diversidade_audiovisual_emprego_sexo_ano")
    write_table(raca, "diversidade_audiovisual_emprego_raca_ano")
    write_table(build_fsa_raca_funcao(), "diversidade_audiovisual_fsa_raca_funcao")
    write_table(build_longas_2016(), "diversidade_longas_lancados_2016")
    write_table(build_incentivadas_2016(), "diversidade_longas_2016_incentivo")
    update_source_table()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
