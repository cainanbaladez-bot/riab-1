# SPDX-License-Identifier: MIT
"""
Extrai dos microdados RAIS (MTE/PDET, vinculos publicos) os vinculos do setor
audiovisual com raca/cor, e o total da economia por UF x raca x sexo como
referencia.

Saida (snapshot bruto do dataset br-rais-audiovisual-raca):
  datasets/br-rais-audiovisual-raca/snapshots/<data>/rais_av_<ano>.parquet
      1 linha por vinculo (ativo ou nao em 31/12) das subclasses CNAE 59.1x,
      59.20, 60.xx e 61.4x. Colunas padronizadas (texto bruto da RAIS).
  datasets/br-rais-audiovisual-raca/snapshots/<data>/rais_total_<ano>.parquet
      contagem de vinculos ATIVOS em 31/12 de TODA a economia por uf x raca x sexo.

Layout do FTP muda em 2018: ate 2017 um 7z por UF; de 2018 em diante um 7z por
regiao (e RAIS_VINC_PUB_NI a partir de 2022). Os nomes de coluna tambem mudam,
casamos por regra sobre o nome normalizado.

Uso: python pipelines/extract/rais_audiovisual_raca.py 2010 2011 ... [--snap 2026-11-18]
Disco: baixa, descompacta, filtra e apaga um arquivo por vez.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FTP = "ftp://ftp.mtps.gov.br/pdet/microdados/RAIS"
SEVEN = [Path(r"C:\Program Files\7-Zip\7z.exe"),
         Path(r"C:\Program Files\NVIDIA Corporation\NVIDIA App\7z.exe")]
UFS = ["AC", "AL", "AM", "AP", "BA", "CE", "DF", "ES", "GO", "MA", "MG", "MS", "MT", "PA",
       "PB", "PE", "PI", "PR", "RJ", "RN", "RO", "RR", "RS", "SC", "SE", "SP", "TO"]
REGIOES = ["NORTE", "CENTRO_OESTE", "NORDESTE", "MG_ES_RJ", "SP", "SUL", "NI"]
# 59.11-59.14 cinema/video/TV, 59.20 som, 60.xx radio/TV, 61.4x operadoras TV assinatura
PREFIXOS = ("591", "592", "601", "602", "614")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower())


REGRAS = [
    ("cnae_subclasse", lambda n: "cnae20subclasse" in n or n == "subclasse"),
    ("cbo", lambda n: n.startswith("cbo")),
    ("ativo", lambda n: "vinculoativo3112" in n),
    ("municipio", lambda n: n in ("municipio", "municipiocodigo", "municipiotrab") and True),
    ("sexo", lambda n: n.startswith("sexo")),
    ("raca", lambda n: n.startswith("racacor")),
    ("escolaridade", lambda n: "escolaridadeapos2005" in n),
    ("remun_media", lambda n: ("vlremunmedianom" in n or "vlremmedianom" in n)),
    ("remun_dez", lambda n: ("vlremundezembronom" in n or "vlremdezembronom" in n)),
    ("idade", lambda n: n == "idade"),
    ("tipo_vinculo", lambda n: n.startswith("tipovinculo")),
    ("tam_estab", lambda n: "tamanhoestabelecimento" in n or "tamestab" in n),
    ("natureza_juridica", lambda n: n.startswith("naturezajuridica")),
    ("tempo_emprego", lambda n: n == "tempoemprego"),
    ("horas_contr", lambda n: n.startswith("qtdhoracontr")),
]


def seven() -> Path:
    for p in SEVEN:
        if p.exists():
            return p
    sys.exit("7z.exe nao encontrado")


def listar(ano: int) -> list[str]:
    r = subprocess.run(["curl", "-s", "--list-only", f"{FTP}/{ano}/"], capture_output=True,
                       text=True, timeout=120)
    nomes = [x.strip() for x in r.stdout.splitlines() if x.strip().lower().endswith(".7z")]
    alvo = []
    for n in nomes:
        up = n.upper()
        if up.startswith("RAIS_VINC_PUB_") or re.fullmatch(r"[A-Z]{2}\d{4}\.7Z", up):
            alvo.append(n)
    return sorted(alvo)


def baixar(ano: int, arq: str, tmp: Path) -> Path:
    dest = tmp / f"{ano}_{arq}"
    for tentativa in range(4):
        r = subprocess.run(["curl", "-s", "-S", "--retry", "5", "-C", "-", "-o", str(dest),
                            f"{FTP}/{ano}/{arq}"], timeout=7200)
        if r.returncode in (0, 33) and dest.exists() and dest.stat().st_size > 10_000:
            return dest
        print(f"    retry download {arq} ({r.returncode})", flush=True)
    raise RuntimeError(f"download falhou {ano} {arq}")


def processar_txt(caminho: Path, ano: int):
    with open(caminho, "r", encoding="latin-1", errors="replace") as f:
        head = f.readline()
    sep = ";" if head.count(";") > head.count(",") else ","
    cols = [c.strip().strip('"') for c in head.rstrip("\n\r").split(sep)]
    ren, usar = {}, []
    for c in cols:
        n = norm(c)
        for alvo, teste in REGRAS:
            if alvo in ren.values():
                continue
            if teste(n):
                ren[c] = alvo
                usar.append(c)
                break
    falt = {v for v in ("cnae_subclasse", "ativo", "raca", "sexo", "municipio") if v not in ren.values()}
    if falt:
        raise RuntimeError(f"colunas ausentes {falt} em {caminho.name}: {cols}")
    av, tot = [], []
    for ch in pd.read_csv(caminho, sep=sep, encoding="latin-1", usecols=usar, dtype=str,
                          chunksize=1_000_000, on_bad_lines="skip", low_memory=False):
        ch = ch.rename(columns=ren)
        sub = ch["cnae_subclasse"].astype(str).str.replace(r"\D", "", regex=True).str.zfill(7)
        ch["cnae_subclasse"] = sub
        av.append(ch[sub.str.startswith(PREFIXOS)].copy())
        at = ch[ch["ativo"].astype(str).str.strip() == "1"]
        g = (at.assign(uf=at["municipio"].astype(str).str[:2])
               .groupby(["uf", "raca", "sexo"], dropna=False).size().rename("vinculos_ativos")
               .reset_index())
        tot.append(g)
    av = pd.concat(av, ignore_index=True) if av else pd.DataFrame()
    tot = pd.concat(tot, ignore_index=True)
    return av, tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("anos", nargs="+", type=int)
    ap.add_argument("--snap", default="2026-11-18")
    a = ap.parse_args()
    out = ROOT / "datasets" / "br-rais-audiovisual-raca" / "snapshots" / a.snap
    tmp = ROOT / "analysis" / "_tmp_rais_raca"
    out.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    exe = seven()
    for ano in a.anos:
        f_av, f_tot = out / f"rais_av_{ano}.parquet", out / f"rais_total_{ano}.parquet"
        if f_av.exists() and f_tot.exists():
            print(f"{ano}: ja existe", flush=True)
            continue
        arqs = listar(ano)
        print(f"{ano}: {len(arqs)} arquivos", flush=True)
        av_all, tot_all = [], []
        for arq in arqs:
            parc = tmp / f"{ano}_{arq}.done.parquet"
            parc_t = tmp / f"{ano}_{arq}.tot.parquet"
            if parc.exists() and parc_t.exists():
                av_all.append(pd.read_parquet(parc)); tot_all.append(pd.read_parquet(parc_t))
                continue
            z = baixar(ano, arq, tmp)
            dest = tmp / f"x_{ano}_{arq}"
            shutil.rmtree(dest, ignore_errors=True)
            dest.mkdir()
            try:
                subprocess.run([str(exe), "x", "-y", f"-o{dest}", str(z)], check=True,
                               capture_output=True)
                for txt in dest.rglob("*"):
                    if txt.is_file() and txt.stat().st_size > 1_000_000:
                        av, tot = processar_txt(txt, ano)
                        av["arquivo_origem"] = arq
                        av.to_parquet(parc, index=False); tot.to_parquet(parc_t, index=False)
                        av_all.append(av); tot_all.append(tot)
                        print(f"  {arq}: {len(av):,} vinc. AV | {int(tot.vinculos_ativos.sum()):,} ativos economia",
                              flush=True)
            finally:
                shutil.rmtree(dest, ignore_errors=True)
                z.unlink(missing_ok=True)
        d = pd.concat(av_all, ignore_index=True)
        d["ano"] = ano
        d.to_parquet(f_av, index=False)
        t = pd.concat(tot_all, ignore_index=True).groupby(["uf", "raca", "sexo"], dropna=False)[
            "vinculos_ativos"].sum().reset_index()
        t["ano"] = ano
        t.to_parquet(f_tot, index=False)
        for p in tmp.glob(f"{ano}_*.parquet"):
            p.unlink()
        print(f"{ano}: OK {len(d):,} vinculos AV; economia {int(t.vinculos_ativos.sum()):,}", flush=True)


if __name__ == "__main__":
    main()
