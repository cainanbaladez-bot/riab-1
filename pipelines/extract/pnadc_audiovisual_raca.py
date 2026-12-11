# SPDX-License-Identifier: MIT
"""
Extrai da PNAD Continua trimestral (IBGE, microdados) as pessoas ocupadas no
audiovisual (CNAE Domiciliar 2.0: 59000 cinema/video/TV/som; 60001 radio;
60002 televisao) e, como referencia, agregados da populacao e dos ocupados de
toda a economia por UF x cor/raca x posicao na ocupacao.

Por que PNADC alem da RAIS: a RAIS so ve o emprego formal (CLT e estatutario).
A PNADC ve todo mundo que trabalha, com ou sem carteira, por conta propria,
com ou sem CNPJ. E a unica fonte oficial que mede a informalidade por raca no
setor.

Saida (snapshot bruto do dataset ibge-pnadc-audiovisual-raca):
  datasets/ibge-pnadc-audiovisual-raca/snapshots/<data>/pnadc_av_<ano><tri>.parquet
  datasets/ibge-pnadc-audiovisual-raca/snapshots/<data>/pnadc_ref_<ano><tri>.parquet

Le o .txt de largura fixa direto de dentro do zip (nao descompacta em disco).
Posicoes das colunas: input_PNADC_trimestral.txt (Documentacao/Dicionario_e_input).
"""
from __future__ import annotations

import argparse
import re
import subprocess
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ("https://ftp.ibge.gov.br/Trabalho_e_Rendimento/"
        "Pesquisa_Nacional_por_Amostra_de_Domicilios_continua/Trimestral/Microdados")
VARS = ["Ano", "Trimestre", "UF", "UPA", "Estrato", "V1028", "V2007", "V2009", "V2010",
        "V4010", "V4012", "V4013", "V4019", "V4029", "VD4002", "VD4009", "VD4012", "VD4016",
        "VD4031"]
AV = {"59000", "60001", "60002"}


def colspecs(input_txt: Path):
    specs, names = [], []
    for line in input_txt.read_text(encoding="latin-1").splitlines():
        m = re.match(r"\s*@(\d+)\s+(\S+)\s+\$?(\d+)\.", line)
        if m and m.group(2) in VARS:
            ini, nome, w = int(m.group(1)) - 1, m.group(2), int(m.group(3))
            specs.append((ini, ini + w)); names.append(nome)
    return specs, names


def listar(ano: int) -> list[str]:
    r = subprocess.run(["curl", "-s", f"{BASE}/{ano}/"], capture_output=True, text=True, timeout=120)
    return sorted(set(re.findall(r'href="(PNADC_0\d\d{4}[^"]*\.zip)"', r.stdout)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("anos", nargs="+", type=int)
    ap.add_argument("--snap", default="2026-11-18")
    a = ap.parse_args()
    out = ROOT / "datasets" / "ibge-pnadc-audiovisual-raca" / "snapshots" / a.snap
    out.mkdir(parents=True, exist_ok=True)
    tmp = ROOT / "analysis" / "_tmp_pnadc"
    specs, names = colspecs(tmp / "input_PNADC_trimestral.txt")
    for ano in a.anos:
        for arq in listar(ano):
            tri = arq[7]
            f_av, f_ref = out / f"pnadc_av_{ano}{tri}.parquet", out / f"pnadc_ref_{ano}{tri}.parquet"
            if f_av.exists() and f_ref.exists():
                continue
            z = tmp / arq
            subprocess.run(["curl", "-s", "-S", "--retry", "5", "-o", str(z), f"{BASE}/{ano}/{arq}"],
                           check=True, timeout=3600)
            with zipfile.ZipFile(z) as zf:
                txt = [n for n in zf.namelist() if n.lower().endswith(".txt")][0]
                av, ref = [], []
                with zf.open(txt) as fh:
                    for ch in pd.read_fwf(fh, colspecs=specs, names=names, dtype=str,
                                          chunksize=200_000, encoding="latin-1"):
                        ch["V1028"] = pd.to_numeric(ch["V1028"], errors="coerce")
                        av.append(ch[ch["V4013"].isin(AV)].copy())
                        ch["idade14"] = pd.to_numeric(ch["V2009"], errors="coerce") >= 14
                        g = (ch.groupby(["UF", "V2010", "idade14", "VD4002", "VD4009"], dropna=False)
                               .agg(peso=("V1028", "sum"), n=("V1028", "size")).reset_index())
                        ref.append(g)
            av = pd.concat(av, ignore_index=True)
            ref = (pd.concat(ref, ignore_index=True)
                     .groupby(["UF", "V2010", "idade14", "VD4002", "VD4009"], dropna=False)
                     .agg(peso=("peso", "sum"), n=("n", "sum")).reset_index())
            ref["Ano"], ref["Trimestre"], ref["arquivo_origem"] = ano, tri, arq
            av["arquivo_origem"] = arq
            av.to_parquet(f_av, index=False); ref.to_parquet(f_ref, index=False)
            z.unlink(missing_ok=True)
            print(f"{ano}T{tri}: {len(av):,} ocupados AV na amostra | pop expandida "
                  f"{ref.peso.sum()/1e6:.1f} mi", flush=True)


if __name__ == "__main__":
    main()
