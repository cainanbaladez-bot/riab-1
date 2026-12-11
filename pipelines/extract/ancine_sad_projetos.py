# SPDX-License-Identifier: MIT
"""
Extrai da Consulta de Projetos Audiovisuais da ANCINE (SAD, pagina publica de
detalhe por numero SALIC) os campos de cada projeto, inclusive a SINOPSE.

Fonte: https://sad.ancine.gov.br/projetosaudiovisuais/ConsultaProjetosAudiovisuais.do
       ?method=detalharProjeto&numSalic=<n>
A busca por nome tem captcha; a pagina de detalhe nao. Por isso varremos numeros.

Numeracao SALIC observada (nov/2026): AA + sequencia de 4 digitos, em blocos.
  AA0001-AA1999 projetos de incentivo (Lei do Audiovisual, art. 39 etc.)
  AA5001-AA5299 eventos/festivais
  AA7001-AA7999 projetos de editais e do FSA (mecanismo "Fundo Setorial..." ou "Outros Editais")
  AA9001-AA9199 poucos casos
Numero inexistente devolve HTTP 500.

Saida (snapshot bruto do dataset ancine-sad-projetos):
  datasets/ancine-sad-projetos/snapshots/<data>/sad_projetos_<AA>.jsonl
      1 linha por numero existente: salic, campos de texto da pagina, mecanismos.
Retoma de onde parou (pula numeros ja gravados). Ritmo: 1 requisicao a cada ~0,35 s.

Uso: python pipelines/extract/ancine_sad_projetos.py 18 19 ... 26 [--blocos 7000-7999,9000-9199] [--snap 2026-11-19]
"""
from __future__ import annotations

import argparse
import html
import json
import re
import ssl
import sys
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
URL = ("https://sad.ancine.gov.br/projetosaudiovisuais/ConsultaProjetosAudiovisuais.do"
       "?method=detalharProjeto&numSalic={n}")
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE  # cadeia do certificado do SAD nao valida no Windows

def _limpa(x: str) -> str:
    x = re.sub(r"<[^>]+>", " ", x)
    return re.sub(r"\s+", " ", html.unescape(x)).strip()


def campos(raw: str) -> dict:
    """Le pares rotulo/valor das linhas <tr> da pagina (comentarios HTML removidos)."""
    raw = re.sub(r"<!--.*?-->", " ", raw, flags=re.S)
    i = raw.find("Detalhes do Projeto")
    raw = raw[i:] if i >= 0 else raw
    j = raw.find("Contas de capta")
    raw = raw[:j] if j >= 0 else raw
    out, mec = {}, []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", raw, flags=re.S | re.I):
        tds = [_limpa(t) for t in re.findall(r"<td[^>]*>(.*?)</td>", tr, flags=re.S | re.I)]
        if len(tds) < 2 or not tds[0]:
            continue
        k = tds[0]
        if k in ("Aprovações", "Mecanismo", "TOTAL"):
            continue
        if k in ("Aprovação Inicial", "Primeira Liberação", "Última Prorrogação"):
            out[k.lower()] = tds[1]
        elif len(tds) >= 4 and re.search(r"\d", tds[1] + tds[2]):
            mec.append({"mecanismo": k, "aprovado": tds[1], "captado": tds[2], "saldo": tds[3]})
        elif len(tds) == 2 and k.isupper() or k.startswith("Período"):
            out.setdefault(k.lower(), tds[1])
    out["mecanismos"] = mec
    return out


def baixa(n: int) -> str | None:
    req = urllib.request.Request(URL.format(n=n), headers={"User-Agent": UA})
    for tent in range(4):
        try:
            return urllib.request.urlopen(req, context=CTX, timeout=40).read().decode("latin-1")
        except urllib.error.HTTPError as e:
            if e.code == 500:
                return None  # numero inexistente
            time.sleep(5 * (tent + 1))
        except Exception:
            time.sleep(5 * (tent + 1))
    raise RuntimeError(f"falhou {n}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("anos", nargs="+", type=int, help="dois digitos do ano, ex.: 18 19 26")
    ap.add_argument("--blocos", default="7000-7999,9000-9199")
    ap.add_argument("--snap", default=date.today().isoformat())
    ap.add_argument("--pausa", type=float, default=0.35)
    ap.add_argument("--vazios", type=int, default=150, help="para o bloco apos N inexistentes seguidos")
    a = ap.parse_args()
    dest = ROOT / "datasets" / "ancine-sad-projetos" / "snapshots" / a.snap
    dest.mkdir(parents=True, exist_ok=True)
    blocos = [tuple(map(int, b.split("-"))) for b in a.blocos.split(",")]
    for aa in a.anos:
        arq = dest / f"sad_projetos_{aa:02d}.jsonl"
        feitos = set()
        if arq.exists():
            for l in arq.read_text(encoding="utf-8").splitlines():
                feitos.add(json.loads(l)["salic_consultado"])
        ok = 0
        with arq.open("a", encoding="utf-8") as f:
            for b0, b1 in blocos:
                vaz = 0
                for k in range(b0, b1 + 1):
                    n = aa * 10000 + k
                    if n in feitos:
                        vaz = 0
                        continue
                    raw = baixa(n)
                    time.sleep(a.pausa)
                    if raw is None:
                        vaz += 1
                        if vaz >= a.vazios:
                            break
                        continue
                    c = campos(raw)
                    if not c.get("projeto"):
                        vaz += 1
                        if vaz >= a.vazios:
                            break
                        continue
                    vaz = 0
                    c.update(salic_consultado=n, url=URL.format(n=n), coletado_em=date.today().isoformat())
                    f.write(json.dumps(c, ensure_ascii=False) + "\n")
                    f.flush()
                    ok += 1
        print(f"{aa:02d}: {ok} novos -> {arq.name}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
