# ICe

Repositório concentrador dos projetos do ICe. Cada projeto é uma subpasta autocontida.

## Projetos

| Projeto | Descrição |
|---|---|
| [`llm_diagnosis_tea/`](llm_diagnosis_tea/) | Reprodução de Stanley et al. (Cell, 2025) — deconstrução da intuição clínica no diagnóstico de TEA via LLMs, adaptada a laudos em estilo clínico brasileiro, **sem fine-tuning**. AUC 0,887. |

## Apresentações (GitHub Pages)

Cada `*/slides/*.md` (Marp) é construído automaticamente a cada push e publicado:

- Índice: `https://giovaniangelogithub.github.io/ICe/`
- Deck TEA/LLM: `https://giovaniangelogithub.github.io/ICe/llm_diagnosis_tea/` · [PDF](https://giovaniangelogithub.github.io/ICe/llm_diagnosis_tea/slides.pdf)

Build: `.github/workflows/slides.yml`. Habilitar em **Settings → Pages → Source: GitHub Actions**.

## Convenções

- Um diretório por projeto na raiz; sem dependência cruzada entre projetos.
- Slides Marp em `<projeto>/slides/`, imagens em `<projeto>/slides/img/`.
- Dados pesados (corpora brutos, embeddings grandes) ficam fora do Git — ver `.gitignore` e o README de cada projeto.
