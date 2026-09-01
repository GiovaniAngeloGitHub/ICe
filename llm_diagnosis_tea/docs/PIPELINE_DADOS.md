# Pipeline — Geração dos Dados

```mermaid
flowchart TD
    A["Base pública de relatos clínicos\n180.142 casos em inglês\nNCBI Open-Patients"]

    A -->|Seleção automática por LLM\nDiagnóstico confirmado de TEA| B["214 casos TEA+"]
    A -->|Seleção automática por LLM\nCasos sem diagnóstico de TEA| C["663 candidatos TEA−"]

    C -->|1º filtro por LLM\nTEA era hipótese investigada| D["231 casos TEA−"]
    D -->|2º filtro por LLM\nTEA hipótese principal\ne comportamentos autísticos descritos| E["57 casos TEA−"]

    B -->|Tradução automática\nInglês → Português| F["214 casos TEA+\nem português"]
    E -->|Tradução automática\nInglês → Português| G["57 casos TEA−\nem português"]

    F -->|Reescrita por LLM\nEstilo de laudo clínico brasileiro\nComportamentos descritos como\npersistentes e generalizados| H["214 laudos TEA+\nem estilo clínico BR"]
    G -->|Reescrita por LLM\nEstilo de laudo clínico brasileiro\nComportamentos descritos como\nsituacionais e interrompíveis| I["57 laudos TEA−\nem estilo clínico BR"]
```
