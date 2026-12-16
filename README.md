# Pipeline de Classificação, Extração e Resumo com LangGraph

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-1C3C3C)](https://github.com/langchain-ai/langgraph)
[![LangChain](https://img.shields.io/badge/LangChain-Core-1C3C3C)](https://www.langchain.com/)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20First-000000?logo=ollama&logoColor=white)](https://ollama.com/)
[![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)
[![uv](https://img.shields.io/badge/uv-Package%20Manager-DE5FE9)](https://docs.astral.sh/uv/)

---

## Resumo

Este projeto implementa um fluxo de processamento de texto construído com **LangGraph** e **LangChain**, evoluindo de uma execução sequencial simples para um grafo com execução paralela e fallback resiliente entre modelos. O pipeline recebe um texto de entrada e preenche um estado tipado (`State`) com **classificação** (`Notícia`, `Blog`, `Pesquisa`, `Outro`), **entidades nomeadas** (`Pessoa`, `Organização`, `Local`) e **resumo curto**. A estratégia prioriza execução local via **Ollama** (`gemma4:e4b`) e, nos estágios com fallback e saída estruturada, faz transição automática para **Gemini Flash** e **Grok** caso ocorram erros ou respostas inválidas.

O diferencial não é simplesmente classificar texto. É a comparação de três abordagens:
1. Execução sequencial.
2. Execução paralela de extração de entidades e sumarização.
3. Fallback entre modelos locais e provedores de nuvem.

O fluxo trabalha com classificação de conteúdo, reconhecimento de entidades nomeadas e resumo. Também utiliza estado tipado, schemas Pydantic e validação de saída estruturada.
   
---

## Objetivos

* **Padronizar o estado do agente:** centralizar entrada (`text`) e saídas (`classification`, `entities`, `summary`) em um `TypedDict` compartilhado entre os nós do grafo.
* **Executar etapas independentes em paralelo:** acelerar o tempo total de resposta rodando extração de entidades e resumo simultaneamente após a classificação inicial.
* **Garantir confiabilidade local-first:** utilizar o modelo local no Ollama como primeira opção, mantendo fallback automático para provedores em nuvem (Gemini Flash e Grok) quando necessário.
* **Validar formatos de saída:** reduzir falhas de *parsing* com regras de validação e schemas **Pydantic** (`with_structured_output`).
* **Facilitar reprodutibilidade com `uv`:** isolar dependências e execuções de cada script de forma limpa e previsível.

---

## Tecnologias

* **Orquestração de grafos:** LangGraph (`StateGraph`, `END`, arestas sequenciais e paralelas)
* **Abstração de prompts, mensagens e modelos:** LangChain (`langchain-core`, `langchain-ollama`, `langchain-google-genai`, `langchain-groq`)
* **Inferência local:** Ollama (`http://localhost:11434`, modelo `gemma4:e4b`)
* **Modelos de fallback em nuvem:** Gemini Flash (`gemini-2.5-flash`) e Grok (`grok-3-mini` via `langchain-groq`)
* **Validação e schemas estruturados:** Python `TypedDict` e **Pydantic** (`BaseModel`, `Field`, `Literal`)
* **Gerenciamento de ambiente e pacotes:** `uv`

---

## Arquitetura (Mermaid)

### Fluxo paralelo do grafo (`classify_parallel.py`)

```mermaid
flowchart TD
    START([Entrada: State.text]) --> CLASS[classification_node<br/>Notícia / Blog / Pesquisa / Outro]
    CLASS --> ENT[entity_extraction<br/>Pessoa, Organização, Local]
    CLASS --> SUM[summarization<br/>Resumo em uma frase]
    ENT --> END([Saída: State mesclado])
    SUM --> END
```

### Cadeia de validação do fallback (`classify_fallback.py`)

```mermaid
flowchart LR
    REQ[Prompt + Schema Pydantic] --> LOCAL[1. Ollama Local<br/>gemma4:e4b]
    LOCAL -->|Válido| OK([Resposta Validada])
    LOCAL -->|Erro / Inválido| GEMINI[2. Gemini Flash<br/>Fallback 1]
    GEMINI -->|Válido| OK
    GEMINI -->|Erro / Inválido| GROK[3. Grok<br/>Fallback 2]
    GROK -->|Válido| OK
    GROK -->|Erro / Inválido| SAFE([Fallback Padrão Seguro])
```

```bash
uv add langgraph langchain-core langchain-ollama
uv run python classify.py

uv add langgraph langchain-core langchain-ollama
uv run python classify_parallel.py

uv add langgraph langchain-core langchain-ollama langchain-google-genai langchain-groq pydantic
uv run python classify_fallback.py
```
