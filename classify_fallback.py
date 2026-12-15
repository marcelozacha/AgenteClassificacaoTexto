'''

Com fallback e saída estruturada com pydantic


uv add langgraph langchain-core langchain-ollama langchain-google-genai langchain-groq
'''
import os
from typing import Callable, List, Literal, Optional, Type, TypeVar, TypedDict
from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

T = TypeVar("T", bound=BaseModel)


# --- 1. Schemas Pydantic para saída estruturada de cada nó ---
class ClassificationResult(BaseModel):
    category: Literal["Notícia", "Blog", "Pesquisa", "Outro"] = Field(
        description="Categoria do texto entre Notícia, Blog, Pesquisa ou Outro."
    )


class EntitiesResult(BaseModel):
    entities: List[str] = Field(
        default_factory=list,
        description="Lista de entidades nomeadas (Pessoa, Organização, Local) encontradas no texto.",
    )


class SummaryResult(BaseModel):
    summary: str = Field(
        min_length=5,
        description="Resumo curto do texto em uma frase em português.",
    )


# --- 2. Estado do grafo ---
class State(TypedDict):
    text: str
    classification: str
    entities: List[str]
    summary: str


# --- 3. Modelos: local primeiro, depois Gemini Flash e Grok ---
local_llm = ChatOllama(
    model="gemma4:e4b",
    temperature=0,
    base_url="http://localhost:11434",
    timeout=15,
)

gemini_llm: Optional[ChatGoogleGenerativeAI] = (
    ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    if os.getenv("GOOGLE_API_KEY")
    else None
)

grok_llm: Optional[ChatGroq] = (
    ChatGroq(model="grok-3-mini", temperature=0)
    if os.getenv("GROQ_API_KEY")
    else None
)


def invoke_structured_with_fallback(
    prompt_text: str,
    schema: Type[T],
    fallback_obj: T,
    validator: Optional[Callable[[T], bool]] = None,
) -> T:
    """
    Executa com saída estruturada (Pydantic) testando o modelo local primeiro,
    com fallback para Gemini Flash e Grok se houver erro ou falha de validação.
    """
    candidates = [
        ("ollama-local", local_llm),
        ("gemini-flash", gemini_llm),
        ("grok", grok_llm),
    ]

    for provider_name, base_model in candidates:
        if base_model is None:
            continue
        try:
            structured_model = base_model.with_structured_output(schema)
            parsed: T = structured_model.invoke([HumanMessage(content=prompt_text)])
            if not isinstance(parsed, schema):
                print(f"[AVISO] Retorno fora do schema em {provider_name}: {parsed!r}")
                continue
            if validator is not None and not validator(parsed):
                print(f"[AVISO] Validação de regra falhou em {provider_name}: {parsed!r}")
                continue
            return parsed
        except Exception as exc:
            print(f"[FALLBACK] Falha em {provider_name} ({schema.__name__}): {exc}")

    return fallback_obj


# --- 4. Nós do grafo ---
def classification_node(state: State) -> dict:
    prompt = PromptTemplate(
        input_variables=["text"],
        template=(
            "Classifique o texto a seguir em uma das categorias: "
            "Notícia, Blog, Pesquisa ou Outro.\n\n"
            "Texto: {text}"
        ),
    )
    formatted_prompt = prompt.format(text=state["text"])

    result = invoke_structured_with_fallback(
        prompt_text=formatted_prompt,
        schema=ClassificationResult,
        fallback_obj=ClassificationResult(category="Outro"),
    )
    return {"classification": result.category}


def entity_extraction_node(state: State) -> dict:
    prompt = PromptTemplate(
        input_variables=["text"],
        template=(
            "Extraia as entidades nomeadas (Pessoa, Organização, Local) do texto a seguir. "
            "Se não houver entidades, retorne uma lista vazia.\n\n"
            "Texto: {text}"
        ),
    )
    formatted_prompt = prompt.format(text=state["text"])

    result = invoke_structured_with_fallback(
        prompt_text=formatted_prompt,
        schema=EntitiesResult,
        fallback_obj=EntitiesResult(entities=[]),
        validator=lambda r: all(isinstance(item, str) and item.strip() for item in r.entities),
    )
    cleaned_entities = [item.strip() for item in result.entities if item.strip()]
    return {"entities": cleaned_entities}


def summarize_node(state: State) -> dict:
    prompt = PromptTemplate(
        input_variables=["input"],
        template=(
            "Resuma o texto a seguir em uma frase curta em português.\n\n"
            "Texto: {input}"
        ),
    )
    formatted_prompt = prompt.format(input=state["text"])

    result = invoke_structured_with_fallback(
        prompt_text=formatted_prompt,
        schema=SummaryResult,
        fallback_obj=SummaryResult(summary="Resumo indisponível no momento."),
        validator=lambda r: len(r.summary.strip()) >= 5,
    )
    return {"summary": result.summary.strip()}


# --- 5. Construção e compilação do grafo paralelo ---
graph = StateGraph(State)

graph.add_node("classification_node", classification_node)
graph.add_node("entity_extraction", entity_extraction_node)
graph.add_node("summarization", summarize_node)

graph.set_entry_point("classification_node")
graph.add_edge("classification_node", "entity_extraction")
graph.add_edge("classification_node", "summarization")
graph.add_edge("entity_extraction", END)
graph.add_edge("summarization", END)

app = graph.compile()


if __name__ == "__main__":
    sample_text = """
    O MCP (Model Context Protocol) da Anthropic é uma solução open-source poderosa que permite que suas aplicações interajam com facilidade com APIs em diversos sistemas.
    """
    output = app.invoke({"text": sample_text})
    print("Classificação:", output["classification"])
    print("\nEntidades:", output["entities"])
    print("\nResumo:", output["summary"])

