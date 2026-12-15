'''
    Exemplo de Agente Langraph para classificar texto em categorias, extrair entidades e resumir texto

     Categorias:
            - Notícia: Relato factual de eventos atuais
            - Blog: Escrita pessoal ou informal na web
            - Pesquisa: Conteúdo acadêmico ou científico
            - Outro: Conteúdo que não se encaixa nas categorias acima

    Extrai (NER):
            - todas as entidades (Pessoa, Organização, Local) do texto

    Melhorias:

    - Forçar saída estruturada com Pydantic no Ollama
    - Rodar nós de entidades e resumo em paralelo
    - Adicionar validação e fallback se o modelo falhar'
    

'''

from typing import List, TypedDict
from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langgraph.graph import END, StateGraph


class State(TypedDict):
    text: str
    classification: str
    entities: List[str]
    summary: str


# Certifique-se de que o serviço do Ollama está rodando e o modelo já foi baixado (ex.: ollama pull gemma4:e4b)
llm = ChatOllama(
    model="gemma4:e4b",
    temperature=0,
    base_url="http://localhost:11434",  # padrão do Ollama
)


def classification_node(state: State):
    """
    Classifica o texto em uma das categorias pré-definidas.

    Parâmetros:
        state (State): Dicionário do estado atual contendo o texto a ser classificado

    Retorna:
        dict: Dicionário com a chave "classification" contendo a categoria resultante

    Categorias:
        - Notícia: Relato factual de eventos atuais
        - Blog: Escrita pessoal ou informal na web
        - Pesquisa: Conteúdo acadêmico ou científico
        - Outro: Conteúdo que não se encaixa nas categorias acima
    """

    # Define um template de prompt que pede ao modelo para classificar o texto informado
    prompt = PromptTemplate(
        input_variables=["text"],
        template=(
            "Classifique o texto a seguir em uma das categorias: "
            "Notícia, Blog, Pesquisa ou Outro.\n\n"
            "Texto: {text}\n\n"
            "Categoria:"
        ),
    )

    # Formata o prompt com o texto de entrada do estado
    message = HumanMessage(content=prompt.format(text=state["text"]))

    # Invoca o modelo de linguagem para classificar o texto com base no prompt
    classification = llm.invoke([message]).content.strip()

    # Retorna o resultado da classificação em um dicionário
    return {"classification": classification}


def entity_extraction_node(state: State):
    # Função para identificar e extrair entidades nomeadas do texto
    # Organizadas por categoria (Pessoa, Organização, Local)

    # Cria o template para o prompt de extração de entidades
    # Especifica quais entidades buscar e o formato (separadas por vírgula)
    prompt = PromptTemplate(
        input_variables=["text"],
        template=(
            "Extraia todas as entidades (Pessoa, Organização, Local) do texto a seguir. "
            "Forneça o resultado como uma lista separada por vírgulas.\n\n"
            "Texto: {text}\n\n"
            "Entidades:"
        ),
    )

    # Formata o prompt com o texto do estado e envolve em HumanMessage
    message = HumanMessage(content=prompt.format(text=state["text"]))

    # Envia ao modelo de linguagem, obtém a resposta, remove espaços extras e separa em lista
    raw_entities = str(llm.invoke([message]).content).strip()
    entities = (
        [item.strip() for item in raw_entities.split(",") if item.strip()]
        if raw_entities and raw_entities.lower() != "nenhuma"
        else []
    )

    # Retorna um dicionário com a lista de entidades para mesclar ao estado do agente
    return {"entities": entities}


def summarize_node(state: State):
    # Cria um template para o prompt de resumo
    # Isso instrui o modelo a resumir o texto de entrada em uma frase curta
    summarization_prompt = PromptTemplate.from_template(
        """Resuma o texto a seguir em uma frase curta.

        Texto: {input}

        Resumo:"""
    )

    # Cria uma chain conectando o template de prompt ao modelo de linguagem
    # O operador "|" envia a saída do prompt para o modelo
    chain = summarization_prompt | llm

    # Executa a chain passando o texto de entrada a partir de state["text"]
    # (corrigido de state["input"], que causava KeyError: 'input')
    response = chain.invoke({"input": state["text"]})

    # Retorna um dicionário com o resumo extraído da resposta do modelo
    # Isso será mesclado ao estado do agente
    return {"summary": str(response.content).strip()}


graph = StateGraph(State)

# Adiciona os nós ao grafo
graph.add_node("classification_node", classification_node)
graph.add_node("entity_extraction", entity_extraction_node)
graph.add_node("summarization", summarize_node)

# Adiciona as arestas ao grafo
graph.set_entry_point("classification_node")  # Define o ponto de entrada do grafo
graph.add_edge("classification_node", "entity_extraction")
graph.add_edge("entity_extraction", "summarization")
graph.add_edge("summarization", END)

# Compila o grafo
app = graph.compile()


# Define um texto de exemplo sobre o MCP da Anthropic para testar o agente
sample_text = """
O MCP (Model Context Protocol) da Anthropic é uma solução open-source poderosa que permite que suas aplicações interajam com facilidade com APIs em diversos sistemas.
"""

# Cria o estado inicial com o texto de exemplo
state_input = {"text": sample_text}

# Executa o fluxo completo do agente com o texto de exemplo
result = app.invoke(state_input)

# Exibe cada parte do resultado:
# - A categoria de classificação (Notícia, Blog, Pesquisa ou Outro)
print("Classificação:", result["classification"])

# - As entidades extraídas (Pessoas, Organizações, Locais)
print("\nEntidades:", result["entities"])

# - O resumo gerado para o texto
print("\nResumo:", result["summary"])
