"""
Gerador dos notebooks do Desafio RAG - Os Sertões.
Roda uma vez para materializar os .ipynb em /notebooks.
"""
import nbformat as nbf
import os

OUT_DIR = "notebooks"
os.makedirs(OUT_DIR, exist_ok=True)

PDF_URL = "https://fundar.org.br/wp-content/uploads/2021/06/os-sertoes.pdf"

QUESTIONS = [
    "Qual é a visão de Euclides da Cunha sobre o ambiente natural do sertão nordestino e como ele influencia a vida dos habitantes?",
    "Quais são as principais características da população sertaneja descritas por Euclides da Cunha? Como ele relaciona essas características com o ambiente em que vivem?",
    "Qual foi o contexto histórico e político que levou à Guerra de Canudos, segundo Euclides da Cunha?",
    "Como Euclides da Cunha descreve a figura de Antônio Conselheiro e seu papel na Guerra de Canudos?",
    "Quais são os principais aspectos da crítica social e política presentes em \"Os Sertões\"? Como esses aspectos refletem a visão do autor sobre o Brasil da época?",
]

# ---------------------------------------------------------------------------
# Célula comum: setup, download do PDF, extração de texto
# ---------------------------------------------------------------------------

CELL_INSTALL = '''\
# Instalação das dependências
# (rode esta célula uma vez; no Colab pode precisar reiniciar o runtime depois)
!pip install -q langchain langchain-community langchain-openai langchain-chroma \\
    chromadb pypdf tiktoken sentence-transformers openai python-dotenv rank_bm25
'''

CELL_CONFIG = '''\
import os
import getpass

# --- Configuração da API ---
# Use sua chave da OpenAI (ou troque por outro provedor compatível com LangChain).
if "OPENAI_API_KEY" not in os.environ or not os.environ["OPENAI_API_KEY"]:
    os.environ["OPENAI_API_KEY"] = getpass.getpass("Cole sua OPENAI_API_KEY: ")

LLM_MODEL = "gpt-4o-mini"        # modelo de geração
EMBEDDING_MODEL = "text-embedding-3-small"  # modelo de embeddings
'''

CELL_DOWNLOAD = f'''\
import os
import requests

PDF_URL = "{PDF_URL}"
PDF_PATH = "data/os-sertoes.pdf"

os.makedirs("data", exist_ok=True)

if not os.path.exists(PDF_PATH):
    print("Baixando PDF de Os Sertões...")
    resp = requests.get(PDF_URL, timeout=60)
    resp.raise_for_status()
    with open(PDF_PATH, "wb") as f:
        f.write(resp.content)
    print(f"PDF salvo em {{PDF_PATH}} ({{len(resp.content)/1_000_000:.1f}} MB)")
else:
    print("PDF já baixado, pulando download.")
'''

CELL_LOAD_DOCS = '''\
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader(PDF_PATH)
pages = loader.load()
print(f"Total de páginas carregadas: {len(pages)}")
print("--- Amostra da página 20 ---")
print(pages[20].page_content[:500])
'''

CELL_QUESTIONS = f'''\
QUESTOES = {QUESTIONS!r}

for i, q in enumerate(QUESTOES, start=1):
    print(f"{{i}}. {{q}}")
'''

PROMPT_TEMPLATE_CODE = '''\
from langchain_core.prompts import ChatPromptTemplate

RAG_PROMPT = ChatPromptTemplate.from_template(
    """Você é um assistente especializado na obra "Os Sertões", de Euclides da Cunha.
Responda à pergunta do usuário usando SOMENTE as informações presentes no CONTEXTO abaixo,
extraído diretamente do livro. Se o contexto não for suficiente para responder, diga isso
explicitamente ao invés de inventar informações.

Escreva uma resposta completa, bem estruturada e em português, citando trechos ou ideias
do contexto quando fizer sentido.

CONTEXTO:
{context}

PERGUNTA:
{question}

RESPOSTA:"""
)
'''

CELL_ANSWER_LOOP = '''\
import json
import time

def responder_perguntas(chain, questoes, nome_estrategia, salvar_em=None):
    resultados = []
    for i, pergunta in enumerate(questoes, start=1):
        print(f"\\n{'='*80}\\n[{nome_estrategia}] Pergunta {i}/{len(questoes)}: {pergunta}\\n{'='*80}")
        t0 = time.time()
        resposta = chain.invoke(pergunta)
        dt = time.time() - t0
        print(resposta)
        print(f"\\n(tempo: {dt:.1f}s)")
        resultados.append({"pergunta": pergunta, "resposta": resposta, "tempo_s": round(dt, 2)})
    if salvar_em:
        os.makedirs(os.path.dirname(salvar_em), exist_ok=True)
        with open(salvar_em, "w", encoding="utf-8") as f:
            json.dump(resultados, f, ensure_ascii=False, indent=2)
        print(f"\\nResultados salvos em {salvar_em}")
    return resultados
'''


def md(text):
    return nbf.v4.new_markdown_cell(text)


def code(text):
    return nbf.v4.new_code_cell(text)


# ---------------------------------------------------------------------------
# Notebook 1 - Naive RAG
# ---------------------------------------------------------------------------

nb1 = nbf.v4.new_notebook()
nb1.cells = [
    md("""# Desafio RAG — Naive RAG
### Livro-base: *Os Sertões*, de Euclides da Cunha

Este notebook implementa a abordagem mais simples de RAG (Retrieval-Augmented Generation):

1. Carregamos o PDF do livro e dividimos o texto em **chunks de tamanho fixo**.
2. Geramos embeddings para cada chunk e guardamos em um vector store (Chroma).
3. Para cada pergunta, buscamos os `k` chunks mais similares (busca por similaridade de cosseno).
4. Passamos esses chunks como contexto para o LLM gerar a resposta final.

É a linha de base contra a qual vamos comparar o **Parent RAG** e o **Rerank RAG** nos outros dois notebooks."""),
    md("## 1. Setup"),
    code(CELL_INSTALL),
    code(CELL_CONFIG),
    md("## 2. Download e carregamento do PDF"),
    code(CELL_DOWNLOAD),
    code(CELL_LOAD_DOCS),
    md("""## 3. Chunking (estratégia Naive)

Dividimos o texto corrido em pedaços de tamanho fixo (`chunk_size`) com uma sobreposição (`chunk_overlap`)
para não perder contexto nas bordas. É a estratégia mais simples e mais comum de se ver em tutoriais de RAG —
rápida de implementar, mas pode cortar frases/ideias no meio, prejudicando a qualidade da recuperação."""),
    code('''\
from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    separators=["\\n\\n", "\\n", ". ", " ", ""],
)

chunks = splitter.split_documents(pages)
print(f"Total de chunks gerados: {len(chunks)}")
print("--- Exemplo de chunk ---")
print(chunks[50].page_content)
'''),
    md("## 4. Embeddings + Vector Store (Chroma)"),
    code('''\
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="os_sertoes_naive",
    persist_directory="data/chroma_naive",
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
print("Vector store criado e retriever pronto (k=4).")
'''),
    md("## 5. Cadeia RAG (retrieval + prompt + geração)"),
    code(PROMPT_TEMPLATE_CODE),
    code('''\
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

llm = ChatOpenAI(model=LLM_MODEL, temperature=0.2)

def format_docs(docs):
    return "\\n\\n---\\n\\n".join(d.page_content for d in docs)

naive_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | RAG_PROMPT
    | llm
    | StrOutputParser()
)
'''),
    md("## 6. Perguntas do desafio"),
    code(CELL_QUESTIONS),
    md("## 7. Rodando o Naive RAG nas 5 perguntas"),
    code(CELL_ANSWER_LOOP),
    code('''\
resultados_naive = responder_perguntas(
    naive_chain,
    QUESTOES,
    nome_estrategia="Naive RAG",
    salvar_em="../resultados/naive_rag_resultados.json",
)
'''),
    md("""## 8. Observações sobre o Naive RAG

Pontos fortes:
- Simples de implementar e de entender.
- Rápido para indexar e consultar.

Limitações observadas:
- Chunks de tamanho fixo podem cortar uma ideia no meio (ex.: separar a descrição de Antônio Conselheiro
  do parágrafo que dá o contexto histórico dela).
- O contexto devolvido ao LLM é literalmente o pedaço pequeno recuperado — sem "vizinhança" — o que pode
  deixar a resposta mais rasa em perguntas que exigem síntese de um trecho mais longo do livro.

Esses dois pontos são exatamente o que o **Parent RAG** (notebook 2) e o **Rerank RAG** (notebook 3) tentam
mitigar."""),
]

nbf.write(nb1, os.path.join(OUT_DIR, "01_naive_rag.ipynb"))

# ---------------------------------------------------------------------------
# Notebook 2 - Parent RAG
# ---------------------------------------------------------------------------

nb2 = nbf.v4.new_notebook()
nb2.cells = [
    md("""# Desafio RAG — Parent Document RAG
### Livro-base: *Os Sertões*, de Euclides da Cunha

Nessa abordagem separamos dois níveis de granularidade:

- **Chunks filhos (small chunks):** pequenos, usados para a busca por similaridade — são mais precisos
  para "casar" com a pergunta do usuário.
- **Chunks pai (parent chunks):** maiores, que contêm o chunk filho encontrado — são o que efetivamente
  entra no contexto enviado ao LLM.

A ideia central: buscar "fino" (com precisão), mas responder com "contexto largo" (com mais informação ao redor).
Isso ajuda bastante em um livro como *Os Sertões*, com frases longas e ideias que se desenvolvem ao longo
de vários parágrafos."""),
    md("## 1. Setup"),
    code(CELL_INSTALL),
    code(CELL_CONFIG),
    md("## 2. Download e carregamento do PDF"),
    code(CELL_DOWNLOAD),
    code(CELL_LOAD_DOCS),
    md("""## 3. Estratégia de chunking em dois níveis

- `parent_splitter`: chunks grandes (ex.: ~2000 caracteres) — viram o "documento pai".
- `child_splitter`: chunks pequenos (ex.: ~400 caracteres) — são os que efetivamente são indexados
  no vector store e usados na busca.

Usamos o `ParentDocumentRetriever` do LangChain, que gerencia essa relação pai/filho automaticamente:
os filhos ficam no vector store (Chroma), e os pais ficam em um `InMemoryStore` (poderia ser trocado por
Redis, disco, etc. em produção)."""),
    code('''\
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.retrievers import ParentDocumentRetriever
from langchain.storage import InMemoryStore
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
child_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)

embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

vectorstore = Chroma(
    collection_name="os_sertoes_parent_children",
    embedding_function=embeddings,
    persist_directory="data/chroma_parent",
)
docstore = InMemoryStore()

parent_retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=docstore,
    child_splitter=child_splitter,
    parent_splitter=parent_splitter,
    search_kwargs={"k": 4},
)

parent_retriever.add_documents(pages)
print("Documentos indexados com relação pai/filho.")
print(f"Número de chunks 'pai' no docstore: {len(list(docstore.yield_keys()))}")
'''),
    code('''\
# Sanity check: busca de exemplo
resultado_exemplo = parent_retriever.invoke("Quem foi Antônio Conselheiro?")
print(f"Chunks pai retornados: {len(resultado_exemplo)}")
print("--- Primeiro chunk pai (contexto mais amplo) ---")
print(resultado_exemplo[0].page_content[:800])
'''),
    md("## 4. Cadeia RAG (retrieval + prompt + geração)"),
    code(PROMPT_TEMPLATE_CODE),
    code('''\
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

llm = ChatOpenAI(model=LLM_MODEL, temperature=0.2)

def format_docs(docs):
    return "\\n\\n---\\n\\n".join(d.page_content for d in docs)

parent_chain = (
    {"context": parent_retriever | format_docs, "question": RunnablePassthrough()}
    | RAG_PROMPT
    | llm
    | StrOutputParser()
)
'''),
    md("## 5. Perguntas do desafio"),
    code(CELL_QUESTIONS),
    md("## 6. Rodando o Parent RAG nas 5 perguntas"),
    code(CELL_ANSWER_LOOP),
    code('''\
resultados_parent = responder_perguntas(
    parent_chain,
    QUESTOES,
    nome_estrategia="Parent RAG",
    salvar_em="../resultados/parent_rag_resultados.json",
)
'''),
    md("""## 7. Observações sobre o Parent RAG

Pontos fortes:
- Busca precisa (chunks pequenos) + resposta com mais contexto (chunks grandes).
- Reduz o problema de "cortar a ideia no meio" que aparece no Naive RAG.
- Costuma gerar respostas mais completas em perguntas que pedem uma síntese
  (ex.: pergunta 3 e 5, que exigem juntar vários pontos do texto).

Limitações observadas:
- Mais complexo de configurar (dois splitters, dois stores).
- Os chunks pai, sendo maiores, aumentam o custo de tokens enviados ao LLM.
- Ainda depende só da similaridade de embeddings para decidir o que é relevante — não há
  reordenação/priorização adicional (isso é o que o **Rerank RAG**, no notebook 3, resolve)."""),
]

nbf.write(nb2, os.path.join(OUT_DIR, "02_parent_rag.ipynb"))

# ---------------------------------------------------------------------------
# Notebook 3 - Rerank RAG
# ---------------------------------------------------------------------------

nb3 = nbf.v4.new_notebook()
nb3.cells = [
    md("""# Desafio RAG — Rerank RAG
### Livro-base: *Os Sertões*, de Euclides da Cunha

Aqui adicionamos uma etapa extra à recuperação "naive":

1. Busca inicial "larga" no vector store (ex.: `k=15` candidatos), usando embeddings — igual ao Naive RAG,
   mas trazendo mais candidatos do que o necessário.
2. Um **cross-encoder** (modelo de rerank) reavalia a relevância de cada candidato **em relação à pergunta**,
   par a par (pergunta, chunk) — isso é mais caro computacionalmente, mas muito mais preciso do que a
   similaridade de embeddings pura.
3. Selecionamos apenas os `top_n` chunks mais bem ranqueados (ex.: 4) para montar o contexto final.

Essa é a estratégia usada em produção por muitos sistemas de busca semântica (ex.: Cohere Rerank, bge-reranker),
porque embeddings de bi-encoder são ótimos para *filtrar* rápido um universo grande de candidatos, mas não são
tão bons para *ordenar* com precisão os top resultados — é aí que o cross-encoder entra."""),
    md("## 1. Setup"),
    code(CELL_INSTALL),
    code(CELL_CONFIG),
    md("## 2. Download e carregamento do PDF"),
    code(CELL_DOWNLOAD),
    code(CELL_LOAD_DOCS),
    md("## 3. Chunking (mesma estratégia do Naive RAG, para comparação justa)"),
    code('''\
from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    separators=["\\n\\n", "\\n", ". ", " ", ""],
)

chunks = splitter.split_documents(pages)
print(f"Total de chunks gerados: {len(chunks)}")
'''),
    md("## 4. Embeddings + Vector Store (busca inicial ampla)"),
    code('''\
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="os_sertoes_rerank",
    persist_directory="data/chroma_rerank",
)

# Busca ampla: trazemos bem mais candidatos do que vamos usar de fato
base_retriever = vectorstore.as_retriever(search_kwargs={"k": 15})
'''),
    md("""## 5. Reranking com cross-encoder

Usamos um cross-encoder pequeno e rápido (`cross-encoder/ms-marco-MiniLM-L-6-v2`), rodando localmente via
`sentence-transformers`. Ele recebe pares `(pergunta, chunk)` e devolve um score de relevância —
diferente do embedding, que compara vetores já prontos, o cross-encoder processa pergunta e chunk
*juntos*, capturando melhor a relação semântica entre os dois."""),
    code('''\
from sentence_transformers import CrossEncoder

cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def buscar_com_rerank(pergunta, top_n=4):
    candidatos = base_retriever.invoke(pergunta)
    pares = [(pergunta, doc.page_content) for doc in candidatos]
    scores = cross_encoder.predict(pares)

    candidatos_ordenados = sorted(
        zip(candidatos, scores), key=lambda x: x[1], reverse=True
    )
    return [doc for doc, score in candidatos_ordenados[:top_n]]

# Sanity check
docs_teste = buscar_com_rerank("Quem foi Antônio Conselheiro?")
print(f"Chunks retornados após rerank: {len(docs_teste)}")
print("--- Melhor chunk após rerank ---")
print(docs_teste[0].page_content[:500])
'''),
    md("## 6. Cadeia RAG (retrieval amplo + rerank + prompt + geração)"),
    code(PROMPT_TEMPLATE_CODE),
    code('''\
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

llm = ChatOpenAI(model=LLM_MODEL, temperature=0.2)

def format_docs(docs):
    return "\\n\\n---\\n\\n".join(d.page_content for d in docs)

def retrieve_and_rerank(pergunta):
    docs = buscar_com_rerank(pergunta, top_n=4)
    return format_docs(docs)

rerank_chain = (
    {"context": RunnableLambda(retrieve_and_rerank), "question": RunnableLambda(lambda x: x)}
    | RAG_PROMPT
    | llm
    | StrOutputParser()
)
'''),
    md("## 7. Perguntas do desafio"),
    code(CELL_QUESTIONS),
    md("## 8. Rodando o Rerank RAG nas 5 perguntas"),
    code(CELL_ANSWER_LOOP),
    code('''\
resultados_rerank = responder_perguntas(
    rerank_chain,
    QUESTOES,
    nome_estrategia="Rerank RAG",
    salvar_em="../resultados/rerank_rag_resultados.json",
)
'''),
    md("""## 9. Observações sobre o Rerank RAG

Pontos fortes:
- Maior precisão na seleção final dos chunks — o cross-encoder costuma corrigir casos em que a
  similaridade de embeddings trazia um chunk "quase relevante" no lugar do chunk certo.
- Boa relação custo/benefício: a busca inicial (barata) filtra o universo, e o rerank (mais caro) só
  processa poucos candidatos.

Limitações observadas:
- Adiciona latência extra (mais um modelo rodando a cada pergunta).
- A qualidade depende do cross-encoder escolhido; para domínios muito específicos (como um clássico
  literário do início do século XX) pode valer a pena testar outros modelos de rerank.

## 10. Comparação final entre as três abordagens

| Critério | Naive RAG | Parent RAG | Rerank RAG |
|---|---|---|---|
| Complexidade de implementação | Baixa | Média | Média |
| Latência por pergunta | Baixa | Baixa/Média | Média/Alta |
| Qualidade do contexto recuperado | Boa | Melhor (contexto mais amplo) | Melhor (mais preciso) |
| Custo de tokens no LLM | Baixo | Mais alto (chunks maiores) | Baixo (poucos chunks, bem escolhidos) |
| Indicado para | Provas de conceito, protótipos rápidos | Textos longos com ideias distribuídas em vários parágrafos | Quando a precisão da recuperação é crítica |

> Preencha esta tabela com as respostas reais que você obteve ao rodar os três notebooks — os resultados
> ficam salvos em `resultados/*.json` para facilitar a comparação lado a lado."""),
]

nbf.write(nb3, os.path.join(OUT_DIR, "03_rerank_rag.ipynb"))

print("Notebooks gerados com sucesso em", OUT_DIR)
