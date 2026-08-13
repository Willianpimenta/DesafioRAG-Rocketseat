# Desafio RAG — Os Sertões 📚🔎

Solução que fiz para o **Desafio RAG** (trilha "IA para Devs"): implementar três arquiteturas diferentes de
Retrieval-Augmented Generation e comparar como cada uma responde ao mesmo conjunto de perguntas sobre
*Os Sertões*, de Euclides da Cunha.

## O desafio

Construir três abordagens de RAG distintas, cada uma em seu próprio notebook, e usá-las para responder às
mesmas 5 perguntas sobre o livro:

1. Qual é a visão de Euclides da Cunha sobre o ambiente natural do sertão nordestino e como ele influencia a vida dos habitantes?
2. Quais são as principais características da população sertaneja descritas por Euclides da Cunha? Como ele relaciona essas características com o ambiente em que vivem?
3. Qual foi o contexto histórico e político que levou à Guerra de Canudos, segundo Euclides da Cunha?
4. Como Euclides da Cunha descreve a figura de Antônio Conselheiro e seu papel na Guerra de Canudos?
5. Quais são os principais aspectos da crítica social e política presentes em "Os Sertões"? Como esses aspectos refletem a visão do autor sobre o Brasil da época?

Livro utilizado: [Os Sertões (PDF)](https://fundar.org.br/wp-content/uploads/2021/06/os-sertoes.pdf)

## As três arquiteturas

| Notebook | Abordagem | Ideia central |
|---|---|---|
| [`01_naive_rag.ipynb`](notebooks/01_naive_rag.ipynb) | **Naive RAG** | Chunking simples de tamanho fixo + busca por similaridade de embeddings. Baseline. |
| [`02_parent_rag.ipynb`](notebooks/02_parent_rag.ipynb) | **Parent RAG** | Busca com chunks pequenos (precisão), mas devolve o chunk "pai" maior como contexto (mais informação para o LLM). |
| [`03_rerank_rag.ipynb`](notebooks/03_rerank_rag.ipynb) | **Rerank RAG** | Busca ampla por embeddings (top 15) + reordenação com cross-encoder para escolher os 4 melhores chunks. |

Cada notebook é independente (roda sozinho, baixa o PDF, indexa e responde as 5 perguntas), o que facilita
comparar as respostas lado a lado.

## Stack

- [LangChain](https://python.langchain.com/) para orquestração do pipeline de RAG
- [ChromaDB](https://www.trychroma.com/) como vector store
- OpenAI (`text-embedding-3-small` + `gpt-4o-mini`) para embeddings e geração — dá pra trocar por outro provider compatível com LangChain
- `sentence-transformers` (cross-encoder `ms-marco-MiniLM-L-6-v2`) para o reranking
- `pypdf` para extração de texto do PDF

## Como rodar

```bash
git clone <este-repo>
cd desafio-rag-os-sertoes
pip install -r requirements.txt
```

Depois é só abrir cada notebook (Jupyter ou Google Colab) e rodar célula a célula. Na primeira célula de
configuração ele vai pedir sua `OPENAI_API_KEY` (ou você pode exportar como variável de ambiente antes).

O PDF do livro é baixado automaticamente na primeira execução e salvo em `data/os-sertoes.pdf`.

As respostas de cada notebook ficam salvas em `resultados/*.json`, para facilitar a comparação entre as
três abordagens.

## Estrutura do repositório

```
desafio-rag-os-sertoes/
├── README.md
├── requirements.txt
├── build_notebooks.py        # script que gera os .ipynb (opcional, útil se eu quiser recriá-los)
├── data/                      # PDF baixado + índices vetoriais (gerado em runtime, git-ignored)
├── resultados/                # respostas de cada abordagem em JSON (gerado em runtime)
└── notebooks/
    ├── 01_naive_rag.ipynb
    ├── 02_parent_rag.ipynb
    └── 03_rerank_rag.ipynb
```

## Comparação das abordagens

| Critério | Naive RAG | Parent RAG | Rerank RAG |
|---|---|---|---|
| Complexidade de implementação | Baixa | Média | Média |
| Latência por pergunta | Baixa | Baixa/Média | Média/Alta |
| Qualidade do contexto recuperado | Boa | Melhor (contexto mais amplo) | Melhor (mais preciso) |
| Custo de tokens no LLM | Baixo | Mais alto (chunks maiores) | Baixo (poucos chunks bem escolhidos) |
| Indicado para | Protótipos rápidos | Textos longos com ideias distribuídas em vários parágrafos | Quando a precisão da recuperação é crítica |

## Referência

Esse desafio faz parte da trilha "IA para Devs" da Rocketseat. A proposta oficial e uma possível solução de
referência estão [aqui](https://github.com/rocketseat-education/ia-para-devs/tree/master/Desafio%20RAG).

---

Feito por [Willian Pimenta](https://github.com/willianpimenta) 🚀
