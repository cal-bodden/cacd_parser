# Plano: Busca Automática no Vault para Questões CACD

## Objetivo
Dado um item de prova, recuperar automaticamente os trechos das notas do vault
que tratam do mesmo tema. Output em arquivo separado.

## Arquitetura

```
vault_indexer.py          vault_search.py           cacd_parser.py (existente)
───────────────           ───────────────           ──────────────────────────
Indexa o vault   ──►  ChromaDB local  ◄──  Consulta por questão
(roda 1x / incremental)     (disco)        Gera arquivo de respostas
```

## Novo arquivo: `vault_indexer.py`

Responsável por indexar o vault. Roda standalone (`python vault_indexer.py`).

### O que faz:
1. Percorre recursivamente `/home/cal/Documents/CACD_Vault_2025/**/*.md`
2. Para cada arquivo `.md`:
   - Detecta a disciplina pela pasta pai (mapeamento pasta → disciplina canônica)
   - Quebra o conteúdo em chunks por seções `##` (ou `#` se não houver `##`)
   - Chunks muito grandes (>1000 tokens) são subdivididos por parágrafos
   - Chunks muito pequenos (<50 chars) são descartados
3. Cada chunk é armazenado com metadados:
   - `source_file`: caminho relativo no vault
   - `discipline`: disciplina canônica (reusa mapeamento do parser)
   - `section_title`: título da seção `##`
   - `content`: texto do chunk
4. Gera embeddings com `sentence-transformers/all-MiniLM-L6-v2` (~80MB, CPU ok)
5. Persiste no ChromaDB em `~/.cache/cacd_vault_index/`
6. Suporte a atualização incremental: compara mtime dos arquivos, re-indexa apenas os modificados

### Configuração:
```python
VAULT_DIR = Path("/home/cal/Documents/CACD_Vault_2025")
INDEX_DIR = Path.home() / ".cache" / "cacd_vault_index"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHUNK_MAX_TOKENS = 1000
CHUNK_MIN_CHARS = 50
```

### CLI:
```bash
python vault_indexer.py                    # indexação completa
python vault_indexer.py --reindex          # força re-indexação total
python vault_indexer.py --stats            # mostra estatísticas do índice
```

## Novo arquivo: `vault_search.py`

Módulo de busca. Importável pelo parser e usável standalone.

### Função principal:
```python
def search_vault(
    query: str,
    discipline: str | None = None,
    top_k: int = 5,
) -> list[VaultResult]:
    """Busca os chunks mais relevantes no vault indexado."""
```

### `VaultResult` dataclass:
```python
@dataclass
class VaultResult:
    content: str          # texto do chunk
    source_file: str      # caminho relativo no vault
    section_title: str    # título da seção
    discipline: str       # disciplina
    score: float          # similaridade (0-1)
```

### Lógica de busca:
1. Carrega o ChromaDB do disco
2. Gera embedding da query
3. Se `discipline` fornecida, filtra por metadado (reduz espaço de busca)
4. Retorna top_k resultados ordenados por similaridade

### CLI standalone:
```bash
python vault_search.py "Paz de Vestfália soberania"
python vault_search.py "princípio da legalidade" --discipline Direito --top-k 10
```

## Integração no `cacd_parser.py`

### Mudanças mínimas no parser:

1. **Nova flag** na configuração:
```python
VAULT_SEARCH_ENABLED = True  # False para rodar sem vault
```

2. **Após gerar todos os markdowns**, novo passo no `main()`:
```python
if VAULT_SEARCH_ENABLED:
    generate_vault_responses(all_questions, all_gabaritos, OUTPUT_DIR)
```

3. **Nova função** `generate_vault_responses()`:
   - Para cada questão + item, chama `vault_search.search_vault()`
   - Query = contexto da questão + texto do item
   - Filtra por disciplina da questão
   - Gera arquivo separado: `OUTPUT_DIR/vault_responses/TPS_{year}_{turno}_vault.md`

### Formato do output (`TPS_2024_manha_vault.md`):
```markdown
# Respostas do Vault — TPS 2024 Manhã

## Questão 1 — Política Internacional

### Item 1
> O tratado de Vestfália estabeleceu os princípios fundamentais da soberania...

**Gabarito: C**

**Notas relacionadas:**

1. **Vestfália e a ordem internacional** — `PI/vestfalia.md`
   > A Paz de Vestfália (1648) é considerada o marco fundador do sistema
   > internacional moderno, ao consagrar os princípios de soberania estatal
   > e não-intervenção...
   *(similaridade: 0.89)*

2. **Sistema de Estados** — `PI/sistema_estados.md`
   > O princípio de soberania, consolidado em 1648, implica que cada
   > Estado possui autoridade suprema sobre seu território...
   *(similaridade: 0.82)*

---

### Item 2
...
```

## Dependências

Adicionar ao ambiente virtual:
```bash
pip install sentence-transformers chromadb
```

- `sentence-transformers`: ~80MB modelo, roda em CPU
- `chromadb`: banco vetorial local, sem servidor

## Etapas de implementação

1. **`vault_indexer.py`** — indexação do vault
   - Leitura e chunking dos .md
   - Mapeamento pasta → disciplina
   - Geração de embeddings + persistência no ChromaDB
   - CLI com --reindex e --stats

2. **`vault_search.py`** — módulo de busca
   - Função `search_vault()` com filtro por disciplina
   - Dataclass `VaultResult`
   - CLI standalone para testes

3. **Integração no `cacd_parser.py`**
   - Flag `VAULT_SEARCH_ENABLED`
   - Função `generate_vault_responses()`
   - Geração do arquivo separado por prova

## Notas

- O modelo `all-MiniLM-L6-v2` entende português razoavelmente bem.
  Se a qualidade não for suficiente, podemos trocar por `multilingual-e5-base`
  (melhor em PT-BR, ~1GB).
- A indexação de 131MB de notas deve levar ~5-10 min na primeira vez.
  Depois, incremental é rápido.
- ChromaDB persiste em disco — não precisa re-indexar a cada execução.
