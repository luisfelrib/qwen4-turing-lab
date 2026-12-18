# Exploracao de KV Cache, Indexer QSA e Contexto 256K em 6 GB VRAM

Resumo pratico dos experimentos na **GTX 1660 SUPER 6 GB (SM 7.5)** com `Qwen4-35B-A3B-UD-IQ4_XS` (`ik_llama.cpp`) para resolver o dilema entre **contexto longo (128K–256K)** e **velocidade via ClassLRU** sem adicionar VRAM nem manter patches C++.

---

## 1. O gargalo original

Em 128K com o setup anterior (`-ctk q8_0 -ctv q8_0`, indexer padrao em `f16`):
- O buffer de KV + indexer consumia **1826.5 MiB** (pico total **4694 MiB**).
- Nao sobrava VRAM segura para o **ClassLRU** → decode ficava em **31.5 tok/s** (contra ~41 tok/s em 32K) e **256K** nao cabia na GPU.

---

## 2. O que testamos

### O que NAO compensou
- **Jogar o KV para a RAM (`-nkvo`)**: derrubou o decode em 128K de **31.27 → 19.61 tok/s**; mesmo religando o ClassLRU na VRAM liberada, ficou em **21.43 tok/s**. Manter o KV na GDDR6 e obrigatorio.

### As duas alavancas que funcionaram (so flags, zero patch C++)
1. **`-ictk q8_0` (descoberta no indexer QSA do Qwen4):** o `ik_llama.cpp` alocava o indexer K-cache (`cache_kr` + `cache_kp`) em **`f16` (400.8 MiB em 128K)**. Passar `-ictk q8_0` reduz para **212.9 MiB** (**-188 MiB**) preservando a precisao da selecao esparsa (`top_k = 2048`).
2. **`-ctk iq4_nl -ctv iq4_nl` (KV 4-bit nao-linear nas 10 camadas QSA):** reduz K+V de **1362.7 → 721.4 MiB** em 128K. Como **30 das 40 camadas sao Gated DeltaNet** (estado recorrente intacto) e o indexer segue em 8-bit, o impacto de qualidade foi zero nos testes de estresse.

**Economia total em 128K:** KV+indexer caiu de **1826.5 → 997.4 MiB** (**-829 MiB livres na VRAM**).

---

## 3. Resultados reais medidos (GTX 1660 SUPER 6 GB)

### Velocidade & VRAM (decode warm de 512 tokens)

| Configuracao | CTX | KV+Indexer | Pico VRAM | Decode | Ganho vs 128K anterior |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Anterior (`q8_0/q8_0`, indexer `f16`) | 128K | 1826.5 MiB | 4694 MiB | **31.54 tok/s** | baseline |
| `q6_0/q4_0 + -ictk q8_0` + ClassLRU 768 MiB | 128K | 1157.7 MiB | 4783 MiB | **36.88 tok/s** | **+16.9%** |
| `q4_0/q4_0 + -ictk q8_0` + ClassLRU 1024 MiB | 128K | 997.4 MiB | 4870 MiB | **37.88 tok/s** | **+20.1%** |
| **`iq4_nl/iq4_nl + -ictk q8_0` + ClassLRU 1024 MiB** | **128K** | **997.4 MiB** | **4868 MiB** | **37.92 tok/s** | **+20.2%** |
| **`iq4_nl/iq4_nl + -ictk q8_0` + ClassLRU 1280 MiB** | **128K** | **997.4 MiB** | **5124 MiB** | **39.28 tok/s** | **+24.5%** |
| **`iq4_nl/iq4_nl + -ictk q8_0` (sem ClassLRU)** | **256K** | **~1932 MiB** | **4883 MiB** | **31.55 tok/s** | **2× contexto na mesma GPU** |

### Validacao de qualidade & degradacao em contexto longo (`make quality-long`)

Para evitar falsos positivos de prompts curtos, criamos [scripts/long_context_suite.py](../scripts/long_context_suite.py) com 6 sondas sobre um dossie tecnico nao-repetitivo (muito alem da janela `top_k = 2048` do QSA): recall a 4% e 8%, 4 chaves distratoras quase identicas (precisao de K), mudanca temporal com RFC rejeitada, soma multi-hop de 3 fatos distantes (fidelidade de V) e debug cross-file.

| Configuracao | Suite curta (8) + 16.6K (6) | Estresse 66.1K (6 sondas) |
| :--- | :---: | :---: |
| Baseline `q8_0/q8_0` (`f16` indexer) | **14/14 (100%)** | — |
| `q6_0/q4_0 + -ictk q8_0` + LRU 768 | **14/14 (100%)** | — |
| `q4_0/q4_0 + -ictk q8_0` + LRU 1024 | **14/14 (100%)** | — |
| **`iq4_nl/iq4_nl + -ictk q8_0` + LRU 1024** | **14/14 (100%)** | **6/6 (100%)** *(151 tok/s prefill, 27.8 tok/s decode, pico 5021 MiB)* |

---

## 4. Como ficou integrado (1 escolha → melhor combo validado)

Em vez de expor micro-configuracoes de KV sujeitas a combinacoes quebradas, [scripts/run_safe.py](../scripts/run_safe.py) agora escolhe automaticamente o melhor combo validado para o contexto selecionado em `make config` / `/config`:

| Contexto | KV + Indexer automatico (GPU ≤ 8 GB) | ClassLRU automatico (1660 Super) | Perfil de uso |
| :---: | :--- | :---: | :--- |
| **32K** | `f16` + `-ictk q8_0` | **1024 MiB** | Maxima velocidade (~39–41 tok/s) |
| **64K** | `q8_0/q8_0` + `-ictk q8_0` | **1024 MiB** | Alta precisao + cache cheio |
| **128K** | `iq4_nl/iq4_nl` + `-ictk q8_0` | **768 MiB** | **Sweet spot** (~37–39 tok/s + 128K) |
| **256K** | `iq4_nl/iq4_nl` + `-ictk q8_0` | `0 MiB` | Contexto gigante na VRAM (~31.5 tok/s) |

---

## 5. Escalando para 12 GB VRAM (RTX 3060, SM 8.6, PCIe 4.0)

Com **12 GB de VRAM** (`> 8.5 GB`), [scripts/run_safe.py](../scripts/run_safe.py) remove a necessidade de comprimir o KV em 4-bit: **`32K` e `64K` rodam em `F16` puro** e **`128K` e `256K` rodam em `Q8_0` + `-ictk q8_0`**, ainda deixando **4.4–6.8 GB de VRAM livres para ClassLRU** across all 40 camadas (`--n-cpu-moe 40`, `cpu-share 0.92`):

| Configuracao (RTX 3060 12 GB, `TG=512`) | CTX | ClassLRU | Prefill | Decode | Pico VRAM | Qualidade |
| :--- | :---: | :---: | ---: | ---: | ---: | :---: |
| **`f16` puro** *(auto)* | **32K** | `6912 MiB` | `134.4 tok/s` | **54.55–55.98 tok/s** | `10,791 MiB` | — |
| **`f16` puro** *(auto)* | **64K** | `6144 MiB` | `134.7 tok/s` | **54.41 tok/s** | `10,806 MiB` | — |
| **`q8_0/q8_0` + `-ictk q8_0`** *(auto)* | **128K** | `6144 MiB` | `131.3 tok/s` *(277 @ 66K)* | **52.15–55.34 tok/s** *(46.8 @ 66K)* | `11,000 MiB` *(11,126 @ 66K)* | **8/8 + 6/6 @ 66.1K** |
| **`q8_0/q8_0` + `-ictk q8_0`** *(auto)* | **256K** | `4480 MiB` | `131.9 tok/s` | **52.04 tok/s** | `11,001 MiB` | — |
| `iq4_nl/iq4_nl` + `-ictk q8_0` *(opcional)* | 256K | `5760 MiB` | `126.6 tok/s` | 54.19 tok/s | `10,935 MiB` | — |

Em 256K na RTX 3060, trocar `Q8_0` por `IQ4_NL` ganha apenas `+4.1%` no decode (`52.04 → 54.19 tok/s`), por isso o perfil automatico mantem **`Q8_0` puro** em `128K` e `256K` com **>1.1 GB livres** pro monitor mesmo durante o prefill de **197K tokens** (`10,830 MiB` de pico real no mainline `llama.cpp`).

### Curva real de contexto cheio (`4K → 197K` em `256K Q8_0`, mainline `llama.cpp` + `-ub 2048`)

| Contexto preenchido (`alvo → real`) | Prefill | Decode (KV cheio) | Retencao vs 4K | Prefix Cache Hit | Codigo executavel | Recall | Pico VRAM |
| :--- | ---: | ---: | :---: | ---: | :---: | :---: | ---: |
| **4K** (`4,174 tok`) | `790.6 tok/s` | **`49.0 tok/s`** | `100.0%` | `2,126` | **PASS** | **OK** | `10,802 MiB` |
| **32K** (`32,845 tok`) | `950.7 tok/s` | **`48.9 tok/s`** | `99.9%` | `30,797` | **PASS** | **OK** | `10,802 MiB` |
| **64K** (`65,772 tok`) | `946.6 tok/s` | **`47.9 tok/s`** | `97.8%` | `63,724` | **PASS** | **OK** | `10,802 MiB` |
| **128K** (`131,511 tok`) | `923.4 tok/s` | **`45.8 tok/s`** | `93.5%` | `129,463` | **PASS** | **OK** | `10,830 MiB` |
| **192K** (`197,259 tok`) | **`893.8 tok/s`** | **`43.3 tok/s`** | **`88.4%`** | **`195,211` (99.0%)** | **PASS** | **OK** | `10,830 MiB` |

### Atalhos no dia a dia
- `make cli` — sobe com o contexto padrao salvo no `make config` / `/config`
- `make big-ctx` — sobe direto em **256K** no melhor combo validado (sem alterar o padrao salvo)
- `make fast-ctx` — sobe direto em **32K** com ClassLRU maximo (sem alterar o padrao salvo)
- `make quality-long LONG_TOKENS=16384` *(ou `65536`)* — testa degradacao em contexto longo
- `make quality-code` / `make context-curve` — roda 8 tarefas de coding executaveis e mede curva real de contexto cheio (`4K → 192K`)
