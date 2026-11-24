# Índice

- [1. Objetivo do Modelo](#1-objetivo-do-modelo)
- [2. Formulação Matemática](#2-formulação-matemática)
- [3. Conjuntos](#3-conjuntos)
- [5. Parâmetros](#5-parâmetros)
- [6. Variáveis de Decisão](#6-variáveis-de-decisão)
- [7. Função Objetivo](#7-função-objetivo)
- [8. Restrições](#8-restrições)
- [Formulação sem índice de veículo](#formulação-sem-índice-de-veículo)
- [Quebra de simetria entre veículos: VC + HC1](#quebra-de-simetria-entre-veículos-vc--hc1)
- [Desigualdades cumulativas de capacidade arredondada](#desigualdades-cumulativas-de-capacidade-arredondada)
- [Desigualdades lógicas de Coelho (15)-(17)](#desigualdades-lógicas-de-coelho-15-17)
- [Matheurística determinística configurável](#matheurística-determinística-configurável)
- [9. Fluxo do Modelo](#9-fluxo-do-modelo)
- [11. Correspondência Matemática ↔ Código](#11-correspondência-matemática--código)
- [15. Divergências Encontradas](#15-divergências-encontradas)
- [Checklist de Cobertura](#checklist-de-cobertura)

# 1. Objetivo do Modelo

## Problema resolvido

A formulação em LaTeX descreve um **Problema Integrado de Produção-Roteamento multiproduto e multiperíodo**. O modelo combina:

- dimensionamento de lotes na planta;
- gestão de estoques na planta e nos clientes;
- roteamento de veículos com capacidade limitada;
- atendimento de demanda por produto e por período.

Essa leitura vem do LaTeX e é consistente com o contexto descrito em `README.md` e com a classe `MultProductProdctionRoutingProblem` em `src/solvers/MultProductProdctionRoutingProblem.py`.

## Objetivo matemático

Pelo LaTeX, a função objetivo \eqref{eq:objective} minimiza uma combinação ponderada entre:

- um termo de penalização máxima, representado por `\lambda`;
- um termo agregado de desvios positivos normalizados por targets ajustados.

Operacionalmente, isso caracteriza uma formulação de **goal programming / epsilon-restrito normalizado** aplicada a cinco componentes de custo:

- setup de produção;
- produção;
- estoque;
- transporte fixo;
- transporte variável.

## Contexto de aplicação

Pelo `README.md`, o repositório trabalha com instâncias PRP organizadas em classes com diferentes perfis de custo:

- Classe I: instâncias padrão;
- Classe II: custo de produção elevado;
- Classe III: custo de transporte elevado;
- Classe IV: sem custo de estoque no cliente.

O `main.py` filtra a Classe IV e executa instâncias das pastas `DATA_PRP_5C`, `DATA_PRP_10C`, `DATA_PRP_20C` e `DATA_PRP_30C`.

## Hipóteses gerais

Obtidas do LaTeX:

- existe uma única planta indexada por `0`;
- clientes consomem demanda `d_{pit}` ao longo do horizonte;
- produção consome capacidade `B`;
- veículos têm capacidade `C`;
- cada cliente pode ser visitado no máximo uma vez por período;
- o fluxo de produto e o fluxo de veículos são usados para representar rotas e evitar subrotas.

Observadas na implementação:

- os conjuntos não são materializados como objetos; eles são implícitos por cardinalidades e laços `range(...)` em `src/solvers/MultProductProdctionRoutingProblem.py`;
- o modo configurado em `config/config.json` é monoobjetivo (`"multiobjective": false`); a chave permite selecionar programação por metas;
- pesos e valores de `alpha` são externos à instância e vêm de `constants.py`.

# 2. Formulação Matemática

## Visão geral

A formulação em LaTeX define:

- variáveis de produção `x_{pt}` e ativação `y_{pt}`;
- estoques `I_{pit}`;
- variáveis de roteamento binárias `z_{vikt}`;
- fluxos de produto por arco `r_{pvikt}`;
- entregas `q_{pvit}`;
- custos auxiliares por período `f_t^1, ..., f_t^5`;
- desvios positivos `p_t^j`, negativos `n_t^j` e penalização `\lambda`.
- uma variante equivalente pode eliminar `n_t^j` e manter apenas desigualdades para `p_t^j`.

## Estrutura conceitual

```mermaid
flowchart TD
    A["Produção na planta"] --> B["Estoque na planta"]
    B --> C["Expedição por veículo"]
    C --> D["Fluxo em arcos r_pvikt"]
    D --> E["Entrega q_pvit aos clientes"]
    E --> F["Estoque no cliente"]
    F --> G["Atendimento de demanda d_pit"]
    A --> H["Custos f_t^1 e f_t^2"]
    B --> I["Custo f_t^3"]
    C --> J["Custos f_t^4 e f_t^5"]
    H --> K["Goal programming por período"]
    I --> K
    J --> K
    K --> L["Função objetivo com lambda"]
```

## Leitura conjunta LaTeX + código

O núcleo matemático é implementado na classe `MultProductProdctionRoutingProblem` em `src/solvers/MultProductProdctionRoutingProblem.py`. A construção segue a ordem:

- criação das variáveis em `createDecisionVariables`;
- construção dos componentes de custo em `crateObjectiveFunction`;
- restrições de goal programming em `createGoalProgrammingRestrictions` e `createEpsilonRestricted`;
- restrições de balanço, capacidade e roteamento nos métodos `create...`.

Os dados da instância entram por `src/helpers/ReadPrpFile.py`. Os targets multiobjetivo entram por `src/helpers/TargetsLoader.py` e são associados à instância em `src/process/InstanceProcess.py`.

# 3. Conjuntos

Observação importante: no LaTeX os conjuntos aparecem simbolicamente; no código eles não são criados como estruturas nomeadas, mas sim como cardinalidades que dirigem laços `for`.

| Símbolo | Nome | Significado | Domínio matemático | Onde é criado no código | Onde é utilizado |
| --- | --- | --- | --- | --- | --- |
| `P` | Produtos | conjunto de itens | `p = 1, ..., P` | `src/helpers/ReadPrpFile.py` (`num_products`), copiado para `self.p` em `src/solvers/MultProductProdctionRoutingProblem.py` | todos os laços sobre produção, estoque, fluxo e entrega |
| `T` | Períodos | horizonte de planejamento | `t = 1, ..., T` | `src/helpers/ReadPrpFile.py` (`num_periods`), copiado para `self.t` | objetivo, estoques, capacidades, roteamento |
| `V` | Veículos | frota disponível | `v = 1, ..., V` | `src/helpers/ReadPrpFile.py` (`num_vehicles`), copiado para `self.v` | `Z`, `R`, `Q`, custos de transporte e restrições de rota |
| `N` | Clientes | conjunto de clientes sem a planta | `i = 1, ..., N` | `src/helpers/ReadPrpFile.py` (`num_customers`) | demanda `d_pit`; visitas; entregas; estoques de clientes |
| `K` | Nós | planta + clientes | `k = 0, ..., N` | inferido em `src/solvers/MultProductProdctionRoutingProblem.py` por `self.k = map["num_customers"] + 1` | arcos `Z` e `R`, conservação de fluxo |
| `I` | Locais / índice de nós | no LaTeX aparece tanto como clientes quanto como locais | ambíguo na formulação | inferido em `src/solvers/MultProductProdctionRoutingProblem.py` por `self.i = map["num_customers"] + 1` | estoques `I_{pit}`, balanços e custos de estoque |
| `J` | Componentes de objetivo | índice dos cinco custos auxiliares | `j = 1, ..., 5` | `self.j = 5` em `src/solvers/MultProductProdctionRoutingProblem.py` | desvios `positive`, `negative`, restrições de metas e de `lambda` |

## Observação sobre `I`, `N` e `K`

Há sobreposição de papéis na formulação:

- `N` representa clientes;
- `K` representa nós;
- `I` aparece em alguns pontos como clientes e em outros como locais.

No código, essa distinção é implementada da seguinte forma:

- `self.i = num_customers + 1`: índice de locais incluindo planta;
- `self.k = num_customers + 1`: índice de nós incluindo planta;
- clientes exclusivos são tratados por laços iniciando em `1`.

# 5. Parâmetros

| Parâmetro | Definição matemática | Interpretação | Origem dos dados | Como é calculado / carregado | Arquivos |
| --- | --- | --- | --- | --- | --- |
| `P` | número de produtos | cardinalidade do conjunto de itens | instância `.dat` | lido como `num_products` | `src/helpers/ReadPrpFile.py`, `src/solvers/MultProductProdctionRoutingProblem.py` |
| `T` | número de períodos | horizonte temporal | instância `.dat` | lido como `num_periods` | mesmos arquivos |
| `V` | número de veículos | tamanho da frota | instância `.dat` | lido como `num_vehicles` | mesmos arquivos |
| `K` | número de nós | planta + clientes | derivado | `num_customers + 1` | `src/solvers/MultProductProdctionRoutingProblem.py` |
| `N` | número de clientes | clientes sem a planta | instância `.dat` | lido como `num_customers` | `src/helpers/ReadPrpFile.py` |
| `B` | capacidade de produção | limite agregado de produção por período | instância `.dat` | lido na seção `B =` | `src/helpers/ReadPrpFile.py`, usado em `createPlantsMaximum` |
| `b_p` | tempo unitário de produção | consumo de capacidade por unidade produzida | instância `.dat` | lido na seção `b_p =` | `src/helpers/ReadPrpFile.py`, usado em `createPlantsMaximum` |
| `c_p` | custo unitário de produção | custo variável de produção | instância `.dat` | lido na seção `c_p =` | `src/helpers/ReadPrpFile.py`, usado em `crateObjectiveFunction` |
| `s_p` | custo de setup | custo fixo de ativar produção do item | instância `.dat` | lido na seção `s_p =` | `src/helpers/ReadPrpFile.py`, usado em `crateObjectiveFunction` |
| `M` | número grande | vinculação produção-setup | instância `.dat` | lido na seção `M =` | `src/helpers/ReadPrpFile.py`, usado em `createRelationshipBetweenProduction` |
| `M_p` | limite específico por produto | `min(M,` demanda total do produto `p` no horizonte`)` | calculado | usado no bound de produção por produto e período | `src/solvers/_solver_common.py` |
| `D^{\mathrm{restante}}_{p,t}` | demanda restante | demanda do produto `p` nos períodos `t,\ldots,T-1` | calculado | usado no bound de produção por período | `src/solvers/_solver_common.py` |
| `U_{pi}` | capacidade de estoque | limite superior de estoque por item e local | instância `.dat` | lido na seção `U_pi =` | `src/helpers/ReadPrpFile.py`, usado em `createDelimitMaximumCapacityItemsAtPlant` |
| `I_{pi0}` | estoque inicial | estoque inicial na planta e clientes | instância `.dat` | lido na seção `I_pi0 =` | `src/helpers/ReadPrpFile.py`, usado nos balanços de estoque |
| `h_{pi}` | custo unitário de estoque | custo de manter item em estoque por local | instância `.dat` | lido na seção `h_pi =` | `src/helpers/ReadPrpFile.py`, usado em `crateObjectiveFunction` |
| `C` | capacidade do veículo | limite de carga por arco/veículo | instância `.dat` | lido na seção `C =` | `src/helpers/ReadPrpFile.py`, usado em `createVehicleLoadCapacityDelimited` |
| `f` | custo fixo de transporte | custo de ativar saída de veículo da planta | instância `.dat` | lido na seção `f =` | `src/helpers/ReadPrpFile.py`, usado em `crateObjectiveFunction` |
| `a_{ik}` | custo de transporte no arco | custo variável de deslocamento entre nós | instância `.dat` | lido na seção `a_ik =` | `src/helpers/ReadPrpFile.py`, usado em `crateObjectiveFunction` |
| `d_{pit}` | demanda | consumo do produto `p` no cliente `i` e período `t` | instância `.dat` | lido na seção `d_pit =` | `src/helpers/ReadPrpFile.py`, usado em `creteInventoryBalancingInventoryCustomers` |
| `\overline Q_{pit}` | limite de entrega | `min(C, U_{pi}+d_{pit})` para clientes | calculado | liga `Q` ao indicador de visita expresso por `Z` | `src/solvers/_solver_common.py` |
| `\alpha` | peso da função objetivo | equilíbrio entre `\lambda` e desvios normalizados | experimento computacional | fornecido por `constants.py` (`ALPHA = [0.01, 0.99]`) e repassado por `WorkerProcess` | `constants.py`, `src/process/WorkerProcess.py`, `src/process/InstanceProcess.py`, `src/solvers/MultProductProdctionRoutingProblem.py` |
| `v_t^j` | peso do objetivo `j` no período `t` | ponderação dos desvios por componente | formulação LaTeX | no código aparece como vetor `weight[j]`, sem dependência temporal explícita | `constants.py`, `src/process/WorkerProcess.py`, `src/solvers/MultProductProdctionRoutingProblem.py` |
| `b_t^j` | target original | meta periódica para cada componente de custo | arquivo externo `targets.xlsx` | carregado por instância em `load_targets_by_file` | `src/helpers/TargetsLoader.py`, `src/process/InstanceProcess.py` |
| `\overline{b}_t^j` | target ajustado | target usado para evitar divisão por zero | calculado | ajustado em `_adjust_targets` | `src/solvers/MultProductProdctionRoutingProblem.py` |
| `WEIGHTS` | vetor de pesos experimentais | parametrização externa da priorização entre `f^1` a `f^5` | código | definido em `constants.py` e iterado em `run_parallel` | `constants.py`, `src/process/WorkerProcess.py` |

## Origem dos targets

Observado no código:

- `targets.xlsx` é carregado por `src/helpers/TargetsLoader.py`;
- os registros são indexados por arquivo de instância;
- `src/process/InstanceProcess.py` injeta a lista de targets em `data["targets"]`;
- `src/process/PostProcessingProcess.py` pode gerar `targets.xlsx` a partir de resultados anteriores via combinação ideal/nadir com fator `0.3`.

Isso não está presente na formulação LaTeX como processo computacional, apenas como parâmetros `b_t^j` e `\overline{b}_t^j`.

### Geração de targets por face ótima (`target_generation`)

`generate_targets.py` (em cluster, `script_targets.sh`) gera `out/target/targets.xlsx` a partir do bloco `target_generation` de `config/config.json`; a lógica está em `src/process/TargetGenerationProcess.py` e `src/helpers/FaceNadirTargets.py`. O `build_target` antigo de `PostProcessingProcess` continua disponível e não foi alterado.

**Modelo.** O LP é o da construção de targets (`postprocessing.build_target` com relaxação): o próprio `solver()` monta e relaxa o modelo, com `solver.aggregate_vehicles = true` e `solver.symmetric_routes = true` (ver "Rotas não direcionadas"). As cinco execuções monoobjetivo usam `weights` (padrão: vetores unitários de `constants.WEIGHTS_TARGET`) e minimizam `\sum_t f_t^k`; a função `f_t^j` é reconstruída sobre as variáveis do modelo relaxado e o ótimo de `f^k` precisa coincidir com o valor relaxado devolvido pelo solver, senão a geração falha. `optimize_f1` não vale aqui: `f^1` tem sua própria execução e seu `f1_target`.

**Limite de tempo.** `target_generation.lp.time_limit` (padrão 1800 s) é o `timelimit` do CPLEX em *cada* resolução de PL, inclusive a primeira. Um PL que o atinge faz a instância falhar (`LP excedeu o limite de tempo`), sem tentar outro algoritmo, porque cada tentativa gastaria o limite inteiro de novo; as instâncias concluídas ficam em `work/` e o job reenviado continua a partir delas. O valor entra no fingerprint. Uma instância de 20C (PRP1_S1) resolve todos os seus PLs em cerca de 320 s com 1 thread, então o limite só protege contra um PL que não termina.

**Ideal.** `\underline{f}_t^j = \min_k f_t^j(x^{k})`, onde `x^{k}` é o vértice devolvido ao minimizar `f^k`: o mínimo por período entre as cinco execuções (definição do método). Esse valor depende do vértice, por isso o algoritmo do LP é fixado em `lp.algorithm` (padrão: simplex dual, `threads = 1`) e a versão do CPLEX é registrada. Em 5C e 10C, trocar dual por primal mudou o ideal de algum período em 22% a 42%; repetir a mesma configuração no mesmo ambiente devolveu o mesmo ideal bit a bit. O ideal é reproduzível dado o ambiente, não é único.

**Nadir** (`nadir.method`):

- `face` (padrão): para cada objetivo `k` calcula-se o ótimo isolado `z_k` e a face ótima `F_k = \{ x : \sum_t f_t^k(x) \le z_k (1+\varepsilon) + \varepsilon \}` com `\varepsilon =` `nadir.epsilon` (padrão `10^{-6}`). Então `\overline{f}_t^j = \max\big(\underline{f}_t^j,\ \max_{k \ne j} \min_{x \in F_k} f_t^j(x)\big)`. São `5 + 20T` LPs por instância. O mínimo de um LP tem valor único: o termo da face não depende do vértice nem do algoritmo (diferença de ordem `10^{-10}` entre dual e primal), e não há ordem de prioridade entre objetivos. O nadir final herda a dependência do ideal nos pares em que o `\max` escolhe o ideal (17% a 20% dos pares em 5C/10C testadas).
- `runs_max`: máximo por período entre os mesmos cinco vértices, como o `build_target` antigo; resolve apenas 5 LPs.

**Target.** `b_t^j = \underline{f}_t^j + \text{factor}\,(\overline{f}_t^j - \underline{f}_t^j)`, com `factor = 0{,}3` (de outro artigo que aplicou esta metodologia; não é fixo e a justificativa por análise de sensibilidade está pendente).

**Sensibilidade a `\varepsilon`.** O nadir por face depende de `\varepsilon`: a folga em `f^k` compra redução em outro objetivo. Medido em `PRP10_C5_P3_V1_T6_S1`, `PRP10_C10_P5_V2_T6_S1` e `PRP10_C20_P8_V5_T12_S1` (nadir com `\varepsilon` alterado contra `10^{-6}`, diferença relativa por (objetivo, período)):

| `\varepsilon` | mediana | máximo (5C / 10C / 20C) |
| --- | --- | --- |
| `10^{-7}` | `10^{-5}` | 5,2% / 2,2% / 18,5% |
| `10^{-5}` | `10^{-4}` | 17,9% / 9,4% / 11,4% |
| `10^{-4}` | — | 69,6% / 18,6% / — |
| `10^{-8}` | — | 5,7% / 2,5% / — |

Quase todas as células são estáveis; poucas mudam muito. `10^{-8}` fica abaixo da tolerância de viabilidade do CPLEX (`10^{-6}`) e não define uma face numericamente distinta de `10^{-7}`. `\varepsilon` é parâmetro do experimento, fica na configuração registrada em `targets_state.json`. Uma instância 20C leva cerca de 314 s (um processo, 1 thread, `5 + 20T = 245` LPs); 5C leva 0,3 s e 10C 1,3 s.

**Saídas e proveniência.** `targets.xlsx` tem apenas `file`, `time`, `f{j}_ideal`, `f{j}_nadir` e `f{j}_target`, as colunas usadas pelo pipeline. A proveniência não entra no xlsx: `targets_state.json`, na mesma pasta, guarda a configuração resolvida, o fingerprint (sha256 sem `workers` e `logging`), o commit git, as instâncias, as tarefas esperadas e encontradas e o sha256 do `targets.xlsx`. Os resultados por instância ficam em `work/`. Se a pasta não tem estado, ou tem outro fingerprint, ela é movida para `<pasta>.stale-<timestamp>` e nada é apagado; com o mesmo fingerprint uma execução interrompida continua do que já está em `work/`.

**Escopo.** `instance.files` do bloco (padrão: 5C, 10C e 20C) com `PRP` de 1 a 30 (`is_supported_prp_file`): 451 instâncias. As linhas de 30C e de `PRP` acima de 30 do `targets.xlsx` anterior não são regeradas; elas ficam apenas na pasta `.stale-<timestamp>`.

Consequências que permanecem: a soma dos targets de `f^1` e `f^4` fica abaixo do mínimo atingível (o ideal por período é um ponto utópico) e impõe um piso a `\lambda`, igual na solução e no limite; targets iguais a zero continuam tratados por `\overline{b}_t^j` (ver "Ajuste de targets nulos"). Mudar o nadir, o fator ou o modelo de rotas altera a escala da FO: resultados com targets diferentes não são comparáveis entre si.

# 6. Variáveis de Decisão

| Variável | Domínio no LaTeX | Domínio observado no código | Significado | Arquivo onde é criada |
| --- | --- | --- | --- | --- |
| `x_{pt}` | `x_{pt} \ge 0` | contínua não negativa (`continuous_var_dict`) | quantidade produzida do item `p` no período `t` | `src/solvers/MultProductProdctionRoutingProblem.py`, `createDecisionVariables` |
| `y_{pt}` | binária | binária | ativa produção/setup do item `p` no período `t` | mesmo arquivo |
| `I_{pit}` | `I_{pit} \ge 0` | contínua não negativa (`continuous_var_dict`) | estoque do item `p` no local `i` ao final do período `t` | mesmo arquivo |
| `z_{vikt}` | binária | binária | uso do arco `(i,k)` pelo veículo `v` no período `t` | mesmo arquivo |
| `r_{pvikt}` | `r_{pvikt} \ge 0` | contínua não negativa (`continuous_var_dict`) | fluxo do item `p` no arco `(i,k)` do veículo `v` no período `t` | mesmo arquivo |
| `q_{pvit}` | `q_{pvit} \ge 0` | contínua não negativa (`continuous_var_dict`) | quantidade entregue do item `p` pelo veículo `v` ao cliente/local `i` no período `t` | mesmo arquivo |
| `f_t^1` | auxiliar | expressão linear | custo auxiliar periódico | construído em `crateObjectiveFunction` |
| `f_t^2` | auxiliar | expressão linear | custo auxiliar periódico | construído em `crateObjectiveFunction` |
| `f_t^3` | auxiliar | expressão linear | custo auxiliar periódico | construído em `crateObjectiveFunction` |
| `f_t^4` | auxiliar | expressão linear | custo auxiliar periódico | construído em `crateObjectiveFunction` |
| `f_t^5` | auxiliar | expressão linear | custo auxiliar periódico | construído em `crateObjectiveFunction` |
| `n_t^j` | contínua opcional | criada somente quando `positive_only_deviations=false` | desvio negativo do objetivo `j` no período `t` | `createDecisionVariables` |
| `p_t^j` | contínua implícita | contínua (`continuous_var_dict`) | desvio positivo do objetivo `j` no período `t` | `createDecisionVariables` |
| `\lambda` | contínua | contínua (`continuous_var_dict`) | variável de penalização máxima | `createDecisionVariables` |

## Observação importante

No código, as variáveis `x`, `I`, `r` e `q` são contínuas e não negativas. Por
padrão, `positive_only_deviations=true`, portanto `n_t^j` não é criada; ela só
aparece na variante legada quando a opção é explicitamente desativada.

# 7. Função Objetivo

## Objetivo matemático

Pelo LaTeX, a função objetivo \eqref{eq:objective} é:

`\min \alpha \lambda + (1-\alpha)\sum_t \sum_j \frac{v_t^j p_t^j}{\overline{b}_t^j}`

Interpretação:

- `\lambda` controla o pior desvio normalizado;
- `p_t^j` representa excesso positivo em relação à meta `b_t^j`;
- a normalização por `\overline{b}_t^j` evita distorções de escala entre componentes;
- `\alpha` regula o compromisso entre minimax e soma ponderada dos desvios.

## Escala do objetivo entregue ao CPLEX

O custo marginal de uma variável de decisão no objetivo multiobjetivo é da ordem de `(1-\alpha)\, v_t^j\, c / \overline{b}_t^j`, onde `c` é o custo unitário do componente `j`. Para `\alpha = 0{,}99` e pesos `0{,}2` os coeficientes de `p_t^j` vão de `2\times 10^{-10}` a `1{,}1\times 10^{-5}` (mediana `5\times 10^{-8}`) nas instâncias de 20 clientes, e de `1{,}4\times 10^{-10}` a `1{,}2\times 10^{-5}` nas de 30 clientes. Os custos reduzidos das variáveis `x`, `y`, `I`, `z` ficam abaixo da tolerância de otimalidade do CPLEX (`10^{-6}`), e o simplex (dual ou primal) pode parar antes do ótimo do LP. Medido nas relaxações lineares do modelo agregado, `\alpha = 0{,}99`:

| Instância | LP exato (barrier) | dual simplex, sem escala | primal, sem escala |
| --- | --- | --- | --- |
| PRP13 C20 S4 | 0,11618 | 0,12067 (+3,9%) | 0,12270 (+5,6%) |
| PRP10 C20 S2 | 0,08964 | 0,09830 (+9,7%) | 0,09624 (+7,4%) |
| PRP19 C30 S4 | 0,07683 | 0,08259 (+7,5%) | 0,08445 (+9,9%) |

Como o limite inferior do MIP nasce dessas relaxações, o limite reportado ficava acima do valor válido.

A formulação não muda. A implementação multiplica a expressão do objetivo multiobjetivo por `K = solver.objective_scale` apenas dentro do CPLEX:

`\min K\left[\alpha \lambda + (1-\alpha)\sum_t \sum_j \frac{v_t^j p_t^j}{\overline{b}_t^j}\right]`

e divide por `K` todo valor de objetivo ou limite lido de volta (`FO`, `objBound`, `relaxedModelObjVal`, telemetria de limite e de incumbente, estágios da matheurística). `FO`, limite inferior e gap são reportados na mesma unidade de antes; o gap relativo não depende de `K`. O fator só vale no ramo multiobjetivo: `build_target`, objetivo único e a melhoria de rota por transporte não são escalados. Com `K = 10^4`, dual, primal e barrier concordam com diferença relativa de até `3\times 10^{-6}` nas três instâncias acima, e com `K \ge 10^5` coincidem em todos os dígitos medidos (7 casas); o valor configurado em `config/config.json` é `10^5`. O padrão em `config/config.py` é `1.0`, que preserva o comportamento anterior.

Uma troca de variável `q = p / \overline{b}` (desvio adimensional) foi testada e descartada: ela leva os coeficientes do objetivo para `[0{,}002;\ 0{,}99]`, mas não muda o custo reduzido das variáveis de decisão e o dual simplex continuou inexato (S4: 0,11995; S2: 0,09806).

## Componentes de custo auxiliares

Pelo LaTeX:

| Símbolo | Interpretação | Equação |
| --- | --- | --- |
| `f_t^1` | custo total de produção | \eqref{eq:f1} |
| `f_t^2` | custo total de setup | \eqref{eq:f2} |
| `f_t^3` | custo total de estoque | \eqref{eq:f3} |
| `f_t^4` | custo fixo de transporte | \eqref{eq:f4} |
| `f_t^5` | custo variável de transporte | \eqref{eq:f5} |

## Implementação observada

### Domínio dos arcos de roteamento

As variáveis de arco de rota `Z_{v,i,k,t}` e de fluxo `R_{p,v,i,k,t}`
devem existir somente para pares de nós distintos (`i != k`). Laços
diagonais não representam deslocamento, não participam das restrições de
capacidade ou custo e não devem ampliar o modelo MIP.

O contrato de saída permanece matricial: a extração de `Z` e `R` continua
emitindo as posições diagonais como `0`, e um MIP start que contenha essas
posições deve ignorá-las ao ser carregado.

Em `src/solvers/MultProductProdctionRoutingProblem.py`, `crateObjectiveFunction` constrói:

- `self.f1`: `sum(c_p[p] * X_p_t[p,t])` por período;
- `self.f2`: `sum(s_p[p] * Y_p_t[p,t])` por período;
- `self.f3`: `sum(h_p_i[p][i] * I_p_i_t[p,i,t])` por período;
- `self.f4`: `sum(f * Z_v_i_k_t[v,0,k,t])` por período;
- `self.f5`: `sum(a_i_k[i][k] * Z_v_i_k_t[v,i,k,t])` por período com `i != k`.

Logo, no código:

- `f1 = custo de produção`;
- `f2 = custo de setup`;
- `f3 = custo de estoque`;
- `f4 = custo fixo de transporte`;
- `f5 = custo variável de transporte`.

Essa associação coincide com a formulação LaTeX atual: `f^1_t` é produção e
`f^2_t` é setup.

## Termos implementados

| Termo | Interpretação operacional | Implementação |
| --- | --- | --- |
| `self.f1` | custo de produção | `crateObjectiveFunction` em `src/solvers/MultProductProdctionRoutingProblem.py` |
| `self.f2` | custo de setup | mesmo método |
| `self.f3` | custo de estoque | mesmo método |
| `self.f4` | custo fixo de transporte | mesmo método |
| `self.f5` | custo variável de transporte | mesmo método |
| `self.positive[j,t]` | desvio positivo por meta | `createDecisionVariables`, `createGoalProgrammingRestrictions` |
| `self.lambda_` | penalização máxima | `createDecisionVariables`, `createEpsilonRestricted` |

## Múltiplos modos de objetivo observados

O código possui três caminhos:

| Modo | Condição | Implementação |
| --- | --- | --- |
| construção de targets | `postprocessing.build_target = true` | minimiza soma ponderada direta dos custos |
| multiobjetivo | `solver.multiobjective = true` | minimiza expressão com `lambda`, desvios positivos e targets, multiplicada por `solver.objective_scale` dentro do CPLEX |
| singleobjective | caso contrário | minimiza combinação simples dos cinco custos |

Arquivos:

- `config/config.json`
- `src/solvers/MultProductProdctionRoutingProblem.py`

O LaTeX descreve as duas variantes. A chave `solver.multiobjective` seleciona a função correspondente, inclusive na etapa restrita da matheurística.

# 8. Restrições

## Restrição 1: Definição de `f_t^1`

### Equação

LaTeX \eqref{eq:f2}: `f_t^2 = \sum_p s_p y_{pt}`

### Interpretação

Calcula o custo total de setup no período.

### Arquivo onde é implementada

Como expressão em `crateObjectiveFunction` de `src/solvers/MultProductProdctionRoutingProblem.py`.

## Restrição 2: Definição de `f_t^2`

### Equação

LaTeX \eqref{eq:f1}: `f_t^1 = \sum_p c_p x_{pt}`

### Interpretação

Calcula o custo total de produção no período.

### Arquivo onde é implementada

Como expressão em `crateObjectiveFunction` de `src/solvers/MultProductProdctionRoutingProblem.py`.

## Restrição 3: Definição de `f_t^3`

### Equação

LaTeX \eqref{eq:f3}: `f_t^3 = \sum_p \sum_i h_{pi} I_{pit}`

### Interpretação

Calcula o custo total de estoque no período.

### Arquivo onde é implementada

Como expressão em `crateObjectiveFunction` de `src/solvers/MultProductProdctionRoutingProblem.py`.

## Restrição 4: Definição de `f_t^4`

### Equação

LaTeX \eqref{eq:f4}: `f_t^4 = \sum_v \sum_k f z_{v0kt}`

### Interpretação

Calcula o custo fixo total de transporte associado ao uso do veículo saindo da planta.

### Arquivo onde é implementada

Como expressão em `crateObjectiveFunction` de `src/solvers/MultProductProdctionRoutingProblem.py`.

## Restrição 5: Definição de `f_t^5`

### Equação

LaTeX \eqref{eq:f5}: `f_t^5 = \sum_v \sum_k \sum_{i \ne k} a_{ik} z_{vikt}`

### Interpretação

Calcula o custo variável total de deslocamento no período.

### Arquivo onde é implementada

Como expressão em `crateObjectiveFunction` de `src/solvers/MultProductProdctionRoutingProblem.py`.

## Restrição 6: Limite superior por `\lambda`

### Equação

LaTeX \eqref{eq:lambda}: `\frac{w_j p_t^j}{\widetilde{b}_t^j} \le \lambda \quad \forall j,t`

### Interpretação

Garante que `\lambda` majorize os desvios positivos normalizados.

### Arquivo onde é implementada

`createEpsilonRestricted` em `src/solvers/MultProductProdctionRoutingProblem.py`.

Observação: no código a forma é `weight[j] * positive[j,t] <= lambda * new_targets[t]["f*_target"]`.

## Restrição 7: Balanço dos desvios

### Equação

LaTeX \eqref{eq:deviation-balance}: `f_t^j + n_t^j - p_t^j = b_t^j \quad \forall j,t`

### Interpretação

Relaciona o valor do componente de custo com o target e seus desvios positivos e negativos.

### Arquivo onde é implementada

`createGoalProgrammingRestrictions` em `src/solvers/MultProductProdctionRoutingProblem.py`.

### Variante sem `n_t^j`

Quando `solver.goal_programming.positive_only_deviations = true`, o código
usa a formulação projetada equivalente:

`p_t^j \ge f_t^j - b_t^j, \quad p_t^j \ge 0`

Como `p_t^j` aparece com coeficiente positivo na função objetivo e `n_t^j`
não é penalizado, essa variante produz o mesmo menor valor possível de
`p_t^j` sem criar as variáveis de desvio negativo. O modo padrão é
`true`, conforme `config/config.json`; a formulação legada pode ser reativada
explicitamente com `false`.

## Construção dos targets com o modelo inteiro

Durante `postprocessing.build_target = true`, o código pode construir os
targets usando o modelo MIP inteiro com
`relaxed_solution.target_use_relaxation = false`. Quando essa opção é
`true`, preserva-se o comportamento legado: o modelo é substituído por sua
relaxação linear antes da resolução usada para gerar os valores de `f1` a
`f5`. A opção nova permanece `true` por padrão para não alterar execuções
existentes; o benchmark com target inteiro a desativa explicitamente.

## Telemetria do bound na raiz

Quando a telemetria está habilitada, a callback MIP registra a evolução do
melhor bound durante a resolução. Cada evento contém tempo, `best_bound`,
incumbente, gap, nós processados, nós restantes e um indicador
`is_root`. Com `node_count = 0` e `nodes_remaining = 1`, os eventos mostram
que o CPLEX ainda está no nó raiz. O intervalo padrão de amostragem é de um
segundo e pode ser ajustado por
`solver.telemetry.bound_progress_interval_seconds`.

## Observação numérica sobre a escala do objetivo

Na variante multiobjetivo, o coeficiente de `p_t^j` no objetivo é `(1-alpha) w_j / b̃_t^j`, da ordem de `1e-9` quando o target é da ordem de `1e6`. Esse valor fica abaixo da tolerância de otimalidade padrão do CPLEX (`1e-6`). Na instância `PRP13_C20_P8_V5_T12_S4` com bounds fortalecidos, o simplex dual sem escala retornou LP `0,1220` (modelo agregado) e `0,1211` (indexado), contra o ótimo `0,11618` obtido com o objetivo multiplicado por `1e3` ou mais (simplex dual e barrier concordam). Sem a escala, valores de LP e de bound acima do ótimo podem aparecer. Multiplicar o objetivo por uma constante não altera o ótimo; essa escala ainda não é aplicada pelo modelo.

## Restrição 8: Balanço de estoque na planta

### Equação

LaTeX \eqref{eq:plant-balance}: `x_{pt} + I_{p0,t-1} - \sum_v \sum_i q_{pvit} = I_{p0t}`

### Interpretação

Produção mais estoque anterior menos entregas no período resulta no estoque final da planta.

### Arquivo onde é implementada

`createEstablishInvetoryBalanceAtPlant` em `src/solvers/MultProductProdctionRoutingProblem.py`.

## Restrição 9: Balanço de estoque no cliente

### Equação

LaTeX \eqref{eq:customer-balance}: `\sum_v q_{pvit} + I_{pi,t-1} - d_{pit} = I_{pit}`

### Interpretação

Entregas mais estoque anterior menos demanda definem o estoque final do cliente.

### Arquivo onde é implementada

`creteInventoryBalancingInventoryCustomers` em `src/solvers/MultProductProdctionRoutingProblem.py`.

## Restrição 10: Capacidade de produção

### Equação

LaTeX \eqref{eq:production-capacity}: `\sum_p b_p x_{pt} \le B`

### Interpretação

Limita o esforço total de produção em cada período.

### Arquivo onde é implementada

`createPlantsMaximum` em `src/solvers/MultProductProdctionRoutingProblem.py`.

## Restrição 11: Ativação de setup

### Equação

O modelo usa o bound específico de produto e período:

`x_{pt} <= U^X_{pt} y_{pt}`

com

`U^X_{pt} = min(M_p, B/b_p, D^{restante}_{p,t})`,

`M_p = min(M, sum_{tau=0..T-1} sum_i d_{pi tau})` e
`D^{restante}_{p,t} = sum_{tau=t..T-1} sum_i d_{pi tau}`.

### Interpretação

Só permite produção positiva quando a variável binária de ativação está ligada
e evita que o relaxamento use o Big-M global quando a capacidade física ou a
demanda restante fornecem um limite menor.

### Arquivo onde é implementada

`createRelationshipBetweenProduction` em `src/solvers/MultProductProdctionRoutingProblem.py`.

## Restrição 12: Capacidade de estoque

### Equação

O limite é apertado por um bound de alcançabilidade:

`I_{pit} <= U^I_{pit}`

Para a planta, `U^I_{p0t}` usa o estoque inicial mais a produção acumulada
limitada por `U^X_{ps}`. Para um cliente `i`, usa:

`U^I_{pit} = max(0, min(U_{pi}, I_{pi0} + sum_{s=0..t} (qbar_{pis} - d_{pis})))`,

onde `qbar_{pis}=min(C,U_{pi}+d_{pis})`. Não há fator `V`: cada cliente pode
ser visitado por no máximo um veículo no período, e a conservação de fluxo da
rota iguala, para cada veículo, os arcos que entram e saem do cliente. Assim,
somando os limites `Q_{pvit} <= qbar_{pit} * visit_{vit}` entre veículos,
obtém-se `sum_v Q_{pvit} <= qbar_{pit}`. Somando o balanço de estoque do
cliente até `t`, subtrai-se a demanda acumulada. O limite original `U_{pi}`
continua embutido no mínimo; o resultado numérico é protegido contra limites
negativos, pois `I` já é não negativa.

### Interpretação

Impõe limite superior de armazenamento por item e local.

### Arquivo onde é implementada

`createDelimitMaximumCapacityItemsAtPlant` em `src/solvers/MultProductProdctionRoutingProblem.py`.

### Controle experimental dos bounds apertados

O uso dos bounds específicos de produção e estoque é controlado por
`solver.strengthened_bounds`, definido em `config/config.json` e ativado por
padrão (`true`). Quando ativado, a formulação usa `U^X_{pt}` e `U^I_{pit}`
calculados a partir da capacidade, da demanda restante e da alcançabilidade do
estoque. Quando desativado (`false`), a formulação usa o Big-M global `M` no
vínculo de produção e o limite original `U_{pi}` no estoque.

O mesmo controle é repassado à construção das partículas da heurística, que
deixa de aplicar o bound específico de produção quando o flag está desligado.
Esse parâmetro não desativa o PL auxiliar de dimensionamento de lotes do PSO:
os bounds relaxados desse PL continuam configurados separadamente por
`solver.pso.lot_sizing_bounds`.

Assim, uma execução completa sem a formulação apertada pode ser feita com:

```json
"solver": {
  "strengthened_bounds": false
}
```

O valor explícito `strengthened_bounds` já presente em um mapa de dados, como
nos cenários de ablação, tem precedência sobre o valor central da configuração.

## Modelo de dimensionamento sem roteamento para bounds do PSO

O PSO utiliza um PL auxiliar de dimensionamento de lotes, implementado em
`src/solvers/LotSizingRelaxation.py`. Esse PL contém somente as variáveis
contínuas e não negativas `X`, `I` e `Q`, e as restrições 8, 9, 10 e 12.
Além delas, o modelo de dimensionamento inclui uma aproximação da restrição 15, sem as
variáveis de arco `R` e `Z`:

`sum_i sum_p Q[p,v,i,t] <= C` para cada veículo `v` e período `t`.

As restrições de setup e roteamento não fazem parte desse relaxamento.

São resolvidos somente dois PLs globais:

- `min sum(Q[p,v,i,t])`, para clientes `i != 0`, gerando o limite inferior
  agregado `lower`;
- `max sum(Q[p,v,i,t])`, com as restrições adicionais
  `X[p,t] >= lower_solution['X'][p,t]` e
  `Q[p,v,i,t] >= lower_solution['Q'][p,v,i,t]`, gerando `upper`.

O retorno também contém as soluções `lower_solution` e `upper_solution` dos
dois PLs. As matrizes `lower_solution['X']` e `upper_solution['X']` são
extraídas pelo PSO e aplicadas como os bounds `LB[p,t]` e `UB[p,t]` da
heurística; o mesmo acontece com `lower_solution['Q']` e
`upper_solution['Q']` para orientar as entregas. Os valores escalares `lower`
e `upper` permanecem disponíveis como limites agregados para avaliação. Quando
solicitado, `base` referencia a solução do PL que minimiza a soma.

As quantidades `X/I/Q` desse dimensionamento são contínuas, assim como
`X/I/R/Q` no modelo completo e nos estados/reparos do PSO. A chave legada
`solver.pso.lot_sizing_bounds.integer_variables` é aceita e normalizada para
`false`; ela não torna mais as quantidades inteiras. O limite de tempo é configurado
por `solver.pso.lot_sizing_bounds.time_limit` e, no experimento atual, está
definido como 1 segundo por modelo.

Durante o PSO, cada partícula mantém apenas `X`, `Y`, `I`, `Q`, atribuições e
rotas. As variáveis `R` e `Z` do modelo completo são materializadas a partir
das rotas somente para auditoria, solução final e warm start. Essa
representação não altera as equações do modelo completo; evita apenas criar e
validar os tensores densos para todas as partículas.

## Restrição 13: Conservação de fluxo de produto em cliente

### Equação

LaTeX \eqref{eq:product-flow-customer}: `\sum_{i \ne k} r_{pvikt} - \sum_{l \ne k} r_{pvklt} = q_{pvkt}`

### Interpretação

O fluxo do produto que entra no nó `k` menos o que sai é igual à quantidade entregue naquele nó.

### Arquivo onde é implementada

`createVehiclePreventTransshipmentIntermediateNodes` em `src/solvers/MultProductProdctionRoutingProblem.py`.

## Restrição 14: Balanço de fluxo na planta / eliminação de subrotas

### Equação

LaTeX \eqref{eq:product-flow-plant}: `\sum_v \sum_k r_{pv0kt} - \sum_v \sum_i r_{pvi0t} = \sum_v \sum_l q_{pvlt}`

### Interpretação

Fecha o balanço global de fluxo do produto em relação à planta e contribui para impedir subrotas desconectadas.

### Arquivo onde é implementada

`createEliminationSubroutes` em `src/solvers/MultProductProdctionRoutingProblem.py`.

### Ciclos desconectados da planta

As restrições de grau (`EQ_11`), visita única (`EQ_12`) e fluxo (`EQ_7`, `EQ_8`) não eliminam todas as subrotas. Um ciclo entre clientes, sem arco para a planta, satisfaz todas elas quando nenhum cliente do ciclo recebe entrega, com ou sem carga circulando nos arcos `r`:

- grau: cada nó do ciclo tem entrada e saída iguais a um (`EQ_11`) e entrada no máximo um (`EQ_12`);
- fluxo: (`EQ_7`) `Σ_i r_{pikt} − Σ_l r_{pklt} = q_{pkt}` vale com `q = 0`, e o fluxo pode ser zero ou circular;
- capacidade e visita: `Σ_p r ≤ C z` (`EQ_9`) vale com `r` nulo ou circular até `C`, e `q ≤ C·visita` vale com `q = 0`.

Já um cliente com `q_{pkt} > 0` nunca está em um ciclo desconectado. Somando o balanço `EQ_7` sobre os nós do ciclo, os fluxos internos se cancelam e sobra `Σ q = 0`, pois `EQ_12` não deixa nenhum arco de fora entrar no ciclo. Cada componente de `z` é, portanto, um ciclo pela planta ou um ciclo isolado sem entregas.

Esse ciclo nunca reduz custo: só soma distância a `f5`. Com metas, porém, o objetivo penaliza apenas `max(F − meta, 0)`, e o ciclo não custa nada enquanto `f5` está abaixo da meta. As heurísticas do CPLEX e o *solution polishing* devolvem a solução com o ciclo, e a auditoria de rotas (`routes_from_z`) a rejeita com "Rota desconectada da planta". O mesmo vale para o modelo indexado por veículo.

Em vez de proibir o ciclo no modelo, `get_snapshot` o remove da solução extraída (`drop_disconnected_arcs` em `src/solvers/_routing_common.py`): descarta os arcos `z` que nenhum caminho a partir da planta alcança, e o fluxo `r` neles. A solução continua viável (`EQ_7` e `EQ_11` passam a `0 = 0` no ciclo, e as entregas dos nós do ciclo já eram zero) e `f5` só diminui; as demais componentes e `X, Y, I, Q` não mudam. `getResults` informa então o objetivo configurado, os desvios positivos e `lambda` recalculados da solução limpa, e não os do modelo, que ainda cobram o ciclo. O gap continua sendo o reportado pelo CPLEX, um limite superior do gap real, já que o objetivo da solução limpa é menor ou igual ao do incumbente. A auditoria de transmissão (`validate_variables`) continua rejeitando qualquer solução com ciclo desconectado. Não se aplica aos perfis de rotas com `eta`, cuja auditoria compara `eta` com os graus.

## Restrição 15: Capacidade do veículo

### Equação

LaTeX \eqref{eq:arc-capacity}: `\sum_p r_{pvikt} \le C z_{vikt}`

### Interpretação

Vincula fluxo de carga no arco à ativação binária do arco e à capacidade do veículo.

### Arquivo onde é implementada

`createVehicleLoadCapacityDelimited` em `src/solvers/MultProductProdctionRoutingProblem.py`.

## Desigualdades cumulativas de capacidade arredondada

### Motivação

A restrição de capacidade por arco limita a carga de cada veículo, mas não
impõe diretamente um limite sobre o número de travessias necessárias para
atender um subconjunto de clientes. Para reforçar a relaxação linear, o modelo
pode separar dinamicamente desigualdades de capacidade arredondada cumulativas.

### Equação

Para um subconjunto de clientes `S` e um prefixo de períodos `0..tau`:

`Σ_{t=0..tau} δ(S,t) >= 2 ceil(Σ_{i∈S} d_i^obrig(tau) / C)`

`δ(S,t)` é a soma dos arcos orientados de `Z` que cruzam entre `S` e seu
complemento no período `t`. Como o código usa o depósito como nó `0`, os
clientes do separador são mapeados para os nós `1..N`. A demanda obrigatória é
calculada por produto como `max(Σ_{u=0..tau} d_{piu} - I_{pi0}, 0)` e depois
agregada entre produtos; estoque de um produto não compensa a demanda de outro.

### Separação e validade

Uma heurística em NumPy constrói sementes unitárias e pares de clientes com
maior conectividade interna, aplica crescimento e busca local e retém os
subconjuntos mais violados. O `UserCutCallback` do MIP exato avalia o ponto
fracionário atual, adiciona no máximo 20 cortes na raiz e 3 nos nós iniciais
espaçados. Os cortes são globais (`>=`) e só são aceitos quando a violação
supera `solver.rounded_capacity_inequalities.min_violation`.

O recurso é opcional e permanece desativado por padrão. Ele não é instalado na
construção de targets nem altera o PSO ou `LotSizingRelaxation`. A separação não
resolve um segundo CPLEX dentro do callback; portanto, seu custo é apenas o da
heurística sobre os valores atuais de `Z`.

### Configuração e telemetria

Os controles estão em `solver.rounded_capacity_inequalities`: `enabled`,
`node_frequency`, `max_non_root_node`, `max_cuts_per_callback`,
`max_cuts_per_non_root_callback` e `min_violation`. A telemetria registra
chamadas do callback e do separador, candidatos avaliados, tempo de separação,
cortes encontrados/adicionados/rejeitados, duplicatas, maior violação, bound
da raiz, nós, gap e tempo total do MIP.

### Arquivo onde é implementada

O separador está em `src/solvers/RoundedCapacitySeparation.py`; a integração
com o callback e a telemetria está em
`src/solvers/MultProductProdctionRoutingProblem.py`.

## Restrição 16: Uma rota por veículo por período

### Equação

LaTeX \eqref{eq:one-departure}: `\sum_k z_{v0kt} \le 1`

### Interpretação

Cada veículo pode sair da planta no máximo uma vez em cada período.

### Arquivo onde é implementada

`createImposeMostOneRouteEachVehicle` em `src/solvers/MultProductProdctionRoutingProblem.py`.

## Restrição 17: Conservação de fluxo de veículos

### Equação

LaTeX \eqref{eq:vehicle-flow}: `\sum_{i \ne k} z_{vikt} - \sum_{l \ne k} z_{vklt} = 0`

### Interpretação

Garante continuidade da rota do veículo em cada nó.

### Arquivo onde é implementada

`createEnsureRoutesOnlyPlant` em `src/solvers/MultProductProdctionRoutingProblem.py`.

## Restrição 18: Visitação única

### Equação

LaTeX \eqref{eq:single-visit}: `\sum_v \sum_{i \ne k} z_{vikt} \le 1`

### Interpretação

Cada cliente pode ser visitado no máximo uma vez por período.

### Arquivo onde é implementada

`createVehicleMostVisitCustomerEachPeriod` em `src/solvers/MultProductProdctionRoutingProblem.py`.

## Bounds de entrega em função de `Z`

Não é criada uma variável explícita de visita. Para cada veículo, cliente e
período, o indicador de visita é a expressão de saída:

`visit_{vit} = sum_{k != i} z_{vikt}`.

As entregas são limitadas diretamente por essa expressão:

`sum_p q_{pvit} <= C sum_{k != i} z_{vikt}`

`q_{pvit} <= qbar_{pit} sum_{k != i} z_{vikt}`

com:

`qbar_{pit} = min(C, U_{pi} + d_{pit})`.

Como a conservação de fluxo mantém entrada e saída iguais no cliente e a
visitação única continua sendo imposta sobre `Z`, essas restrições são padrão
do modelo e não dependem de uma configuração opcional. No código, recebem os
prefixos `VISIT_CAP_Z_*` e `VISIT_Q_Z_*`, criados por
`createVehicleVisitDeliveryBounds`.

## Formulação sem índice de veículo

### Motivação

Os veículos são idênticos (`C`, `f` e `a_{ik}` não dependem de `v`) e cada cliente é visitado no máximo uma vez por período. Nesse caso o índice `v` de `Z`, `R` e `Q` só replica V vezes as mesmas restrições: `R` é 84,5% das 238.669 colunas da instância de 20 clientes, 8 produtos, 5 veículos e 12 períodos. A opção `solver.aggregate_vehicles` (default `false`) remove esse índice. O modelo passa a ter 49.549 colunas nessa instância.

### Variáveis

Em vez de `z_{vikt}`, `r_{pvikt}` e `q_{pvit}`, o modelo usa

`z_{ikt} = Σ_v z_{vikt}` (binária), `r_{pikt} = Σ_v r_{pvikt}` e `q_{pit} = Σ_v q_{pvit}`.

No código o índice é mantido com um único valor (`v = 0`, a frota inteira), o que preserva as chaves de `Z_v_i_k_t`, `R_p_v_i_k_t` e `Q_p_v_i_t`.

### Restrições

As restrições de produção, estoque e do objetivo não mudam; `f_t^4` e `f_t^5` usam `z_{ikt}`. As restrições de rota ficam:

`Σ_{k} z_{0kt} ≤ V` (cada saída da planta é um veículo; substitui `EQ_10`)

`Σ_{i≠k} z_{ikt} − Σ_{l≠k} z_{klt} = 0` para todo nó `k` (conservação)

`Σ_{i≠k} z_{ikt} ≤ 1` para todo cliente `k` (visita única)

`Σ_p r_{pikt} ≤ C z_{ikt}` (capacidade no arco)

`Σ_{i≠k} r_{pikt} − Σ_{l≠k} r_{pklt} = q_{pkt}` (fluxo de produto nos clientes) e o balanço agregado na planta

`Σ_p q_{pit} ≤ C Σ_k z_{ikt}` e `q_{pit} ≤ q̄_{pit} Σ_k z_{ikt}` (entregas ligadas à visita)

### Capacidade e atribuição de veículos

A capacidade `C` continua imposta pelo fluxo de carga no arco. Como cada cliente tem grau de entrada no máximo um, as rotas são caminhos disjuntos que partem da planta, e o fluxo de uma rota nunca se mistura com o de outra. O primeiro arco `(0,k)` de cada rota transporta ao menos a soma das entregas dela, e esse arco é limitado por `C`. Logo a carga de cada rota é no máximo `C`.

O modelo não decide qual veículo atende qual cliente, porque a escolha não altera custo nem viabilidade. Depois da solução, `expand_aggregated_vehicles` (`src/solvers/_routing_common.py`) reconstrói os veículos:

1. cada arco `(0,k)` com `z = 1` inicia uma rota, seguida pelos sucessores até a planta;
2. as rotas recebem os rótulos `v = 0, 1, …` ordenadas pelo menor cliente que atendem (a ordem canônica de VC/HC1);
3. `Q`, `R` e `Z` passam para o veículo da rota. Antes da divisão, `get_snapshot` remove os ciclos sem entrega desconectados da planta (ver *Ciclos desconectados da planta*); se algum chegasse aqui, ficaria no veículo 0 e seria rejeitado pela auditoria de rotas, como no modelo indexado.

`get_snapshot` já devolve os valores expandidos, de modo que `getResults`, `ProcessResults` e os Parquets mantêm o contrato com índice de veículo.

### Equivalência

Dada uma solução com índice de veículo, a soma sobre `v` satisfaz o modelo agregado com o mesmo custo. Dada uma solução agregada, a expansão acima a devolve ao modelo indexado, pois há no máximo V rotas. No relaxamento linear vale a mesma correspondência pela média sobre as permutações de veículos, porque as restrições são simétricas. Em consequência o ótimo é o mesmo; apenas o tamanho do modelo e a simetria mudam.

Validação feita:

- Nos casos pequenos resolvidos por ambos os modelos (2–3 veículos, 4–6 clientes, 2–4 períodos, modos mono e multiobjetivo) o ótimo coincidiu, a solução expandida passou na auditoria `validate_variables` e o custo recomputado coincidiu com o do modelo. Dois casos estão em `tests/test_vehicle_aggregation.py`.
- Na instância `PRP13_C20_P8_V5_T12_S4` (bounds fortalecidos, `alpha=0,99`, pesos 0,2) o LP vale `0,1161777` nos dois modelos, com concordância até a sétima casa. O simplex dual levou 116,5 s no modelo indexado e 2,2 s no agregado.
- Na instância `PRP10_C10_P5_V2_T6_S1`, o fluxo `InstanceProcess` → `ProcessResults` gera os mesmos arquivos e colunas com a opção ligada ou desligada.

### Efeito nas demais opções

- **HC1/VC:** dispensadas (retornam `false`), pois não há rótulos de veículo a permutar.
- **Coelho (15)–(17):** continuam válidas, com a frota inteira no lugar de um veículo; `u_{it} ≤ s_t` passa a ser `Σ_k z_{ikt} ≤ Σ_k z_{0kt}`.
- **Cortes de capacidade arredondada:** inalterados, pois já agregam `Z` sobre os veículos.
- **MIP start:** uma solução com índice de veículo (PSO, matheurística) é somada sobre `v` por `aggregate_vehicle_axis`; cada arco e cada cliente pertence a um único veículo, então a soma é exata.
- **Etapas da matheurística:** com `routing_profile` (perfis por veículo) a opção é ignorada. Com a opção ligada, a matheurística usa o modelo agregado nos estágios 2 e 3: arcos restritos à ordem do TSP com `Z` binária no restrito (`arc_order`), e plano fixo (`X`, `Y` e entregas) com visita única dos clientes carregados na melhoria (`createFixedPlanConstraints`). O destino `exact_start` usa o modelo completo e portanto respeita a opção.
- **Construção de targets** com `target_use_relaxation=true`: ignora a opção, pois a relaxação exporta arcos fracionários que não podem ser divididos em rotas.
- **Veículos diferentes** (capacidade, custo ou disponibilidade por veículo) ou consistência de veículo entre períodos invalidariam a agregação. Nada disso existe hoje no parser.

A opção é controlada por `solver.aggregate_vehicles` em `config/config.json`; um valor explícito `aggregate_vehicles` no mapa de dados tem precedência, como em `strengthened_bounds`. `applied_features["aggregate_vehicles"]` registra o valor efetivo.

## Rotas não direcionadas (`solver.symmetric_routes`)

### Motivação

A matriz `a_{ik}` é simétrica em todas as instâncias PRP 1–30 de 5, 10 e 20 clientes (sem exceção; a diagonal é zero e vale a desigualdade triangular). Uma rota e a sua reversa custam o mesmo, então o par de arcos `(i,k)` e `(k,i)` pode ser substituído por uma aresta. Com a opção ligada, o modelo sem índice de veículo troca `Z`, `R` por arcos e a conservação de fluxo por produto por três famílias de variáveis, todas por período `t`:

- `x_{ikt}`, `i<k`: número de vezes que as rotas cruzam a aresta `{i,k}`. As arestas da planta são inteiras em `{0,1,2}` (2 é uma rota com um único cliente: ida e volta); as demais são binárias.
- `u_{ikt}`, `i<k`: fluxo líquido de carga do nó menor para o maior, com `-C \le u \le C`.
- `y_{kt}`, `k \ge 1`: cliente `k` visitado no período `t` (binária).

### Restrições

Para todo `t` e todo cliente `k`:

`\sum_{i \ne k} x_{\{i,k\},t} = 2\,y_{kt}` (grau 2 se visitado),

`\sum_{j<k} u_{jkt} - \sum_{j>k} u_{kjt} = \sum_p q_{pkt}` (o fluxo líquido que chega a `k` é a entrega),

`|u_{ikt}| \le \tfrac{C}{2}\, x_{ikt}` (capacidade), `\sum_{k \ge 1} x_{0kt} \le 2V` (no máximo `V` saídas da planta),

`\sum_p q_{pkt} \le C\,y_{kt}`, `q_{pkt} \le \bar q_{pkt}\,y_{kt}` (como em "Bounds de entrega em função de `Z`", com `y` no lugar da visita).

As desigualdades de ligação `x_{0kt} \le 2 y_{kt}`, `x_{ikt} \le y_{it}`, `x_{ikt} \le y_{kt}` e `y_{kt} \le \tfrac12\sum_j x_{0jt}` (Coelho 15–17, ver abaixo) fazem parte desta formulação e são sempre criadas: sem elas o limite linear das arestas fica fraco (na instância `PRP21_C5_P3_V1_T6_S1` o modelo não fechou em 120 s; com elas, fechou em 2,9 s).

Custos: `f_t^4 = f\,\tfrac12\sum_{k\ge1} x_{0kt}` e `f_t^5 = \sum_{i<k} a_{ik}\,x_{ikt}`.

### Por que o fluxo líquido basta

Numa rota `0 \to c_1 \to \dots \to c_r \to 0`, o fluxo de duas commodities de Baldacci, Hadjiconstantinou e Mingozzi (2004) usa `f_{ik}` (carga ainda a entregar) e `f_{ki}` (espaço vazio) com `f_{ik}+f_{ki}=C\,x_{ik}`. Escrevendo `u_{ik} = (f_{ik}-f_{ki})/2` as duas commodities viram uma só variável com sinal, e `f_{ik} = u_{ik} + C x_{ik}/2`. Somando a conservação ao longo de uma cadeia de clientes, `u_{0 c_1} + u_{0 c_r} = \sum_a q_{c_a}` e cada extremo vale no máximo `C/2`, logo a carga da rota é no máximo `C`. Para uma rota de um cliente (`x_{0c}=2`) o limite é `C`. Nenhuma outra orientação é necessária: qualquer solução inteira tem uma rota por cadeia de arestas ligada à planta.

A carga por produto não aparece mais: a soma `\sum_p q_{pkt}` basta para a capacidade, e o fluxo de origem única na planta se decompõe em caminhos, de modo que `R_{pikt}` é reconstruído depois (a carga de cada arco é o que ainda falta entregar do produto `p`). Não há perda de solução nem de custo.

### Tamanho

Na instância de 20 clientes, 8 produtos e 12 períodos o modelo agregado direcionado tem 5.040 variáveis de arco binárias e 40.320 de fluxo `R`; o simétrico tem 2.520 de aresta (inteiras ou binárias), 2.520 de fluxo líquido e 240 de visita.

### Conversões

- **Entrada** (`_set_symmetric_start`): uma solução direcionada vira `x_{\{a,b\}} = Z_{ab}+Z_{ba}`, `y_k = 1` nos clientes das rotas e `u_{ik} = \sum_{(a\to b)\in\{i,k\}} \pm(g_{ab} - C/2)`, com `g_{ab}` a carga que o arco `a \to b` leva (entregas de `b` em diante) e sinal `+` quando `a<b`. A carga vem das entregas `Q`, não de `R`.
- **Saída** (`_symmetric_arcs`): as arestas viram rotas (`edge_walks`), orientadas com o menor índice de cliente primeiro; `Z`, `R` e `Q` voltam no formato direcionado e o resto do pipeline (corte de ciclos desconectados, expansão por veículo, auditoria) não percebe a mudança. Ciclos sem a planta (carga zero) são emitidos como ciclos e removidos como antes. Na relaxação linear de `build_target` cada aresta vira meio arco em cada sentido, o que preserva `f_t^4` e `f_t^5`.

### Escopo e limites

- Vale só com `solver.aggregate_vehicles` ligado e só no MIP completo e na relaxação de `build_target`. As etapas da matheurística (`arc_order`, `routing_profile`, `fixed_plan`) mantêm os arcos direcionados e o PSO e a matheurística não mudam.
- Exige `a_{ik}` simétrica (senão lança `ValueError`). Os cortes de capacidade arredondada por callback (`rounded_capacity_inequalities`) são ignorados com um aviso. HC1/VC já eram dispensados.
- Valores ótimos: iguais ao modelo direcionado nos testes automáticos e em três instâncias de produção resolvidas até a otimalidade (`PRP1_C5`, `PRP21_C5`, multiobjetivo em `PRP1_C5`); em `PRP1_C10` os dois modelos terminaram o limite de 120 s com o mesmo incumbente, sem fechar o gap. O limite inferior do LP e o tempo de prova podem diferir entre os modelos (em `PRP1_C10` o limite do direcionado ficou acima em 120 s); a opção é `false` por padrão até a comparação no cluster.

## Desigualdades de primeira necessidade (`solver.first_need_setup_cuts`)

### Motivação

No LP o setup é fracionário: a restrição de lote só exige `y_{pt} \ge x_{pt}/ub_{pt}`, de modo que um produto que precisa de poucas unidades no primeiro período paga uma fração pequena do setup, e o custo de setup do LP se espalha em frações pelo horizonte. Nas instâncias de 20 clientes o LP só de f2 custa cerca de 0,9 vezes um setup por produto, e o MIP, cerca de 1,3 vezes. Isso faz o ideal de f2 usado nos targets ficar abaixo do que qualquer solução inteira consegue.

### Desigualdade

Cada cliente só consome o estoque que já tem; o restante da demanda acumulada até o período $\ell$ precisa ser entregue, e a planta cobre parte dele com o estoque inicial dela. A necessidade de produção do produto $p$ até $\ell$ é

$$R_{p\ell} = \max\Bigl\{0,\; \sum_{i=1}^{n} \max\Bigl(0,\; \sum_{\tau \le \ell} d_{pi\tau} - I^{0}_{pi}\Bigr) - I^{0}_{p0}\Bigr\}.$$

Se $R_{p\ell} > 0$, a produção acumulada até $\ell$ é positiva e, como $x_{pt} \le ub_{pt}\,y_{pt}$ com $y_{pt}$ binária, algum setup já aconteceu:

$$\sum_{t \le \ell} y_{pt} \ge 1.$$

As desigualdades de $\ell$ maiores estão contidas na do primeiro período $\ell^*_p = \min\{\ell : R_{p\ell} > 0\}$, então o modelo cria uma por produto (`createFirstNeedSetups`, nome `FIRST_NEED_SETUP_p_<p>_l_<l>`):

$$\sum_{t \le \ell^*_p} y_{pt} \ge 1 \qquad \text{para todo } p \text{ com } \ell^*_p \text{ definido.}$$

Um produto que nunca precisa produzir não recebe a desigualdade. A restrição "ao menos um setup no horizonte", $\sum_t y_{pt} \ge 1$, é o caso $\ell = T$ e é mais fraca: deixa o setup se espalhar.

### Validade e efeito

- Vale para toda solução inteira, então o ótimo do MIP não muda (testado em instâncias pequenas, objetivo único e multiobjetivo). Só corta soluções fracionárias.
- Não é criada quando o plano de produção já está fixo (`fixed_plan`, a etapa de melhoria da matheurística), porque os setups já são dados.
- No LP só de f2, em `PRP1_C20_P8_V5_T12_S1` e `PRP22_C20_P8_V5_T12_S3`, o custo de setup passou de 3.995 e 3.494 para 5.382 e 4.874, contra 5.600 e 5.100 do MIP (a diferença para o MIP caiu de cerca de 30% para cerca de 4%).
- Atua no MIP completo, nas etapas restritas da matheurística e na relaxação usada para os targets (`target_generation.formulation.first_need_setup_cuts`). O padrão é ligado.

## Reformulação facility location (`solver.facility_location`)

### Motivação

Nas execuções com os targets regenerados, o limite inferior do CPLEX fica em média $1{,}53$ vez o PL da raiz e o gap final em cerca de 40\%. Num diagnóstico de decomposição (setups inteiros e rotas relaxadas, e o inverso), a integralidade dos setups explicou quase todo o salto entre o PL e o limite; a das rotas, quase nada. A reformulação de dimensionamento de lotes por *facility location* ataca essa parte.

### Requisitos líquidos

Cada cliente consome primeiro o próprio estoque inicial. O que ainda precisa chegar a ele até o período $s$ é $\max\bigl(0,\ \sum_{\tau \le s} d_{pi\tau} - I^0_{pi}\bigr)$ e seus incrementos por período são $n^{c}_{pis}\ge 0$. Somados sobre os clientes e reduzidos do estoque inicial da planta, os incrementos do requisito acumulado são

$$n^{e}_{ps} = \Delta_s \max\Bigl(0,\ \sum_i \max\bigl(0, \textstyle\sum_{\tau\le s} d_{pi\tau} - I^0_{pi}\bigr) - I^0_{p0}\Bigr),$$

a quantidade mínima que precisa ser produzida em cada período (`net_requirements` em `src/solvers/_solver_common.py`; o primeiro período com $n^e_{ps}>0$ é o de `first_need_periods`).

### Modo `echelon`

Variáveis $w_{pts}\ge 0$, com $t \le s$: parte da produção do período $t$ usada no requisito do período $s$.

$$\sum_{t \le s} w_{pts} = n^{e}_{ps}, \qquad w_{pts} \le n^{e}_{ps}\, y_{pt}, \qquad \sum_{s \ge t} w_{pts} \le x_{pt}.$$

### Modo `customer`

Variáveis $w_{pits}\ge 0$ (requisito do cliente $i$) e $w^0_{pis}\ge 0$ (parte atendida pelo estoque inicial da planta):

$$\sum_{t \le s} w_{pits} + w^0_{pis} = n^{c}_{pis}, \qquad w_{pits} \le n^{c}_{pis}\, y_{pt}, \qquad \sum_{i,\,s \ge t} w_{pits} \le x_{pt}, \qquad \sum_{i,s} w^0_{pis} \le I^0_{p0}.$$

### Validade

Toda solução inteira admite essa alocação: as unidades produzidas no período $t$ saem do estoque da planta na ordem de produção (primeiro a entrar, primeiro a sair) e as unidades entregues a um cliente cobrem a demanda dele na mesma ordem. Cada unidade usada no período $s$ foi produzida em $t \le s$, e só há produção em $t$ se $y_{pt}=1$. As desigualdades cortam apenas setups fracionários, então o ótimo do MIP não muda. O modo `customer` tem cerca de $P\cdot N\cdot T(T+1)/2$ variáveis, contra $P\cdot T(T+1)/2$ do `echelon`.

Os valores são `none` (padrão), `echelon` e `customer`. A opção só vale para o MIP completo: não é criada quando o plano de produção já está fixo nem nos estágios restritos da matheurística (`arc_order` ou perfil de roteamento), cujo efeito não foi medido e que têm a opção própria `aggregated_flow`. Enquanto está em `none` ela não entra no fingerprint dos experimentos, para não invalidar resultados anteriores.

## Fluxo agregado no estágio restrito (`solver.aggregated_flow`)

No estágio restrito da matheurística os arcos seguem a ordem do TSP, de modo que a rede é acíclica e o sentido de cada arco é conhecido. O modelo orientado carrega uma variável de carga por produto, $R_{pikt}$, e usa as equações

- conservação por produto em cada cliente: $\sum_{j} R_{pjkt} - \sum_{j} R_{pkjt} = q_{pkt}$;
- balanço por produto na planta;
- capacidade: $\sum_p R_{pikt} \le C\, z_{ikt}$.

Com `aggregated_flow = true` essas variáveis são trocadas por uma única carga $F_{ikt} = \sum_p R_{pikt}$, com

$$\sum_{j} F_{jkt} - \sum_{j} F_{kjt} = \sum_p q_{pkt}, \qquad \sum_k F_{0kt} - \sum_i F_{i0t} = \sum_{p,l} q_{plt}, \qquad F_{ikt} \le C\, z_{ikt}.$$

### Equivalência

Todo fluxo $F \ge 0$ numa rede acíclica se decompõe em caminhos que saem da planta e terminam em clientes; rotulando as unidades absorvidas em cada cliente com os produtos que ele recebe, obtém-se $R_{pikt}$ não negativo com a conservação por produto. Como $R$ não tem limite superior por produto no modelo, nenhuma desigualdade é perdida e a relaxação linear é a mesma (verificado em `tests/test_aggregated_flow.py` e, em seis instâncias de 20 clientes, com diferença relativa abaixo de $10^{-6}$; o PL leva de 30\% a 60\% menos tempo). O modelo fica menor: na PRP1\_C20 o estágio restrito passa de 29\,029 para 9\,709 variáveis.

### Reconstrução de $R$

Depois de resolver, $R_{pikt}$ é reconstruído por `_route_flows` a partir das rotas e das entregas: em cada rota a carga inicial de cada produto é o total que a rota entrega dele, e em cada arco a carga é o que ainda falta entregar aos clientes seguintes. O restante do pipeline (`validate_variables`, `ProcessResults`) continua lendo $R$ por produto. A opção vale só para o estágio com `arc_order` e sem plano fixo; o MIP completo orientado tem ciclos e não a usa.

## Chave `optimize_f1`

Com `solver.goal_programming.optimize_f1 = false` e `solver.multiobjective = true`, o custo de produção `f^1` sai do critério. Sem atraso, a produção total de cada produto não pode ficar abaixo de

`N_p = \max\left(0,\ \sum_{i} \max(0,\ \sum_t d_{pit} - I_{pi0}) - I_{p00}\right)`

(cada cliente só consome o que chega a ele; o estoque inicial da planta cobre parte do total). Com `c_p` por produto e não por período, o custo `f^1` de um plano sem desperdício é `\sum_p c_p N_p`, constante. Nas três instâncias testadas (`PRP1_C5`, `PRP21_C5`, `PRP1_C10`) esse valor coincide com o `f^1` do ótimo de custo total.

Sem `f^1` no critério, produzir a mais deixa de custar enquanto `f^3` fica abaixo da meta (os desvios são só positivos). Por isso, com a chave desligada, o modelo acrescenta `\sum_t x_{pt} = N_p` para cada produto (`createMinimumProduction`), exceto quando o plano de produção já está fixo (`fixed_plan`). Dado qualquer plano viável, retirar das últimas entregas e da última produção o estoque que sobra no fim do horizonte mantém a viabilidade e chega a `N_p` (`trim_surplus`), então a restrição não elimina nenhum valor de objetivo alcançável.

Mudanças no critério:

- Pesos efetivos: `w_1 = 0` e `w_j \leftarrow w_j / \sum_{l \ge 2} w_l` para `j \ge 2`, dentro do modelo, na avaliação do critério (`objective_from_components`, usada pelo PSO e pela matheurística) e no valor inicial de `\lambda`. O vetor original continua nos resultados e no `weight_hash`.
- O termo `p^1` e a restrição `\lambda \ge w_1 p^1/\bar b^1` perdem o peso. `p^1` continua sendo reportado como `\max(0, f^1 - b^1)`.
- Soluções iniciais com sobra no fim do horizonte são aparadas antes de entrar como MIP start (`_without_surplus`), e as cargas dos arcos acompanham as entregas reduzidas.
- Não vale em `build_target`: as cinco execuções monoobjetivo dos targets continuam como antes.

## Quebra de simetria entre veículos: VC + HC1

### Motivação

Quando os veículos têm a mesma capacidade e os mesmos custos, trocar os rótulos de dois veículos produz uma solução operacionalmente equivalente. Por exemplo, uma rota atribuída ao veículo `0` e outra atribuída ao veículo `1` tem o mesmo custo se os rótulos forem trocados. Para o MIP, porém, essas duas soluções aparecem como pontos diferentes no espaço de busca.

Essa simetria de permutação pode fazer o branch-and-bound explorar várias cópias da mesma solução. A implementação opcional em `MultProductProdctionRoutingProblem` escolhe uma representação canônica sem alterar as decisões físicas de produção, estoque, entrega ou roteamento.

### Variáveis usadas

No modelo irrestrito, a variável binária `z_{vikt}` representa o uso do arco `(i,k)` pelo veículo `v` no período `t`, e não há variável adicional de visita. Nos perfis da matheurística, as expressões abaixo são substituídas por `eta_{v0t}` e `eta_{vit}`, respectivamente.

Com os índices do código (`0` para a planta e `1..N` para clientes), definimos:

`s_{vt} = Σ_{k=1..N} z_{v0kt}` como indicador agregado de que o veículo `v` sai da planta no período `t`;

`u_{vit} = Σ_{k=0..N, k≠i} z_{vikt}` como indicador de que o veículo `v` visita o cliente `i` no período `t`.

A conservação de fluxo já existente faz com que a soma de saída represente a visita do cliente quando a rota é factível.

### VC: ordenação do uso dos veículos

Para cada veículo `v = 1..V-1` e período `t`:

`s_{vt} ≤ s_{v-1,t}`

Assim, um veículo de índice maior só pode ser usado se o veículo imediatamente anterior também for usado. Isso elimina soluções que diferem apenas por deixar um veículo anterior ocioso e usar um veículo posterior.

### HC1: ordenação das visitas

Para cada veículo `v = 1..V-1`, cliente `i = 1..N` e período `t`:

`u_{vit} ≤ Σ_{j=1..i-1} u_{v-1,j,t}`

Logo, se o veículo `v` atende o cliente `i`, o veículo `v-1` deve atender pelo menos um cliente de índice menor. Para o primeiro cliente, o lado direito é zero; portanto, um veículo de índice superior não pode ser o primeiro veículo a atender o cliente `1`.

No código, as restrições são criadas por `createVehicleSymmetryBreaking` e recebem os nomes `SB_VC_*` e `SB_HC1_*`. A opção é controlada por `solver.symmetry_breaking.hc1` e tem valor padrão `false`.

### Preservação do objetivo multiobjetivo

VC e HC1 apenas removem cópias equivalentes causadas pela troca de rótulos dos veículos. Quando os veículos são intercambiáveis, a permutação preserva os custos de produção, setup, estoque, transporte fixo e transporte variável (`f1` a `f5`). Portanto, também preserva a combinação ponderada, `alpha`, metas e desvios usados no modo multiobjetivo.

Essa conclusão não vale automaticamente se veículos tiverem capacidades, custos, disponibilidade, janelas ou outras características específicas por índice. Nesse caso, a permutação pode modificar a solução física e as restrições não devem ser ativadas sem uma análise adicional.

## Desigualdades lógicas de Coelho (15)-(17)

### Origem e correspondência

O artigo de Coelho e Laporte usa uma variável de arco não orientado `x` e uma variável binária de visita `y`. O modelo irrestrito usa os arcos orientados `z` e expressões agregadas de `Z` para representar visitas. Nos perfis da matheurística, as três desigualdades usam diretamente `eta` nas expressões de visita.

Para veículo `v`, período `t` e cliente `i`:

`s_{vt} = Σ_{k=1..N} z_{v0kt}` representa a saída do veículo da planta;

`u_{vit} = Σ_{k=0..N, k≠i} z_{vikt}` representa a visita do cliente `i` pelo veículo `v`.

### Eq. (15): arco planta-cliente

No artigo:

`x_{0i}^{kt} ≤ 2 y_i^{kt}`

Na representação orientada atual:

`z_{v0it} ≤ 2u_{vit}`

### Eq. (16): arco implica visita do nó de origem

No artigo:

`x_{ij}^{kt} ≤ y_i^{kt}`

No código, para a planta usamos `z_{v0kt} ≤ s_{vt}` e, para um cliente como origem, usamos `z_{vikt} ≤ u_{vit}`.

### Eq. (17): visita implica uso do veículo

No artigo:

`y_i^{kt} ≤ y_0^{kt}`

Na representação atual:

`u_{vit} ≤ s_{vt}`

Essa é a parte não redundante mais importante no modelo atual: ela impede que um veículo visite clientes sem também possuir uma saída da planta. As Eq. (15) e (16) são mantidas explicitamente como vínculos lógicos, embora sejam em grande parte implicadas pela definição de visita como soma dos arcos de saída.

As restrições são criadas por `createCoelhoValidInequalities` e recebem os nomes `COELHO_15_*`, `COELHO_16_*` e `COELHO_17_*`. A opção é controlada por `solver.coelho_inequalities` e tem valor padrão `false`. Ela é independente de `solver.symmetry_breaking.hc1`; portanto, é possível comparar Coelho sem HC1, HC1 sem Coelho e a combinação dos dois.

## Restrição 19: Não negatividade

### Equação

LaTeX \eqref{eq:nonnegative}: `x_{pt}, I_{pit}, r_{pvikt}, q_{pvit} \ge 0`

### Interpretação

Impõe viabilidade física às quantidades produzidas, estocadas, transportadas e entregues.

### Arquivo onde é implementada

Domínios das variáveis em `createDecisionVariables` de `src/solvers/MultProductProdctionRoutingProblem.py`.

## Restrição 20: Binárias

### Equação

LaTeX \eqref{eq:binary}: `y_{pt}, z_{vikt} \in \{0,1\}` no modelo irrestrito. Os perfis da matheurística acrescentam `eta`; no perfil restrito, `z` é contínua em `[0,1]`.

### Interpretação

Modela decisões discretas de setup e uso de arco.

### Arquivo onde é implementada

Domínios das variáveis em `createDecisionVariables` de `src/solvers/MultProductProdctionRoutingProblem.py`.

## Ajuste de targets nulos

### Equação

O LaTeX descreve substituição de `b_t^j` por `\overline{b}_t^j` quando `b_t^j = 0`.

### Interpretação

Evita divisão por zero nas expressões normalizadas da função objetivo e da restrição de `\lambda`.

### Arquivo onde é implementada

`_adjust_targets` em `src/solvers/MultProductProdctionRoutingProblem.py`.

# 9. Fluxo do Modelo

## Ciclo completo

1. `main.py` lê a configuração geral em `config/config.json`.
2. `main.py` enumera as instâncias e cria a lista de tarefas.
3. `src/process/WorkerProcess.py` combina cada instância com cada vetor de pesos e cada valor de `alpha`.
4. `src/process/InstanceProcess.py` lê a instância via `src/helpers/ReadPrpFile.py`.
5. `src/process/InstanceProcess.py` associa targets da instância via `src/helpers/TargetsLoader.py`.
6. `src/solvers/MultProductProdctionRoutingProblem.py` constrói variáveis, objetivo e restrições.
7. O solver docplex/CPLEX resolve o modelo.
8. `getResults()` extrai `Z`, `X`, `Y`, `I`, `R`, `Q`, desvios e métricas.
9. `src/process/ProcessResults.py` reconstrói indicadores por período e exporta resultados.
10. `src/process/PostProcessingProcess.py` consolida resultados e, opcionalmente, constrói novos targets.

```mermaid
flowchart TD
    A["main.py"] --> B["Leitura de config/config.json"]
    B --> C["Enumeração de instâncias"]
    C --> D["WorkerProcess.run_parallel"]
    D --> E["Combinação instância x pesos x alpha"]
    E --> F["InstanceProcess.process"]
    F --> G["ReadPrpFile.getDataSet"]
    G --> H["TargetsLoader.load_targets_by_file"]
    H --> I["MultProductProdctionRoutingProblem"]
    I --> J["createDecisionVariables"]
    J --> K["crateObjectiveFunction"]
    K --> L["createGoalProgrammingRestrictions / createEpsilonRestricted"]
    L --> M["Demais restrições"]
    M --> N["docplex solve"]
    N --> O["getResults"]
    O --> P["ProcessResults.getResults"]
    P --> Q["PostProcessingProcess.union_results"]
    Q --> R["PostProcessingProcess.build_target (opcional)"]
```

# 11. Correspondência Matemática ↔ Código

| Elemento Matemático | Classe | Método | Arquivo |
| --- | --- | --- | --- |
| `P, T, V, N` | `ReadPrpFile` | `read` | `src/helpers/ReadPrpFile.py` |
| `K = N + 1`, `I = N + 1` | `MultProductProdctionRoutingProblem` | `__init__` | `src/solvers/MultProductProdctionRoutingProblem.py` |
| `B, b_p, c_p, s_p, M, U_{pi}, I_{pi0}, h_{pi}, C, f, a_{ik}, d_{pit}` | `ReadPrpFile` | `read` | `src/helpers/ReadPrpFile.py` |
| `\alpha` | `WorkerProcess` / `InstanceProcess` | `run_parallel`, `process` | `src/process/WorkerProcess.py`, `src/process/InstanceProcess.py` |
| `v_t^j` / pesos | `WorkerProcess` | `run_parallel` | `src/process/WorkerProcess.py`, `constants.py` |
| `b_t^j` | `TargetsLoader` | `load_targets_by_file` | `src/helpers/TargetsLoader.py` |
| `\overline{b}_t^j` | `MultProductProdctionRoutingProblem` | `_adjust_targets` | `src/solvers/MultProductProdctionRoutingProblem.py` |
| `x_{pt}, y_{pt}, I_{pit}, z_{vikt}, r_{pvikt}, q_{pvit}, p_t^j, n_t^j, \lambda` | `MultProductProdctionRoutingProblem` | `createDecisionVariables` | `src/solvers/MultProductProdctionRoutingProblem.py` |
| objetivo multiobjetivo | `MultProductProdctionRoutingProblem` | `crateObjectiveFunction` | `src/solvers/MultProductProdctionRoutingProblem.py` |
| \eqref{eq:deviation-balance} | `MultProductProdctionRoutingProblem` | `createGoalProgrammingRestrictions` | `src/solvers/MultProductProdctionRoutingProblem.py` |
| \eqref{eq:lambda} | `MultProductProdctionRoutingProblem` | `createEpsilonRestricted` | `src/solvers/MultProductProdctionRoutingProblem.py` |
| \eqref{eq:plant-balance} | `MultProductProdctionRoutingProblem` | `createEstablishInvetoryBalanceAtPlant` | `src/solvers/MultProductProdctionRoutingProblem.py` |
| \eqref{eq:customer-balance} | `MultProductProdctionRoutingProblem` | `creteInventoryBalancingInventoryCustomers` | `src/solvers/MultProductProdctionRoutingProblem.py` |
| \eqref{eq:production-capacity} | `MultProductProdctionRoutingProblem` | `createPlantsMaximum` | `src/solvers/MultProductProdctionRoutingProblem.py` |
| \eqref{eq:setup-link} | `MultProductProdctionRoutingProblem` | `createRelationshipBetweenProduction` | `src/solvers/MultProductProdctionRoutingProblem.py` |
| \eqref{eq:inventory-capacity} | `MultProductProdctionRoutingProblem` | `createDelimitMaximumCapacityItemsAtPlant` | `src/solvers/MultProductProdctionRoutingProblem.py` |
| \eqref{eq:product-flow-customer} | `MultProductProdctionRoutingProblem` | `createVehiclePreventTransshipmentIntermediateNodes` | `src/solvers/MultProductProdctionRoutingProblem.py` |
| \eqref{eq:product-flow-plant} | `MultProductProdctionRoutingProblem` | `createEliminationSubroutes` | `src/solvers/MultProductProdctionRoutingProblem.py` |
| \eqref{eq:arc-capacity} | `MultProductProdctionRoutingProblem` | `createVehicleLoadCapacityDelimited` | `src/solvers/MultProductProdctionRoutingProblem.py` |
| desigualdades cumulativas de capacidade arredondada | `RoundedCapacitySeparation` / `MultProductProdctionRoutingProblem` | `separate_cumulative_cuts` / `_install_rounded_capacity_callback` | `src/solvers/RoundedCapacitySeparation.py`, `src/solvers/MultProductProdctionRoutingProblem.py` |
| \eqref{eq:one-departure} | `MultProductProdctionRoutingProblem` | `createImposeMostOneRouteEachVehicle` | `src/solvers/MultProductProdctionRoutingProblem.py` |
| \eqref{eq:vehicle-flow} | `MultProductProdctionRoutingProblem` | `createEnsureRoutesOnlyPlant` | `src/solvers/MultProductProdctionRoutingProblem.py` |
| \eqref{eq:single-visit} | `MultProductProdctionRoutingProblem` | `createVehicleMostVisitCustomerEachPeriod` | `src/solvers/MultProductProdctionRoutingProblem.py` |
| bounds de entrega em função de `Z` | `MultProductProdctionRoutingProblem` | `createVehicleVisitDeliveryBounds` | `src/solvers/MultProductProdctionRoutingProblem.py` |
| formulação sem índice de veículo | `MultProductProdctionRoutingProblem` / `_routing_common` | `_resolve_aggregate_vehicles`, `get_snapshot`, `expand_aggregated_vehicles`, `aggregate_vehicle_axis` | `src/solvers/MultProductProdctionRoutingProblem.py`, `src/solvers/_routing_common.py` |
| VC e HC1 | `MultProductProdctionRoutingProblem` | `createVehicleSymmetryBreaking` | `src/solvers/MultProductProdctionRoutingProblem.py` |
| Coelho (15)–(17) | `MultProductProdctionRoutingProblem` | `createCoelhoValidInequalities` | `src/solvers/MultProductProdctionRoutingProblem.py` |
| configuração HC1 | `Config` | `normalize` | `config/config.py`, `config/config.json` |
| configuração Coelho (15)–(17) | `Config` | `normalize` | `config/config.py`, `config/config.json` |
| formulação sem `n_t^j` | `MultProductProdctionRoutingProblem` | `createDecisionVariables` / `createGoalProgrammingRestrictions` | `src/solvers/MultProductProdctionRoutingProblem.py` |
| telemetria do bound na raiz | `MultProductProdctionRoutingProblem` | `_install_mip_telemetry_callback` / `_record_bound_progress` | `src/solvers/MultProductProdctionRoutingProblem.py`, `src/helpers/SolverTelemetry.py` |
| extração de solução | `MultProductProdctionRoutingProblem` | `getResults` | `src/solvers/MultProductProdctionRoutingProblem.py` |
| recomputação de `f1` a `f5` pós-solução | módulo de processo | `getResults` | `src/process/ProcessResults.py` |

# 15. Divergências Encontradas

| Item | Formulação | Código | Observação |
| --- | --- | --- | --- |
| Nomeação de `f_t^1` e `f_t^2` | `f_t^1` = produção, `f_t^2` = setup | `self.f1` = produção, `self.f2` = setup | Alinhado entre o `.md`, o `.tex` atual e o código. |
| Função objetivo multiobjetivo | `\alpha \lambda + (1-\alpha)\sum_{t,j} v_t^j p_t^j / \overline{b}_t^j` | `crateObjectiveFunction` soma `alpha * lambda_` uma única vez e agrega os cinco desvios normalizados por período | Implementação alinhada à formulação. Uma versão anterior repetia `lambda` dentro da soma e foi corrigida. |
| Peso `v_t^j` | peso indexado por `j` e `t` | `weight[j]`, sem índice temporal explícito | O código usa pesos constantes por componente, não pesos por período. |
| Domínio de `x, I, r, q` | apenas não negatividade explícita | `continuous_var_dict` | Código e formulação fornecida coincidem: as variáveis são contínuas e não negativas. |
| Targets ajustados | texto diz "média dos valores não nulos"; fórmula usa média no horizonte `\sum_t b_t^j / T` | `_adjust_targets` usa `np.mean(values_k)` sobre todos os valores disponíveis | O código coincide com a média simples dos valores presentes, mas não há filtro explícito de não nulos. |
| Conjunto `I` | usado como clientes em alguns pontos e como locais em outros | `self.i = num_customers + 1` incluindo planta | A implementação resolve a ambiguidade tratando `i` como conjunto de locais. |
| Objetivo singleobjective | não aparece no LaTeX fornecido | existe caminho alternativo `self.model.minimize(self.f1 + self.f2 + self.f3 + self.f4 + self.f5)` | O repositório contém um modo adicional não documentado na formulação oficial. |
| Geração de targets | LaTeX trata `b_t^j` como dado | código pode construir `targets.xlsx` via ideal/nadir com fator `0.3` | O processo de obtenção de metas é um artefato computacional adicional do repositório. |
| Filtragem de instâncias | LaTeX não menciona exclusão de classes | `main.py` descarta arquivos `PRP31+` e o `README.md` informa que a Classe IV é ignorada | Divergência de escopo experimental, não da formulação interna do MIP. |
| Formulação sem `n_t^j` | LaTeX usa `n_t^j` e `p_t^j` | opção `solver.goal_programming.positive_only_deviations` elimina `n_t^j` | Variante usada por padrão; a formulação legada pode ser reativada explicitamente. |

# Checklist de Cobertura

| Elemento da formulação | Status | Evidência |
| --- | --- | --- |
| conjuntos `P, T, V, K, N, I` | mapeado | `src/helpers/ReadPrpFile.py`, `src/solvers/MultProductProdctionRoutingProblem.py` |
| parâmetros estruturais da instância | mapeado | `src/helpers/ReadPrpFile.py` |
| `\alpha` | mapeado | `constants.py`, `src/process/WorkerProcess.py` |
| `v_t^j` | mapeado com divergência | `constants.py`, seção de divergências |
| `b_t^j` | mapeado | `src/helpers/TargetsLoader.py` |
| `\overline{b}_t^j` | mapeado | `_adjust_targets` em `src/solvers/MultProductProdctionRoutingProblem.py` |
| variáveis `x, y, I, z, r, q` | mapeado | `createDecisionVariables` |
| auxiliares `f_t^1 ... f_t^5` | mapeado com divergência nominal | `crateObjectiveFunction`, seção de divergências |
| desvios `n_t^j, p_t^j` | mapeado; `n_t^j` é opcional | `createDecisionVariables`, `createGoalProgrammingRestrictions` |
| `\lambda` | mapeado | `createDecisionVariables`, `createEpsilonRestricted` |
| função objetivo | mapeado | `crateObjectiveFunction`, seção de divergências |
| restrições \eqref{eq:f1} a \eqref{eq:binary} | mapeado | seção 8 |
| mecanismo de ajuste para target zero | mapeado com ressalva textual | `_adjust_targets`, seção de divergências |

Conclusão da verificação: todos os elementos presentes na formulação matemática fornecida possuem correspondência explícita na implementação ou foram registrados como divergência/ressalva na Seção 15.


# Matheurística determinística configurável

A implementação em `src/solvers/DeterministicMatheuristic.py` coordena três
formulações, detalhadas também em `docs/deterministic_multiphase_mpprp.tex`.
Configuração, destinos e contratos de saída estão em [matheuristic.md](matheuristic.md).
A demanda permanece determinística. `solver.matheuristic.enabled=false` mantém
a seleção normal de métodos; as quantidades são contínuas em todos os fluxos.

## TSP comum à frota

Uma única ordem `pi=(0,pi_1,...,pi_n,0)` é obtida pelo TSP simétrico sem
capacidades. Para cada arco dirigido entre nós distintos, `u_ij` é binária:

\[
\min \sum_{i\ne j}a_{ij}u_{ij},\qquad
\sum_{j\ne i}u_{ij}=1,\quad \sum_{j\ne i}u_{ji}=1,
\]
\[
\sum_{i\in S}\sum_{j\in S:j\ne i}u_{ij}\le |S|-1
\quad (2\le |S|<|N|).
\]

SEC são separadas por callback lazy. Uma rota inicial determinística garante
uma ordem válida mesmo sem incumbente do TSP dentro do limite. A ordem é
comum aos produtos, veículos e períodos. O cache por processo tem 64 entradas.

## MPPRP restrito

São criadas variáveis `R/Z` somente para

\[
\mathcal A^\pi=\{(0,i):i\in N_c\}\cup
\{(\pi_r,\pi_s):r<s\}\cup\{(i,0):i\in N_c\}.
\]

`Z` passa a ser contínua em `[0,1]`, e `eta_vit` é binária, inclusive no
nó depósito. Produção, estoque, entregas, fluxos, capacidades, função
configurada e variante de metas são reutilizados. O bloco antigo de grau,
saída máxima e visita é substituído por:

\[
\sum_{j:(i,j)\in\mathcal A^\pi}Z_{vijt}=\eta_{vit},\qquad
\sum_{j:(j,i)\in\mathcal A^\pi}Z_{vjit}=\eta_{vit},\qquad
\sum_v\eta_{vit}\le1\quad(i\in N_c).
\]

Para cada vetor binário de visitas, a ordem total e esses graus determinam a
única rota que visita os clientes selecionados na ordem `pi`. Assim `Z` é
integral em toda solução factível com `eta` binária. A prova completa por
indução está no LaTeX; não depende de integralidade das quantidades.

As expressões opcionais de visita em Coelho, HC1 e bounds de entrega usam
`eta` quando disponível. Os cortes arredondados conservam sua validade no
modelo restrito: callbacks indexam arcos existentes e os omitidos são zero.

## Melhoria de rotas e seleção

Dada a solução restrita, ficam fixos `X_pt`, `Y_pt` e
`qbar_pit=sum_v Q_pvit`. Produção e entregas agregadas fixas preservam os
estoques pelos balanços. Atribuição de veículos e sequência são liberadas:

\[
\min F_4+F_5,\qquad \sum_vQ_{pvit}=\bar Q_{pit},\qquad
Z_{vijt},\eta_{vit}\in\{0,1\},\quad Q,R\ge0.
\]

Entrada e saída continuam iguais a `eta`. Definindo
`N_t^+={i:sum_p qbar_pit>0}`, a visita agregada é um para esses clientes e zero
para os demais. Fluxos e capacidades excluem subtours: em um componente
sem depósito, somar os balanços de produto obrigaria todas as entregas a zero,
contradizendo a entrega positiva de seus clientes. Períodos sem entregas não
criam arcos. O modelo original pode admitir ciclos desconectados com entregas
zero; o MIP completo os remove da solução extraída (*Ciclos desconectados da
planta*) e a auditoria de transmissão rejeita os que restarem.

A escolha final compara a função configurada entre etapas, usando `F4+F5`
como desempate. No modo multiobjetivo, a avaliação usa os desvios positivos
mínimos e

\[
\lambda=\max_{j,t}\frac{w_j\max(F_{jt}-\tau_{jt},0)}{\widetilde\tau_{jt}},
\qquad
\Phi_{\mathrm{cfg}}=\alpha\lambda+(1-\alpha)
\sum_{j,t}\frac{w_j\max(F_{jt}-\tau_{jt},0)}{\widetilde\tau_{jt}}.
\]

O objetivo próprio de transporte da melhoria não substitui esse critério de
seleção. Gaps e bounds restritos são identificados por etapa e não certificam
o MPPRP irrestrito. A solução pode ser final, MIP start completo ou semente
PSO. `u/eta` são salvos em Parquets complementares; o debug acrescenta estados
físicos e auxiliares intermediários. A análise fica no notebook posterior.
