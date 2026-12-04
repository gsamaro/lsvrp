# Multi Product Production Routing Problem

## Objetivo do projeto

Este projeto executa experimentos computacionais para o problema **Multi Product Production Routing Problem**. A partir de arquivos de instância `.dat`, o sistema lê parâmetros de produção, estoque, demanda, veículos, custos e coordenadas, constrói um modelo de otimização em DOcplex/CPLEX, resolve combinações de pesos e valores de `alpha`, grava resultados por instância e depois consolida esses resultados em planilhas e relatórios.

O modelo considera, conforme as variáveis e funções objetivo encontradas no código:

- produção de múltiplos produtos por período;
- setup de produção;
- estoque na planta e nos clientes;
- entrega por veículos;
- roteamento de veículos entre depósito/planta e clientes;
- custos de produção, setup, estoque, custo fixo de transporte e custo variável de rota;
- modo multiobjetivo baseado em metas (`targets`) quando `solver.multiobjective` está habilitado.

As classes de instâncias documentadas no README original seguem a nomenclatura `PRP...` e são separadas por classes I a IV. O código filtra instâncias `PRP` com número maior ou igual a 31, portanto a Classe IV é ignorada pela execução principal.

Não foi possível determinar a partir do código a formulação acadêmica completa pretendida, a origem exata dos arquivos `.dat` ou o conjunto completo de instâncias, porque os diretórios `data`, `out`, `commands` e `analysis` foram excluídos do pacote Repomix.

Referências cruzadas: `src/helpers/ReadPrpFile.py`, `src/solvers/MultProductProdctionRoutingProblem.py`, `src/process/WorkerProcess.py`, `src/process/ProcessResults.py`, `src/process/PostProcessingProcess.py`, `main.py`, `README.md`, `config/config.json`, `constants.py`.

## Arquitetura resumida

O sistema é organizado como um pipeline em Python:

```mermaid
flowchart TD
    A["config/config.json"] --> B["main.py"]
    B --> C["RuntimeContext"]
    C --> D["Descoberta de arquivos .dat"]
    D --> E["WorkerProcess"]
    E --> F["Tarefas: instância x peso x alpha"]
    F -->|mpi4py disponível| G["MPIPoolExecutor único"]
    F -->|fallback| H["Execução sequencial"]
    G --> I["InstanceProcess"]
    H --> I
    I --> J["ReadPrpFile"]
    J --> K["Solver DOcplex/CPLEX ou PSO"]
    K --> L["ProcessResults"]
    L --> M["Excel por instância"]
    L --> N["Parquet com variáveis"]
    B --> T["PostProcessingProcess"]
    T --> O["union_results.xlsx ou run_tag-union_results.xlsx"]
    T --> P["targets.xlsx quando build_target=true"]
    Q["scripts/generate_reports.py"] --> R["src/reports"]
    R --> S["figs/ e latex/"]
```

Módulos existentes:

- `config`: carrega `config/config.json` e expõe acesso simples por chave.
- `main.py`: ponto de entrada principal; coordena o runtime, a execução e o pós-processamento.
- `src/process/RuntimeContext.py`: prepara o contexto de execução, logger, descoberta de instâncias e finalização do pós-processamento.
- `src/process`: contém a orquestração de workers, execução de uma instância, escrita de resultados, união de planilhas e tabelas.
- `src/solvers`: contém o modelo matemático principal em DOcplex/CPLEX, PSO e componentes auxiliares do solver.
- `src/helpers`: contém leitura de instâncias, metadados, telemetria e carregamento de targets.
- `src/log`: logging simples em arquivo e stdout.
- `src/reports`: gera figuras e tabelas LaTeX a partir de resultados consolidados.
- `scripts`: contém o runner `generate_reports.py`.
- `tests`: contém testes unitários para execução MPI, fallback sequencial e geração de resultados.

Referências cruzadas: `config/config.py`, `main.py`, `src/process/RuntimeContext.py`, `src/process/WorkerProcess.py`, `src/process/InstanceProcess.py`, `src/process/ProcessResults.py`, `src/process/PostProcessingProcess.py`, `src/solvers/MultProductProdctionRoutingProblem.py`, `src/solvers/ParticleSwarmOptimization.py`, `src/reports/__init__.py`, `scripts/generate_reports.py`, `tests/test_worker_process_mpi.py`, `tests/test_process_results.py`.

## Tecnologias utilizadas

Linguagem e empacotamento:

- Python, com requisito declarado `>=3.13,<3.14.1 || >3.14.1`.
- Poetry como backend de build, via `poetry-core`.

Bibliotecas declaradas:

- `docplex` e `cplex`: modelagem e resolução do modelo de otimização.
- `numpy`: vetores, matrizes e cálculos numéricos.
- `pandas`, `openpyxl` e `pyarrow`: leitura/escrita de Excel e Parquet.
- `matplotlib`: geração de gráficos de rotas/estoques.
- `plotly`, `kaleido`, `seaborn`, `nbformat`, `ipykernel`: geração/análise de relatórios e imagens.
- `networkx`, `jinja2`: dependências declaradas; não foi possível determinar a partir do código empacotado onde são usadas.

Bibliotecas opcionais ou condicionais:

- `mpi4py`: usado condicionalmente em `WorkerProcess.py` para `MPIPoolExecutor`. Não está listado em `pyproject.toml`.
- CPLEX precisa estar funcional para `docplex.mp.model.Model.solve()`.

Ferramentas e ambientes:

- PBS/HPC aparece nos scripts `script_memlong.sh`, `script_memshort.sh`, `script_paralela.sh`, `script_parexp.sh` e `script_testes.sh`.
- MPICH é carregado nesses scripts via `module load mpich/4.1.1-gcc-9.4.0`.
- `pre-commit` é configurado no arquivo `.pre-commit-config.yaml`.

Referências cruzadas: `pyproject.toml`, `src/solvers/MultProductProdctionRoutingProblem.py`, `src/solvers/ParticleSwarmOptimization.py`, `src/process/WorkerProcess.py`, `src/process/ProcessResults.py`, `src/reports/performance_fob.py`, `src/reports/performance_weights.py`, `src/reports/gap_analysis.py`, `src/reports/sensitivity.py`, `.pre-commit-config.yaml`, `script_memlong.sh`, `script_memshort.sh`, `script_paralela.sh`, `script_parexp.sh`, `script_testes.sh`.

## Estrutura do projeto

```text
config/
  __init__.py
  config.json
  config.py
scripts/
  generate_reports.py
src/
  helpers/
  log/
  process/
  reports/
  solvers/
tests/
constants.py
main.py
pyproject.toml
run_with_zshrc.sh
script_*.sh
```

Diretórios e arquivos importantes:

- `config/`: configuração central. `Config` aplica defaults, valida controles de execução, faz cache de `config.json` e oferece `get()` e `get_nested()`.
- `scripts/`: comandos auxiliares; `generate_reports.py` executa geração de relatórios por categoria.
- `src/helpers/`: utilitários de parsing, metadata, telemetria e targets.
- `src/log/`: logger próprio com escrita em arquivo e impressão em stdout.
- `src/process/`: pipeline de execução e persistência dos resultados.
- `src/reports/`: geração de tabelas LaTeX e figuras a partir de um arquivo Excel definido por `constants.FILE`.
- `src/solvers/`: modelo exato DOcplex/CPLEX, PSO e auxiliares de viabilidade/relaxação.
- `tests/`: testes unitários com `unittest` e mocks/stubs para evitar dependências pesadas em alguns cenários.
- `constants.py`: define pesos de target, pesos de otimização, valores de `ALPHA` e nome de arquivo Excel usado por relatórios.
- `main.py`: entrada principal da execução.
- `run_with_zshrc.sh`: executa `main.py` com um Python específico, depois de carregar `~/.zshrc`.
- `script_*.sh`: scripts PBS para execução em filas HPC.

Não foi possível determinar a partir do código a estrutura real dos diretórios `data/` e `out/`, porque eles foram excluídos do pacote Repomix.

Referências cruzadas: seção `<directory_structure>` do `repomix-output.xml`, `config/config.py`, `config/config.json`, `scripts/generate_reports.py`, `constants.py`, `main.py`, `run_with_zshrc.sh`, `script_memlong.sh`, `script_memshort.sh`, `script_paralela.sh`, `script_parexp.sh`, `script_testes.sh`.

## Como executar

### Instalação

As dependências Python estão declaradas em `pyproject.toml`. Como o projeto usa `poetry-core` no build-system, uma instalação típica com Poetry seria:

```bash
poetry install
```

Não foi possível determinar a partir do código se existe um `poetry.lock`, ambiente Conda, Dockerfile ou outro procedimento oficial de instalação, porque esses arquivos não aparecem no pacote.

### Configuração

Edite `config/config.json`. Os principais blocos são:

- `solver`: seleção do método, limites, formulação e features do solver; inclui os subblocos `pso`, `matheuristic` e `telemetry`.
- `workers`: `num`.
- `logging`: `level`, com valores `INFO` (padrão), `DEBUG` e `OFF`.
- `instance`: `dir`, `output`, `files`.
- `relaxed_solution`: `replace_model` e `use`; `use=false` mantém a resolução normal do modelo.
- `postprocessing`: `build_target`, `output`.

Exemplo observado:

```json
{
  "solver": {
    "threadsLimit": 1,
    "timeLimit": 3600,
    "method": "GUROBY",
    "multiobjective": true
  },
  "workers": {
    "num": "auto"
  },
  "instance": {
    "dir": "./data/",
    "output": "./out/",
    "files": ["DATA_PRP_5C", "DATA_PRP_10C", "DATA_PRP_20C", "DATA_PRP_30C"]
  }
}
```

Observação: apesar do nome `GUROBY`, o solver implementado usa DOcplex/CPLEX. Não há import de Gurobi no código empacotado.

### Seleção do solver, PSO e matheurística

`solver.method` aceita `GUROBY` ou `PSO` (a validação converte o valor para maiúsculas). `GUROBY` é o nome histórico do solver exato DOcplex/CPLEX. A seleção efetiva também depende de `solver.matheuristic.enabled` e `solver.matheuristic.use_as`:

| `matheuristic.enabled` | `method` | `matheuristic.use_as` | Fluxo executado |
|---|---|---|---|
| `false` | `GUROBY` | qualquer valor aceito | Executa diretamente o solver exato. As opções de PSO não têm efeito. |
| `false` | `PSO` | qualquer valor aceito | Executa o PSO. As opções `pso.use_as_mip_start` e `pso.return_heuristic_result_without_cplex` controlam se haverá solver exato depois. |
| `true` | `GUROBY` ou `PSO` | `final` | Executa TSP para obter uma ordem, o modelo restrito e, se habilitada, a melhoria de rota. Retorna a melhor solução viável entre o modelo restrito e a melhoria; `method` não seleciona outro solver nesse modo. |
| `true` | `GUROBY` | `exact_start` | Executa as etapas da matheurística e passa a melhor solução ao solver exato como MIP start. Se não houver solução inicial viável, o exato ainda pode rodar sem ela. |
| `true` | `PSO` | `pso_start` | Executa as etapas da matheurística e usa a solução como inicialização do PSO. As opções do PSO controlam se haverá depois uma chamada ao solver exato. |

Os valores aceitos de `solver.matheuristic.use_as` são `final`, `exact_start` e `pso_start`. Com a matheurística habilitada, `exact_start` exige `method: "GUROBY"` e `pso_start` exige `method: "PSO"`; as combinações incompatíveis são rejeitadas pela validação. Quando `matheuristic.enabled` é `false`, `use_as` não altera o fluxo.

#### Handoff do PSO para o solver exato

Esta tabela se aplica quando o PSO está rodando diretamente (`method: "PSO"` com matheurística desligada) ou como destino de `pso_start`:

| `pso.use_as_mip_start` | `pso.return_heuristic_result_without_cplex` | Comportamento |
|---|---|---|
| `true` | `false` | Depois do PSO, chama o solver exato usando a melhor solução do PSO como MIP start. O resultado exato é selecionado se for viável e não pior que a solução do PSO; caso contrário, conserva a solução do PSO. |
| `true` | `true` | Retorna a solução do PSO sem chamar o solver exato. |
| `false` | `false` | Retorna a solução do PSO sem chamar o solver exato. |
| `false` | `true` | Retorna a solução do PSO sem chamar o solver exato. |

Se o PSO não tiver uma solução para usar como MIP start, a chamada ao solver exato ainda pode ocorrer sem uma solução inicial. Essas duas opções não mudam o fluxo de `method: "GUROBY"` direto.

#### Features comuns do solver

| Configuração | Efeito |
|---|---|
| `solver.timeLimit` | Limite em segundos do solver exato. Também é usado na etapa exata posterior ao PSO, quando ela ocorre. |
| `solver.threadsLimit` | Número de threads passado ao solver; aceita inteiro positivo ou `null`. |
| `solver.multiobjective` | `true` usa goal programming com targets, desvios e `alpha`; `false` usa a soma ponderada dos custos. |
| `solver.strengthened_bounds` | Ativa bounds fortalecidos da formulação; também pode fornecer bounds à heurística do PSO. |
| `solver.objective_scale` | Fator `K` (padrão `1.0` em `config/config.py`, `100000.0` em `config/config.json`) aplicado ao objetivo multiobjetivo apenas dentro do CPLEX; todo objetivo e limite lido de volta é dividido por `K`. Sem ele, o dual simplex e o primal param antes do ótimo do LP e o limite inferior sai acima do valor válido (até 10% nas relaxações medidas). `FO`, limite e gap mantêm a unidade anterior. Detalhes em `docs/mathematical-model.md`. |
| `solver.total_time_budget` | `false` por padrão. Com `true`, `timeLimit` é o orçamento total de cada tarefa (PSO/matheurística, construção do modelo e MIP): cada chamada ao CPLEX recebe só o tempo restante. Sem ele, `timeLimit` vale para cada solve e o PSO/matheurística somam por fora. |
| `solver.polishing.after_seconds` | `null` por padrão (desligado). Número de segundos após o qual o CPLEX passa a fazer *solution polishing* (`mip.polishafter.time`) no MIP completo; as etapas da matheurística não são afetadas. Com `total_time_budget`, o instante conta desde o início da tarefa. Depois que o polishing começa a árvore deixa de ramificar: o limite inferior fica congelado e só a incumbente melhora. |
| `solver.aggregate_vehicles` | `false` por padrão. Com `true`, o modelo exato remove o índice de veículo de `Z`, `R` e `Q` (a frota vira um único conjunto, com no máximo `V` saídas da planta por período) e reconstrói os veículos na saída. Reduz muito o número de colunas (49.549 contra 238.669 na instância de 20 clientes, 5 veículos e 12 períodos) e elimina a simetria entre veículos. Só vale com veículos idênticos; as etapas da matheurística e a construção de targets por relaxação ignoram a opção; HC1/VC ficam dispensadas. Detalhes em `docs/mathematical-model.md`. |
| `solver.symmetric_routes` | `false` por padrão; exige `solver.aggregate_vehicles`. Com `true`, o MIP completo e a relaxação de `build_target` usam uma variável por aresta (a matriz de distâncias é simétrica nas instâncias PRP 1–30 de 5, 10 e 20 clientes), fluxo líquido de carga com sinal e uma variável de visita por cliente, em vez de arcos `Z` e fluxos `R` por produto (20 clientes: 5.280 colunas contra 45.360). As etapas da matheurística, o PSO e as saídas não mudam: o modelo converte o MIP start e devolve `Z`, `R`, `Q` direcionados. Os cortes de capacidade arredondada por callback são ignorados. Detalhes em `docs/mathematical-model.md`. |
| `solver.first_need_setup_cuts` | `true` por padrão. Para cada produto que precisa produzir, exige ao menos um setup até o primeiro período em que ele é necessário (`sum_{t<=l*} Y >= 1`). Vale para toda solução inteira; no LP faz o setup custar um setup inteiro em vez de uma fração. Também existe em `target_generation.formulation`. Não é criada quando o plano de produção já está fixo. Detalhes em `docs/mathematical-model.md`. |
| `solver.facility_location` | `none` por padrão; `echelon` ou `customer` ligam a reformulação *facility location* do dimensionamento de lotes sobre os requisitos líquidos (`w[p,t,s] <= n[p,s] * Y[p,t]`). Vale para toda solução inteira e só corta setups fracionários. Só vale para o MIP completo: não é criada com plano de produção fixo nem nos estágios restritos da matheurística. Detalhes em `docs/mathematical-model.md`. |
| `solver.aggregated_flow` | `false` por padrão. No estágio restrito da matheurística (ordem do TSP), troca a carga por produto `R` por uma carga total `F` por arco; a relaxação linear é a mesma e o modelo fica menor. `R` é reconstruído depois de resolver. Detalhes em `docs/mathematical-model.md`. |
| `solver.alphas` | `null` (padrão) usa `constants.ALPHA`; uma lista define os valores de `alpha` do experimento. |
| tarefa sem solução | Um MIP ou a matheurística que atinge o limite de tempo sem solução é gravado como resultado (na matheurística `final`, sem `best_bound`): `solution_status = "no_solution"`, `FO`, `gap` e custos vazios e `best_bound` preenchido. Nas análises, conte essas tarefas à parte: médias do pandas as ignoram. |
| `main.py --experiments a,b` | Roda só os experimentos citados; cada script de fila roda um experimento do modelo base: `script_paralela_5c.sh`, `script_paralela_10c.sh`, `script_memshort.sh` (20C, `alpha` 0,01) e `script_memlong.sh` (20C, `alpha` 0,99). |
| experimentos `pso_5c`, `pso_10c`, `pso_20c` e os mesmos com `_a001` | PSO sozinho, sem CPLEX (`return_heuristic_result_without_cplex: true`), mesmos targets dos `base_mip_*`. Sem sufixo: `alpha` 0,99 (`constants.ALPHA`), por `script_paralela_pso.sh`; com `_a001`: `alpha` 0,01, por `script_paralela_pso_a001.sh`. Para em `max_iterations` (1000), com teto de 3600 s em `pso.time_limit`. |
| comparação 20C, MIP isolado | `mip_agg_20c` (sem índice de veículos), `mip_sym_20c` (+ rotas não direcionadas) e `mip_fl_20c` (+ *facility location* `echelon`), todos com `strengthened_bounds`, `first_need_setup_cuts` e `visit_delivery_bounds`; os dois `alpha`, 1 thread, 3600 s, sem *polishing*. Scripts `script_memshort_mip1.sh` (os dois primeiros) e `script_memshort_mip2.sh` (o terceiro). O degrau do modelo base com os mesmos cortes é `base_cuts_20c_*`. |
| comparação 20C, híbridos | `pso_mip_20c` e `matheuristic_mip_20c` (sem solução inicial na matheurística, com melhoria das rotas), ambos sobre a formulação de `mip_fl_20c`; `script_memshort_hybrid.sh`. |
| comparação 20C, matheurística pura | `matheuristic_pure_20c`: `start: none`, melhoria das rotas, com os três cortes, como no estágio restrito do híbrido; `script_paralela_matheuristic.sh`. |
| modelo base com cortes, 20C | `base_cuts_20c_a001` e `base_cuts_20c_a099`: os `base_mip_20c_*` com `strengthened_bounds`, `first_need_setup_cuts` e `visit_delivery_bounds` ligados; `script_par128_base_cuts_a001.sh` e `script_par128_base_cuts_a099.sh` (fila `par128`, 1 nó reservado inteiro, `mpirun -np 33`: 32 tarefas por vez, cerca de 15 GB cada). |
| modelo base com cortes, 10C | `base_cuts_10c`: o `base_mip_10c` com os mesmos três cortes, nos dois `alpha`; `script_paralela_base_cuts_10c.sh`. |
| `solver.visit_delivery_bounds` | `true` por padrão: limita a entrega à visita (`soma_p q <= C * visita` e `q <= teto * visita`). `false` (só sem rotas simétricas) dá a formulação inicial; o ótimo não muda. Aceito também em `target_generation.formulation`. |
| `solver.goal_programming.optimize_f1` | `true` por padrão. Com `false`, f1 sai do critério multiobjetivo (pesos de f2..f5 renormalizados para somar 1 dentro do modelo; o vetor original continua nos resultados), a produção total de cada produto é fixada no mínimo físico e `p1` continua sendo reportado. Não vale em `build_target`. Detalhes em `docs/mathematical-model.md`. |
| `solver.goal_programming.positive_only_deviations` | Escolhe a variante de desvios da formulação exata. Só afeta o modelo quando `multiobjective` está ativo. |
| `solver.symmetry_breaking.hc1` | Ativa a quebra de simetria HC1 no modelo exato e é considerada ao preparar soluções para handoff. |
| `solver.coelho_inequalities` | Adiciona as desigualdades lógicas de Coelho ao modelo exato; não altera as iterações do enxame PSO. |
| `solver.rounded_capacity_inequalities.enabled` | Ativa cortes de capacidade arredondada por callback no solver exato. `node_frequency`, `max_non_root_node`, `max_cuts_per_callback`, `max_cuts_per_non_root_callback` e `min_violation` controlam quando e quantos cortes são separados. |
| `solver.telemetry.enabled` | Habilita gravação de métricas da execução. `save_pso_iterations` controla a gravação das iterações do PSO; os outros campos identificam o experimento e regulam o acompanhamento de gap e bounds. |

#### Opções do PSO e da matheurística

- `solver.pso.swarm_size` e `max_iterations` dimensionam a busca. `inertia`, `cognitive` e `social` (ou seus valores `*_initial` e `*_final`) ajustam o movimento das partículas; `velocity_limit` limita a velocidade.
- `mutation_particle_rate`, `mutation_x_gene_rate`, `mutation_q_gene_rate` e `mutation_sigma_initial`/`mutation_sigma_final` regulam mutação. `stagnation_patience`, `reinitialize_fraction` e `elite_fraction` controlam a resposta à estagnação e a preservação das melhores partículas. `audit_fraction` e `audit_interval` controlam auditorias da população.
- `execution_backend` seleciona `python` ou `numba`; `parallel_workers` controla paralelismo, `jit_warmup` controla o aquecimento JIT e `seed` define a semente aleatória. `max_initial_resample_attempts` limita tentativas de reamostragem na inicialização.
- `pso.time_limit` limita o tempo de busca do PSO; `null` deixa o limite de busca depender de `max_iterations`. `lot_sizing_bounds.enabled` ativa uma relaxação auxiliar para bounds; `use_base_solution` inclui uma solução base e `time_limit` limita essa relaxação (se `null`, usa `solver.timeLimit`). O código força `lot_sizing_bounds.integer_variables` para `false`.
- `solver.pso.decoder.delivery` (`just_in_time` ou `lookahead`, padrão `lookahead`) permite entregar antes do déficit: nivela a carga quando algum período passaria da capacidade da frota e deixa os genes de `Q` cobrirem os próximos `max_cover` períodos de um cliente (limiar `delivery_threshold`, uso máximo da frota `fleet_utilization`). Todas as quantidades extras são cortadas por estoque do cliente, `C` e frota, e a produção segue as entregas. Com isso nenhuma das 801 instâncias do repositório fica sem partícula viável (eram 103). `solver.pso.initial_bias` (`delivery` 3, `production` 1) desloca os genes iniciais para o plano "na hora", e só vale quando a opção correspondente está ativa.
- `solver.pso.decoder.setup_threshold` (`[0, 1)`, padrão `0.5`) e `decoder.routing` (`nearest_neighbor` ou `savings_2opt`, padrão `savings_2opt`) controlam o decodificador das partículas. Com o limiar, um gene de produção cujo sigmoide fique abaixo dele não produz além do necessário, o que permite períodos sem setup; `savings_2opt` agrupa os clientes por economias de Clarke-Wright e melhora cada rota com 2-opt e Or-opt. `setup_threshold: 0`, `routing: nearest_neighbor` e `delivery: just_in_time` reproduzem o decodificador antigo. Na instância `PRP13_C20_P8_V5_T12_S4`, o custo do PSO caiu de 1,20 para 0,35 com essas opções e sem os bounds do PL (`lot_sizing_bounds.enabled: false`). Detalhes em `docs/heuristica.md`.
- `solver.matheuristic.start` (`legacy`, `decoder`, `pso` ou `none`, padrão `decoder`) escolhe a solução inicial do estágio restrito: `decoder` usa o decodificador do PSO com entregas "na hora" e produção mínima; `pso` roda o PSO e parte da melhor partícula; `none` não constrói solução e resolve o estágio restrito sem MIP start. Com `solver.aggregate_vehicles: true`, os estágios restrito e de melhoria usam o modelo sem índice de veículo (29 mil variáveis contra 137 mil na S4), e a melhoria passa a minimizar o objetivo configurado quando `multiobjective` está ligado. Na S4 isso levou o objetivo da matheurística sozinha de 24,6 para 0,25. Detalhes em `docs/matheuristic.md`.
- `solver.matheuristic.tsp.time_limit` e `restricted.time_limit` limitam as etapas TSP e do modelo restrito. `route_improvement.enabled` ativa ou pula a melhoria de rota, limitada por `route_improvement.time_limit`. `debug.enabled` solicita dados intermediários adicionais.
- `solver.pso.initialization_mix` e `repair_on_update` aparecem na configuração, mas não são consultados pelo fluxo atual do código.

Com a matheurística habilitada, `postprocessing.build_target: true` e `relaxed_solution.use: true` são incompatíveis. Além disso, `postprocessing.build_target: true` com `solver.multiobjective: true` é rejeitado durante a preparação da execução.

Na configuração presente em `config/config.json`, `method` é `PSO`, mas `matheuristic.enabled` está `true` e `use_as` está `final`. Portanto, executam-se as etapas da matheurística até a solução final; o PSO não é chamado e `pso.use_as_mip_start` não entra em ação.

### Execução local

```bash
python main.py
```

Também existe o wrapper:

```bash
./run_with_zshrc.sh
```

Esse wrapper carrega `~/.zshrc` e usa `PYTHON_BIN` se definido; caso contrário usa um caminho absoluto de virtualenv Poetry presente no script. Esse caminho é específico da máquina do autor e pode não existir em outro ambiente.

### Consolidação independente de resultados

Para consolidar planilhas Excel já existentes sem executar a otimização, informe a
pasta de resultados:

```bash
python scripts/generate_union_results.py --input-dir out
```

O comando procura planilhas `.xlsx` recursivamente, ignora arquivos de targets e
consolidados anteriores, e grava `<run_tag>-union_results.xlsx` na própria pasta.
Ele não gera nem mescla `targets.xlsx`.

### Execução com MPI/HPC

Os scripts PBS executam:

```bash
mpirun python -m mpi4py.futures main.py
```

Eles também carregam `mpich/4.1.1-gcc-9.4.0`, ativam `phd3/bin/activate` e usam filas PBS como `memlong`, `memshort`, `paralela`, `parexp` e `testes`.

#### Vários experimentos num único job

Para comparar configurações sem voltar à fila a cada uma, `config/config.json` aceita a chave de topo `experiments`: uma lista de `{"name", "overrides"}`. `overrides` é um recorte parcial do próprio config, mesclado em profundidade sobre a base (listas substituem), então nada é duplicado. Exemplo:

```json
"experiments": [
  {"name": "pso_mip_polish", "overrides": {"solver": {"polishing": {"after_seconds": 3000}}}},
  {"name": "matheuristic", "overrides": {"solver": {"matheuristic": {"enabled": true, "use_as": "final"}}}}
]
```

- Cada experimento roda por completo (inclusive o `union_results`) antes do próximo e grava em `<instance.output>/<name>/` (`./out/pso_mip_polish/`). Os nomes usam letras, números, `_` e `-`; `instance.output`, `workers` e `experiments` não podem ser sobrescritos. Todos os experimentos são validados antes de rodar qualquer coisa.
- Sem `experiments`, o comportamento é o de sempre: uma execução, saída em `instance.output`.
- O `union_results` de cada experimento traz as colunas `experiment`, `experiment_fingerprint`, `experiment_run_tag`, `instance_key`, `task_key` (`instância|peso|alpha`) e `row_key` (`task_key|período`). `task_key` e `row_key` são iguais em todos os experimentos para a mesma instância, peso e alpha, e servem para parear linhas na análise. `hash_file` e `hash_row` carregam a mesma informação.
- Cada pasta tem `experiment_state.json` (`status`, `fingerprint`, `run_tag`, `union_path`, tarefas esperadas e encontradas). Numa nova submissão, um experimento só é pulado se o `union_results` apontado pelo estado existe e traz o nome do experimento, o mesmo `fingerprint` (hash do config resolvido, sem `workers` e `logging`, mais o sha256 do `targets.xlsx` quando a execução o lê; o hash fica em `targets_sha256` no estado) e todas as tarefas esperadas. Regerar os targets com o mesmo config refaz o experimento. Se o config do experimento mudou, a pasta anterior é movida para `<name>.stale-<data>` (nada é apagado) e o experimento recomeça limpo. Experimentos incompletos ou com falha são refeitos, e o processo termina com código 1 se algum falhou.
- Os workers MPI recebem o config resolvido de cada tarefa (`config_json`) e o aplicam antes de resolver a instância; um único `MPIPoolExecutor` é reutilizado por todos os experimentos.

### Geração de relatórios

Para gerar relatórios:

```bash
python scripts/generate_reports.py --out-dir out
```

É possível limitar os relatórios:

```bash
python scripts/generate_reports.py --out-dir out --only fob weights gap sensitivity
```

Os relatórios leem `out/<FILE>`, onde `FILE` é definido em `constants.py` como `2026-04-19.xlsx`.

### GitHub Pages / Reports

Os relatórios HTML interativos são gerados diretamente em `docs/reports/<nome-do-relatorio>/index.html`; os PNG/SVG e as tabelas LaTeX continuam sendo gravados em `out/`. A página inicial fica em `docs/index.html` e usa caminhos relativos, funcionando também na URL de um GitHub Pages de projeto.

Para gerar os relatórios HTML a partir do Excel consolidado:

```bash
python scripts/generate_reports.py --out-dir out
```

Também é possível selecionar categorias: `python scripts/generate_reports.py --out-dir out --only fob weights`. Depois de revisar os arquivos em `docs/`, adicione-os, faça commit e push na branch `develop`; não há commit, push ou deploy automático. Para adicionar um novo relatório HTML, acrescente o gerador ao runner, grave seu `index.html` em um subdiretório de `docs/reports/` e inclua um cartão com link relativo em `docs/index.html`.

Para visualizar localmente, a partir da raiz do repositório, use um servidor HTTP simples (necessário para testar os mesmos caminhos relativos do Pages):

```bash
python -m http.server 8000 --directory docs
```

Abra `http://localhost:8000/`. No GitHub, configure manualmente `Settings → Pages → Build and deployment → Deploy from a branch → develop → /docs`.

### Testes

O runner oficial é `pytest`, que também coleta os testes legados baseados em `unittest`:

```bash
source "$HOME/.zshrc" && PYTHONPATH=. poetry run pytest
```

Referências cruzadas: `pyproject.toml`, `config/config.json`, `config/config.py`, `main.py`, `run_with_zshrc.sh`, `script_memlong.sh`, `script_memshort.sh`, `script_paralela.sh`, `script_parexp.sh`, `script_testes.sh`, `scripts/generate_reports.py`, `constants.py`, `tests/test_worker_process_mpi.py`, `tests/test_process_results.py`.

## Fluxo geral

1. `main.py` cria o contexto com `build_runtime_context()`.
2. `RuntimeContext` carrega a configuração, cria o `run_tag` e normaliza os controles de execução.
3. `RuntimeContext` remove `output/logs` se existir e inicia `Logger`.
4. `RuntimeContext.build_instances()` expande `instance.files`: se o item contém `.dat`, trata como arquivo específico; caso contrário lista arquivos dentro de `instance.dir + pasta`.
5. Arquivos `PRP` com índice maior ou igual a 31 são ignorados.
6. Para cada arquivo restante, `RuntimeContext` cria diretório de saída por instância e monta a lista `instancies`.
7. `WorkerProcess.run_parallel()` expande cada instância para todas as combinações de pesos e `ALPHA`.
8. Se `mpi4py` estiver disponível, `WorkerProcess` usa um único `MPIPoolExecutor` para todas as tarefas; caso contrário executa sequencialmente.
9. Cada tarefa chama `InstanceProcess.process()`.
10. `InstanceProcess` lê a instância com `ReadPrpFile`, adiciona `weight`, `alpha` e `targets`, constrói o solver e chama `solver()`.
11. O solver cria variáveis, objetivo, restrições e resolve o modelo.
12. `InstanceProcess` extrai resultados com `getResults()` do solver.
13. `ProcessResults.getResults()` grava um Excel de objetivos por período e um Parquet detalhado com variáveis `Z`, `X`, `Y`, `I`, `R`, `Q`, `P`.
14. Depois da execução, `PostProcessingProcess.union_results()` consolida os `.xlsx` em uma planilha de união.
15. Se `postprocessing.build_target=true`, `RuntimeContext` só chama `PostProcessingProcess.build_target()` após uma consolidação válida.

```mermaid
sequenceDiagram
    participant Main as main.py
    participant Config as Config
    participant Worker as WorkerProcess
    participant Instance as InstanceProcess
    participant Reader as ReadPrpFile
    participant Solver as MPPRP
    participant Results as ProcessResults
    participant Post as PostProcessingProcess

    Main->>Config: get_nested(...)
    Main->>Worker: run_parallel(instancies, solver)
    Worker->>Worker: combina instâncias x pesos x ALPHA
    Worker->>Instance: process()
    Instance->>Reader: read .dat
    Reader-->>Instance: dataSet
    Instance->>Solver: construir modelo
    Instance->>Solver: solver(timeLimit, numThreads)
    Solver-->>Instance: getResults()
    Instance->>Results: getResults(...)
    Results-->>Instance: Excel + Parquet
    Main->>Post: union_results(...)
    Post-->>Main: planilha consolidada
    Main->>Post: build_target() se configurado
```

Referências cruzadas: `main.py`, `src/process/WorkerProcess.py`, `src/process/InstanceProcess.py`, `src/helpers/ReadPrpFile.py`, `src/helpers/TargetsLoader.py`, `src/solvers/MultProductProdctionRoutingProblem.py`, `src/process/ProcessResults.py`, `src/process/PostProcessingProcess.py`, `constants.py`.

## Estrutura de módulos

### `config`

`config/config.py` define `Config`, uma classe estática com cache interno `_data`. O método `load()` normaliza defaults e valida os controles de execução antes de armazenar `config/config.json`. `get()` acessa uma chave de topo e `get_nested()` percorre chaves aninhadas. Os defaults específicos do PSO e da telemetria permanecem nos seus módulos.

Referências cruzadas: `config/__init__.py`, `config/config.py`, `config/config.json`.

### `src/helpers`

- `ReadPrpFile.py`: parser de arquivos `.dat`. Extrai número de clientes, produtos, veículos e períodos, além de parâmetros `B`, `b_p`, `c_p`, `s_p`, `M`, `U_pi`, `I_pi0`, `h_pi`, `C`, `f`, `a_ik`, `coordXY` e `d_pit`.
- `TargetsLoader.py`: normaliza caminhos de instância e carrega `targets.xlsx` por arquivo, exigindo coluna `file`.
- `InstanceMetadata.py`: extrai metadados do nome de arquivo com regex `PRP(\d+)_C(\d+)_P(\d+)_V(\d+)_T(\d+)_S(\d+)` e adiciona `instancia`, `clientes`, `produtos`, `veiculos`, `periodos`, `seeds` e `classe`.

Referências cruzadas: `src/helpers/ReadPrpFile.py`, `src/helpers/TargetsLoader.py`, `src/helpers/InstanceMetadata.py`, `src/helpers/SolverTelemetry.py`, `src/process/InstanceProcess.py`.

### `src/process`

- `ExperimentRunner.py`: roda os `experiments` do config em sequência (pasta, estado, retomada e `union_results` por experimento) com um único executor MPI.
- `WorkerProcess.py`: cria tarefas para cada instância, peso e alpha; carrega targets; usa um único executor MPI (próprio ou compartilhado) ou fallback sequencial; aplica o config do experimento carregado em cada tarefa.
- `RuntimeContext.py`: prepara configuração, `run_tag`, logger e instâncias; finaliza a consolidação e protege a geração de targets.
- `InstanceProcess.py`: encapsula a execução de uma instância: leitura, criação do solver, solve, extração, escrita de resultados e cleanup.
- `ProcessResults.py`: transforma variáveis do solver em planilhas e registros Parquet. Calcula `f1` a `f5`, hashes e custos auxiliares.
- `PostProcessingProcess.py`: consolida `.xlsx`, adiciona metadados, mescla targets quando disponíveis e gera targets por ideal/nadir quando solicitado.

Referências cruzadas: `src/process/WorkerProcess.py`, `src/process/InstanceProcess.py`, `src/process/ProcessResults.py`, `src/process/PostProcessingProcess.py`, `main.py`.

### `src/solvers`

- `MultProductProdctionRoutingProblem.py`: solver principal com DOcplex/CPLEX. Define variáveis `X`, `Y`, `I`, `Z`, `R`, `Q`, variáveis de desvio `positive`, `negative` e `lambda_`; cria objetivo e restrições; resolve e extrai resultados.
- `ParticleSwarmOptimization.py`: solver PSO com heurística de partículas viáveis, telemetria e opção de usar CPLEX após a busca.
- `FeasibleParticleHeuristic.py` e `LotSizingRelaxation.py`: componentes de suporte à construção de partículas e aos bounds relaxados.

Referências cruzadas: `src/solvers/MultProductProdctionRoutingProblem.py`, `src/solvers/ParticleSwarmOptimization.py`, `src/solvers/FeasibleParticleHeuristic.py`, `src/solvers/LotSizingRelaxation.py`, `src/process/InstanceProcess.py`.

### `src/reports`

Os relatórios partem de `read_results_df()`, que lê `out/<constants.FILE>`, remove pesos de target puros, cria labels de peso por `weight_hash`, calcula desvios relativos quando há colunas `p*` e `f*_target`, e calcula `f_sum_t`.

Geradores:

- `performance_fob.py`: perfil de desempenho por objetivos `desv_rel_targ_1` a `desv_rel_targ_5`.
- `performance_weights.py`: perfis de desempenho por pesos, tabelas de vencedores e mapeamento de pesos.
- `gap_analysis.py`: tabela LaTeX de gap médio por alpha, peso, clientes e classe, removendo outliers por IQR.
- `sensitivity.py`: tabelas LaTeX de sensibilidade `ct` por clientes e classe.

Referências cruzadas: `src/reports/utils.py`, `src/reports/performance_fob.py`, `src/reports/performance_weights.py`, `src/reports/gap_analysis.py`, `src/reports/sensitivity.py`, `src/reports/__init__.py`, `scripts/generate_reports.py`, `constants.py`.

## Convenções

Configuração:

- A configuração é centralizada em `config/config.json`.
- O código usa `Config.get_nested(...)` em vez de passar todos os parâmetros explicitamente.

Dados e nomes de instância:

- O parser espera arquivos `.dat` com seções textuais específicas, como `Number of Customers`, `B =`, `U_pi =`, `coordXY =` e `d_pit =`.
- Metadados são extraídos de nomes no formato `PRP{instancia}_C{clientes}_P{produtos}_V{veiculos}_T{periodos}_S{seed}`.
- A execução principal ignora arquivos `PRP` cuja instância seja `>=31`; `RuntimeContext.build_instances(...)` aplica esse filtro antes de criar diretórios de saída.

Pesos e alpha:

- `constants.WEIGHTS_OPTIMIZE` contém seis vetores de cinco pesos.
- `constants.WEIGHTS_TARGET` contém cinco vetores unitários.
- `constants.ALPHA` contém `[0.01, 0.99]`.
- `WorkerProcess` resolve os pesos uma vez no início de cada `run_parallel()`: usa `WEIGHTS_TARGET` quando `postprocessing.build_target` é verdadeiro e `WEIGHTS_OPTIMIZE` caso contrário.
- `WorkerProcess` recebe o `Logger` diretamente no construtor.

Saídas:

- Cada execução por instância/peso/alpha grava um Excel nomeado por hash com sufixo `_fobs.xlsx`.
- Os Excels individuais e a consolidação incluem `commit_hash`, os 6 primeiros
  caracteres do commit associado a cada linha; arquivos antigos sem essa
  informação ficam com o campo vazio.
- Cada linha de resultado também inclui `config_hash`; a aba `run_configs` guarda
  o JSON efetivo normalizado uma vez por hash, inclusive na consolidação.
- Variáveis detalhadas são gravadas em `parquets/<hash>_fobs.parquet`.
- A consolidação gera `<run_tag>-union_results.xlsx` ou `union_results.xlsx` no modo `build_target`.
- `targets.xlsx` é lido/escrito em `postprocessing.output`.
- Se a consolidação falhar durante `build_target`, a entrada principal registra o erro e encerra antes de tentar gerar `targets.xlsx`.

Logging:

- Logs ficam em `output/logs`.
- O logger imprime em stdout e grava em arquivo usando o mesmo nível configurado.
- `INFO` registra informações, avisos e erros; `DEBUG` inclui diagnósticos detalhados; `OFF` preserva apenas avisos e erros.

Estilo e nomenclatura:

- Há nomes com grafia inconsistente preservada no código, por exemplo `Prodction`, `Instancie`, `crateObjectiveFunction`, `creteInventoryBalancingInventoryCustomers` e `generteRelax`.
- Essa documentação não renomeia esses símbolos porque eles fazem parte da API interna existente.

Não foi possível determinar a partir do código uma convenção formal de lint/format além do arquivo `.pre-commit-config.yaml`, cujo conteúdo completo deve ser consultado antes de alterar padrões de estilo.

Referências cruzadas: `config/config.json`, `config/config.py`, `constants.py`, `main.py`, `src/helpers/ReadPrpFile.py`, `src/helpers/InstanceMetadata.py`, `src/process/WorkerProcess.py`, `src/process/ProcessResults.py`, `src/process/PostProcessingProcess.py`, `src/log/Logger.py`, `.pre-commit-config.yaml`.

## Pontos de entrada

Pontos de entrada executáveis observados:

- `main.py`: entrada principal para processamento de instâncias e pós-processamento.
- `scripts/generate_reports.py`: entrada para geração de relatórios.
- `run_with_zshrc.sh`: wrapper local para `main.py`.
- `script_memlong.sh`, `script_memshort.sh`, `script_paralela.sh`, `script_parexp.sh`, `script_testes.sh`: scripts PBS que executam `main.py` via MPI.
- Testes unitários executáveis com `pytest`: `tests/test_process_results.py`, `tests/test_worker_process_mpi.py` e demais arquivos `tests/test_*.py`.

Pontos de entrada internos relevantes:

- `WorkerProcess.run_parallel()`: expande tarefas e executa com MPI ou sequencialmente.
- `process()` em `WorkerProcess.py`: função submetida ao executor MPI.
- `InstanceProcess.process()`: executa uma instância individual.
- `MultProductProdctionRoutingProblem.solver()`: monta e resolve o modelo principal.
- `PostProcessingProcess.union_results()` e `PostProcessingProcess.build_target()`: consolidam saídas e targets.

Referências cruzadas: `main.py`, `scripts/generate_reports.py`, `run_with_zshrc.sh`, `script_memlong.sh`, `script_memshort.sh`, `script_paralela.sh`, `script_parexp.sh`, `script_testes.sh`, `src/process/WorkerProcess.py`, `src/process/InstanceProcess.py`, `src/solvers/MultProductProdctionRoutingProblem.py`, `src/process/PostProcessingProcess.py`, `tests/test_process_results.py`, `tests/test_worker_process_mpi.py`.

## Dependências externas

### Solver de otimização

O modelo é construído com `docplex.mp.model.Model` e resolvido por `model.solve()`. A dependência `cplex` está declarada em `pyproject.toml`. Não há integração com Gurobi no código empacotado, apesar do valor de configuração `method: "GUROBY"` e do nome de branch de solver em `InstanceProcess.solverInstancie()`.

Referências cruzadas: `pyproject.toml`, `config/config.json`, `src/solvers/MultProductProdctionRoutingProblem.py`, `src/process/InstanceProcess.py`.

### MPI e ambiente HPC

`WorkerProcess.py` tenta importar `mpi4py` e `MPIPoolExecutor`. Se a importação falhar, define `MPI_BOOL=False` e executa as tarefas sequencialmente. Os scripts PBS usam `mpirun python -m mpi4py.futures main.py`; quando MPI está disponível, todas as tarefas são submetidas a um único executor.

Referências cruzadas: `src/process/WorkerProcess.py`, `script_memlong.sh`, `script_memshort.sh`, `script_paralela.sh`, `script_parexp.sh`, `script_testes.sh`.

### Sistema de arquivos

O pipeline depende de:

- diretório de instâncias em `config.instance.dir`;
- diretório de saída em `config.instance.output`;
- planilha `targets.xlsx` em `config.postprocessing.output` quando targets existem;
- arquivo `out/<constants.FILE>` para relatórios.

`RuntimeContext.build_instances()` cria diretórios por instância elegível e `PostProcessingProcess.build_target()` cria o diretório de targets. O pacote não inclui dados reais.

Referências cruzadas: `config/config.json`, `main.py`, `src/helpers/TargetsLoader.py`, `src/process/PostProcessingProcess.py`, `src/reports/utils.py`, `constants.py`.

### Git

`RuntimeContext` chama `git rev-parse HEAD` para compor o `run_tag`. Se falhar, usa `000000`.

Referências cruzadas: `main.py`.

### Exportação de figuras

Relatórios usam Plotly/Kaleido para imagens. `performance_weights.py` implementa fallback com Chrome headless, buscando executáveis como `google-chrome`, `chromium`, `/Applications/Google Chrome.app/...` e Chrome for Testing em um caminho de macOS.

Referências cruzadas: `src/reports/performance_fob.py`, `src/reports/performance_weights.py`, `pyproject.toml`.

## Referências cruzadas

Esta documentação foi gerada exclusivamente a partir dos arquivos presentes em `repomix-output.xml`. As principais evidências por tema são:

- Objetivo e modelo: `src/solvers/MultProductProdctionRoutingProblem.py`, `src/helpers/ReadPrpFile.py`, `README.md`.
- Configuração: `config/config.json`, `config/config.py`.
- Execução principal: `main.py`, com preparação em `src/process/RuntimeContext.py`.
- Paralelismo e MPI: `src/process/WorkerProcess.py`, scripts `script_*.sh`.
- Leitura de dados: `src/helpers/ReadPrpFile.py`.
- Targets: `src/helpers/TargetsLoader.py`, `src/process/PostProcessingProcess.py`.
- Resultados: `src/process/ProcessResults.py`, `src/process/PostProcessingProcess.py`.
- PSO e auxiliares: `src/solvers/ParticleSwarmOptimization.py`, `src/solvers/FeasibleParticleHeuristic.py`, `src/solvers/LotSizingRelaxation.py`.
- Relatórios: `scripts/generate_reports.py`, `src/reports/*.py`, `constants.py`.
- Dependências: `pyproject.toml`.
- Testes: `tests/test_process_results.py`, `tests/test_worker_process_mpi.py`.
