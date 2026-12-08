# Migração do notebook exploratório para o pacote

Este documento descreve a relação entre o notebook exploratório (`pinn_tcc_laplace_poisson_2d.ipynb`, tag `v0.1.0-exploratorio`) e o pacote `parallel_pinns`, e registra as diferenças entre a implementação e a arquitetura proposta no TCC (§3.2, §3.3 e §3.6).

## Versionamento

O notebook exploratório foi preservado como tag anotada, e não como branch. A tag fixa o código e os resultados exploratórios em um único commit imutável, o que evita a manutenção de duas linhas de desenvolvimento divergentes. O pacote é desenvolvido em `main`, e o código da execução final do TCC 2 é identificado pela tag `v0.2.0-execucao-final`. As versões seguem o [Versionamento Semântico](https://semver.org/lang/pt-BR/), e o histórico está em [`CHANGELOG.md`](../../CHANGELOG.md).

A organização do repositório segue as recomendações do [Python Packaging User Guide](https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/) para o layout `src/` e de Wilson et al., [*Good enough practices in scientific computing*](https://doi.org/10.1371/journal.pcbi.1005510) (PLOS Comput. Biol., 2017), para a separação entre notebooks e código reutilizável.

## Verificação da migração

A migração manteve os nomes das funções e não alterou nenhuma operação numérica. Isso é verificado por dois testes:

- `tests/test_regressao_v0.py` lê o notebook da tag com `git show`, reconstrói os módulos que ele gerava (`pinn_comum.py`, `pinn_xpinn.py`, `ddp_pinn.py` e `tarefa_pinn.py`) e executa, com eles e com o pacote, os mesmos casos de 70 iterações: PINN monolítica com contorno fraco, exato e transfinito, XPINN, DDP com dois processos, XPINN distribuído e treino em `float64`. As métricas, a perda em cada iteração e o hash dos parâmetros finais devem ser idênticos. A referência é gerada por `tests/regressao/gerar_referencia_v0.py` e versionada em `tests/data/referencia_v0.json`.
- `tests/test_regressao_v0_completa.py` (`pytest -m lento`) repete execuções de 5000 iterações e as compara com os arquivos `.json` desta pasta.

Além disso, as 180 execuções da execução final que repetem configurações da versão exploratória produziram métricas idênticas às registradas nesta pasta.

## Correspondência entre o notebook e o pacote

| Notebook | Pacote |
|---|---|
| `criar_problema`, `phi` e os benchmarks | `physics.pdes` |
| `laplaciano` | `physics.operators` |
| `pontos_colocacao`, `pontos_contorno`, `grade_interior`, `distancia_contorno` | `physics.geometry` |
| `ContornoExato`, `ContornoTransfinito` | `physics.boundary_conditions` |
| `criar_rede`, `n_parametros`, `largura_iso_parametro` | `models.networks` |
| `XPINN`, `agrupar_por_subdominio`, `pontos_interface` | `models.xpinn` |
| `otimizar` | `training.optimizer` |
| `treinar_pinn` | `training.trainer` |
| `treinar_xpinn` | `training.xpinn_trainer` |
| `avaliar`, `balanco_global`, `time_to_solution` | `analysis.metrics` |
| `coeficientes_seno`, `metricas_espectrais` | `analysis.fourier` |
| `saltos_interface`, `residuo_por_subdominio` | `analysis.interface` |
| `resolver_fdm` | `references.finite_difference` |
| `resumo_log`, `comparar_pareado`, `tost_log`, `hodges_lehmann`, `falhou` | `statistics.hypothesis_tests` |
| `comparar_ordem` | `statistics.hypothesis_tests.comparar_razao` |
| `rodar_ddp`, `rodar_ddp_lote`, `porta_livre`, `cpu_do_rank` | `parallel.distributed` |
| `rodar_fila`, `arquivo_tarefa`, `PADRAO_TAREFA` | `parallel.task_queue` |
| `ajustar_amdahl` | `utils.metrics` |
| `ddp_pinn.py` (gerado pelo notebook) | `cli.train_parallel` |
| `tarefa_pinn.py` (gerado pelo notebook) | `cli.run_task` |

No pacote, as funções de estatística retornam valores em vez de imprimi-los, e `criar_problema` lança `ValueError` para um benchmark desconhecido.

## Diferenças em relação à arquitetura proposta no TCC

Os módulos do pacote correspondem às camadas descritas na §3.2 do TCC: física (`physics`), aproximador neural (`models`), treinamento (`training`), paralelismo (`parallel`), análise (`analysis`), referências (`references`), estatística (`statistics`) e registro de experimentos (`tracking`). A implementação difere da proposta nos pontos a seguir.

**Paralelismo de dados.** A proposta previa DDP com NCCL em várias GPUs. A máquina disponível tem uma única GPU, de modo que o DDP foi implementado em CPU com o backend `gloo`, com um processo por núcleo físico.

**XPINN distribuído.** A proposta previa troca de informação apenas nas interfaces, via MPI (`parallel/domain_decomposition.py`). Foi implementada a distribuição por replicação de parâmetros: cada processo calcula a perda de seus subdomínios e os gradientes são somados por all-reduce. Essa escolha mantém o L-BFGS idêntico ao caso sequencial, pois o método depende de produtos internos e de uma busca de linha sobre a perda global. O esquema por interface fica como trabalho futuro, e a RQ4 não foi avaliada.

**Biblioteca.** A proposta citava o DeepXDE. A implementação usa PyTorch diretamente, para controlar o particionamento dos pontos, o determinismo e a formulação fraca do contorno.

**Amostragem.** A reamostragem adaptativa por resíduo (§3.3) não foi implementada, por não fazer parte das hipóteses testadas. Os pontos de colocação são gerados por hipercubo latino e permanecem fixos durante o treino.

**Ambiente e registro.** Não foram incluídos Docker, `docker-compose` nem devcontainer. O ambiente é fixado pelo `uv.lock`, e a plataforma é registrada nos manifestos. O registro previsto com Weights & Biases ou MLflow foi substituído por um arquivo `.json` por execução e um manifesto por experimento, versionados no git, com a configuração, o commit, as versões das bibliotecas e a plataforma.

**Referência numérica.** O método de elementos finitos (`references/fem.py`) não foi implementado. O erro é medido em relação à solução analítica, e o método de diferenças finitas de 5 pontos é usado apenas para verificar o cálculo das métricas.

**Estatística.** No lugar do bootstrap (`statistics/bootstrap.py`, `uncertainty.py`) e da média e do desvio padrão aritméticos (§3.4), a análise é feita em escala log10: média geométrica, fator de dispersão, intervalo $t$, TOST, Wilcoxon e Hodges–Lehmann. Os erros variam em ordens de grandeza entre sementes, e as hipóteses são testadas por comparações pareadas.

**Benchmarks.** Em vez de um pacote `benchmarks/` com um problema multiescala, os problemas L0, P0, P1, P2($n$) e L1($m$) estão em `physics/pdes.py`. O P2($n$), com frequência $n$ variável, é o problema de alta frequência usado na H2.

**Análise espectral.** A proposta previa a FFT do erro em intervalos de épocas (`analysis/fourier.py`). Foi adotada a DST-I do campo, cujos coeficientes de seno são exatos para a condição de Dirichlet no quadrado; $E_n$ e $E_1$ são registrados ao longo do treino.

**Organização dos scripts.** Os diretórios `scripts/` e `evaluation/`, `utils/plotting.py` e os `loggers` foram substituídos por `cli/`, `analysis/` e pelos notebooks de resultados.
