# Parallel PINNs for elliptic PDEs

Implementação das redes neurais informadas pela física (PINNs) usadas no TCC *Paralelismo em PINNs para resolução de EDPs elípticas*. O pacote `parallel_pinns` resolve problemas de Laplace e de Poisson com condição de Dirichlet no domínio $(0,1)^2$ por três abordagens:

- PINN monolítica;
- paralelismo de dados com `DistributedDataParallel` (DDP), em CPU, com o backend `gloo`;
- decomposição de domínio (XPINN), sequencial ou distribuída entre processos.

O repositório contém também as configurações dos experimentos, os resultados da execução final do TCC 2 e os notebooks que geram as tabelas e as figuras do texto.

## Estrutura

```
src/parallel_pinns/
  physics/      benchmarks, operador laplaciano, pontos de colocação e contorno imposto
  models/       MLP e XPINN
  training/     laço de otimização (Adam e L-BFGS) e treino da PINN e do XPINN
  analysis/     métricas de erro, análise espectral (DST-I), balanço global e saltos na interface
  references/   solução de referência por diferenças finitas
  statistics/   resumo em escala log10, TOST, Wilcoxon e Hodges–Lehmann
  parallel/     lançamento do DDP e fila de treinos independentes
  tracking/     leitura das configurações, execução dos experimentos e manifestos
  utils/        determinismo, precisão float64 e lei de Amdahl
  cli/          pontos de entrada (python -m parallel_pinns.cli.<módulo>)
configs/        configurações YAML dos experimentos (ver configs/README.md)
results/final/  resultados da execução final: um .json por execução e um manifesto por experimento
notebooks/
  01_resultados.ipynb          tabelas da versão exploratória
  02_resultados_finais.ipynb   tabelas e figuras do TCC 2
  figuras/                     figuras do notebook 02 em PDF
  exploratorio/                notebook exploratório e seus resultados
tests/          testes automatizados
```

## Instalação

São necessários Python 3.11 ou superior e as dependências listadas em `pyproject.toml`. O arquivo `uv.lock` fixa as versões usadas na geração dos resultados (PyTorch 2.13.0 com CUDA 13.2, NumPy 2.4.6 e SciPy 1.16.3):

```
uv sync --extra dev
```

Sem o `uv`, a instalação equivalente é `pip install -e ".[dev]"`.

## Testes

```
pytest
pytest -m lento
```

O primeiro comando executa os testes de física e numérica, de estatística, de configuração e a regressão curta, em cerca de 3 minutos. O segundo executa a regressão com o orçamento completo de 5000 iterações e leva dezenas de minutos.

## Experimentos

Cada experimento é descrito por um arquivo YAML em `configs/`, cujo formato está documentado em [`configs/README.md`](configs/README.md). Um experimento isolado é executado com:

```
python -m parallel_pinns.cli.run_experiment configs/exploratorio/h2_confirmatorio.yaml
```

e um conjunto de experimentos, com:

```
python -m parallel_pinns.cli.run_all "configs/final/*.yaml"
```

Cada execução grava um arquivo `.json` com a configuração, as métricas, o tempo de treino e o histórico de avaliações. O nome do arquivo é derivado da configuração; execuções que já possuem resultado não são repetidas, o que permite retomar uma execução interrompida. Ao final, cada experimento grava `manifesto_<nome>.json` com o commit, as versões das bibliotecas e a plataforma.

O pacote também pode ser usado diretamente:

```python
from parallel_pinns.analysis import avaliar
from parallel_pinns.physics import criar_problema
from parallel_pinns.training import treinar_xpinn

prob = criar_problema("P2", n=15)
rede, hist, tempo = treinar_xpinn(prob, M=4, lam_i=0.03, N_f=3719, N_b=544)
print(avaliar(rede, prob)["L2"])
```

O DDP é lançado por `parallel_pinns.parallel.rodar_ddp`, que cria um processo por rank com as variáveis de ambiente do `torch.distributed`. Treinos independentes são distribuídos por `parallel_pinns.parallel.rodar_fila`, com uma tarefa na GPU e uma por núcleo físico da CPU.

## Resultados do TCC 2

A execução final compreende os 14 experimentos de `configs/final/`, que somam 570 execuções. Ela foi realizada em 25/11/2026 a partir do commit `540f1a4`, identificado pela tag `v0.2.0-execucao-final` e registrado em todos os manifestos. Os resultados estão em `results/final/`. As tabelas e as figuras do texto são geradas por [`notebooks/02_resultados_finais.ipynb`](notebooks/02_resultados_finais.ipynb), que apenas lê esses arquivos.

Em `main`, o conteúdo do commit `540f1a4` corresponde ao commit `978a6c8`, pois a integração por rebase gerou novos identificadores. Para obter o código exato da execução:

```
git checkout v0.2.0-execucao-final
```

## Versão exploratória

Os resultados preliminares foram obtidos com um notebook monolítico, preservado na tag `v0.1.0-exploratorio` e copiado em [`notebooks/exploratorio/`](notebooks/exploratorio/). O teste `tests/test_regressao_v0.py` reconstrói o código desse notebook a partir da tag e verifica que o pacote produz resultados idênticos bit a bit. A correspondência entre as funções do notebook e os módulos do pacote, assim como as diferenças em relação à arquitetura proposta no TCC, estão descritas em [`notebooks/exploratorio/MIGRACAO.md`](notebooks/exploratorio/MIGRACAO.md).

## Plataforma

Os resultados foram obtidos em um Intel Xeon E5-2620 v3 (6 núcleos físicos) com uma GPU NVIDIA GeForce GTX 1660, sob Windows 10, com Python 3.11.5, PyTorch 2.13.0, NumPy 2.4.6 e SciPy 1.16.3. A igualdade bit a bit dos resultados só é garantida na mesma plataforma e com as mesmas versões de bibliotecas.
