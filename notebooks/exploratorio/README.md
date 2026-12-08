# Versão exploratória

Esta pasta contém uma cópia do notebook `pinn_tcc_laplace_poisson_2d.ipynb` (107 células) e dos arquivos `.json` de resultado que ele reutiliza: DDP, XPINN distribuído, teste confirmatório da H2, treino em `float64` e verificação em CPU. O notebook foi executado integralmente uma vez e parcialmente três vezes, entre 17 e 19/11/2026. Os números aqui são preliminares; os resultados do TCC 2 vêm da execução final, em `results/final/`.

A versão original é a tag `v0.1.0-exploratorio`, que não é alterada. Esta pasta serve apenas para leitura:

```
git checkout v0.1.0-exploratorio
```

Para executar o notebook, use esta pasta como diretório de trabalho. As células geram os módulos `pinn_comum.py`, `pinn_xpinn.py`, `ddp_pinn.py` e `tarefa_pinn.py`, ignorados pelo git, que o notebook usa para lançar o DDP e a fila de tarefas.

A correspondência entre as funções do notebook e os módulos do pacote, a forma como a migração foi verificada e as diferenças em relação à arquitetura proposta no TCC estão em [`MIGRACAO.md`](MIGRACAO.md).
