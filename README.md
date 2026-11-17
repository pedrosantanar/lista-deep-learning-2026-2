# Lista de Exercícios — Aprendizado Profundo (UFPB/CI, 2026.2)

**Professor:** Tiago Maritan · **Entrega:** 17/11/2026

Resolução em PyTorch. Cada notebook já está executado, com código, resultados e explicações conceituais.

## Notebooks

| Notebook | Questão |
| --- | --- |
| `notebooks/Q1_MLP_Regressao.ipynb` | Q1 — (a) aproximação de função · (b) Diabetes |
| `notebooks/Q2_MLP_Classificacao_Wine.ipynb` | Q2 — Wine Quality, 3 classes, balanceamento |
| `notebooks/Q3_Q4_CIFAR10_MLP_vs_CNN.ipynb` | Q3 — MLP × CNN no CIFAR-10 · Q4 — filtros, ativações, Grad-CAM, acertos e erros |
| `notebooks/Q5_Autoencoders_FashionMNIST.ipynb` | Q5 — (a) autoencoder com latente 100/50/30/10 · (b) denoising autoencoder |

## Como executar

**Google Colab (recomendado, com GPU):** abra o notebook, selecione `Ambiente de execução → Alterar tipo → GPU` e execute tudo. Os dados são baixados automaticamente das fontes oficiais.

**Local:**

```bash
pip install -r requirements.txt
cd notebooks && jupyter lab
```

Os notebooks devem ser executados de dentro de `notebooks/`. As pastas `data/`, `figuras/` e `modelos/` são criadas automaticamente.

Tempos aproximados em CPU (2 núcleos): Q1 ≈ 1 min · Q2 ≈ 3 min · Q5 ≈ 15 min · Q3/Q4 ≈ 45 min, com o treino da CNN incluído. Em GPU, todos rodam em poucos minutos.

## Decisões gerais

- **Reprodutibilidade:** semente 42 em Python, NumPy e PyTorch.
- **Sem vazamento de dados:** normalizações e reamostragens são ajustadas só no treino. O teste é usado uma única vez, no final.
- **Validação separada** para early stopping e seleção de modelo em todas as questões. Na Q1a, o enunciado pede monitorar com o conjunto de teste, e assim foi feito.
- **Baselines** sempre reportados (regressão linear, classe majoritária, regressão logística, PCA) para dar contexto às métricas.

## Fontes dos dados

- Diabetes: `sklearn.datasets.load_diabetes`
- Wine Quality: UCI ML Repository, id 186 (tinto + branco, 6.497 amostras)
- CIFAR-10: Krizhevsky, 2009
- Fashion-MNIST: Xiao, Rasul & Vollgraf, 2017
