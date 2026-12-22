# Classificação de Tipos de Personalidade

Distinguish three personality labels from 29 survey traits with LightGBM.

## Run locally

Use Python 3.12 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python analyze.py
python analyze.py path/to/data.csv
```

The default run uses a reproducible demo dataset. Pass a CSV to replace it. Required target column(s) personality. All remaining columns become predictors. Demo features include trait_0 trait_1 trait_2 trait_3 trait_4 trait_5 trait_6 trait_7 trait_8 trait_9 trait_10 trait_11 trait_12 trait_13 trait_14 trait_15 trait_16 trait_17 trait_18 trait_19 trait_20 trait_21 trait_22 trait_23 trait_24 trait_25 trait_26 trait_27 trait_28.

Results are written to `output/`. Synthetic examples illustrate the technique only. Do not use demo results to make real-world decisions.

## Project structure

Label validation lives in `analysis/domain.py`. The workflow accepts a data source, a training function and a reporting adapter. The CLI connects them and accepts an optional --output directory.

## Verification

Run `python -m unittest discover -s tests` and `python analyze.py` from the repository root.

<!-- fluxo -->
## Análise com dados de demonstração

O LightGBM usa 29 atributos para distinguir três rótulos sintéticos. Cada linha da matriz indica como os exemplos de uma classe se distribuíram entre as previsões.

Execute `python analyze.py` sem argumentos para usar a amostra incluída ou gerada pelo projeto. A execução produz `output/evaluation.png` e grava o resumo em `output/summary.csv`.

**1. Matriz de confusão das três classes**

![Matriz de confusão das três classes](docs/fluxo/1.png)
<!-- /fluxo -->
