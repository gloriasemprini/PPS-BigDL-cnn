
# PPS - BigDL CNN

Classificatore di immagini di accessori di moda basato su
una CNN, sviluppato in Scala con BigDL e Apache Spark.

## Dataset

- [Fashion Product Images Dataset](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset)

## Documentazione

La relazione è disponibile a questo [link](relazione.pdf)

## Requisiti

- Java JDK 17
- Scala 2.12.15
- Apache Spark 3.1.3
- Hadoop 3.2
- BigDL 2.4.0
- sbt 1.10.11

Le dipendenze sono definite nel file [build.sbt](build.sbt).

## Setup

Creazione dell'ambiente Conda:

```bash
conda env create -f environment.yml
```

Attivazione dell'ambiente:

```bash
conda activate nome_ambiente
```

Avvio dell'applicazione:

```bash
sbt run
```

Esecuzione dei test:

```bash
sbt test
```
