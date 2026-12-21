# Towards Integration of Discriminability and Robustness for Document-Level Relation Extraction

**EACL 2023 — Main Conference**  
Dubrovnik, Croatia · Pages 2606–2617

**Authors:** [Jia Guo](https://github.com/guojiapub)<sup>1,2</sup>,
[Stanley Kok](https://github.com/stakok)<sup>1</sup>, and Lidong Bing<sup>2</sup>

<sup>1</sup> School of Computing, National University of Singapore  
<sup>2</sup> DAMO Academy, Alibaba Group

[Paper (PDF)](https://aclanthology.org/2023.eacl-main.191.pdf)

## Overview

This repository contains the official implementation of **PEMSCL**, our
method for extracting relations between entities across a document.

Consider two sentences. “Maya wrote and directed her first film in 2020.
It was called *North Star*.” Reading the sentences together tells us that
Maya was both the **screenwriter** and the **director** of *North Star*.

What happens if the training data lists neither role? A model can learn to
reject both correct answers. We designed PEMSCL to distinguish between
closely related labels while reducing the impact of missing annotations.

## Key Contributions

- **Relation scoring.** We learn a decision threshold for each entity pair
  and compare each relation score with that threshold. Entropy minimization
  encourages a clearer separation between the two scores.
- **Supervised contrastive learning.** We bring the representations of
  entity pairs closer together when they share at least one relation,
  even if their other labels differ.
- **Robustness to missing labels.** For entity pairs marked as having no
  relation, we sample a subset of candidate relations to use as negatives.
  This reduces the chance of penalizing a correct but unrecorded relation.
- **Benchmark results.** PEMSCL achieved test F1 scores of **65.41** on
  DocRED and **79.86** on Re-DocRED. The strongest baseline, NCRL, scored
  **64.96** and **79.19**, respectively ([Table 2](https://aclanthology.org/2023.eacl-main.191.pdf#page=7)).


## Citation
If you find our work helpful for your research, please cite our paper:

```bibtex
@inproceedings{pemscl,
    title = "Towards Integration of Discriminability and Robustness for Document-Level Relation Extraction",
    author = "Jia Guo and Stanley Kok and Lidong Bing",
    booktitle = "Proceedings of the 17th Conference of the European Chapter of the Association for Computational Linguistics",
    year = "2023"
}
```

## Installation
```bash
>> conda create -n pemscl python==3.7.4
>> conda activate pemscl
>> conda install pytorch==1.7.0 torchvision cudatoolkit=10.2 -c pytorch
```
Other dependencies:
- tqdm==4.61.1
- transformers==4.8.2
- ujson==4.0.2
- numpy==1.19.4
- apex==0.1
- opt-einsum==3.3.0

The expected folder structure is:

```
PEMSCL
 |-- dataset
 |    |-- docred
 |    |    |-- train_annotated.json        
 |    |    |-- dev.json
 |    |    |-- test.json
 |    |-- re-docred
 |    |    |-- train_annotated.json        
 |    |    |-- dev.json
 |    |    |-- test.json
 |-- meta
 |    |-- rel2id.json
 |-- codes
 |-- scripts 
 |-- results
 |-- logs
 |-- checkpoints
```

## Training models on benchmarks
```bash
>> cd scripts
>> sh run_docred.sh  # for the DocRED dataset
>> sh run_re-docred.sh # for the Re-DocRED dataset
```


## Evaluation
You can evaluate your saved checkpoint by replacing the `--save_path` argument with the `--load_path` argument. Our trained models `pemscl-docred` and `pemscl-re-docred` can be found [here](https://drive.google.com/drive/folders/1iaHDreWu0xtBnzjOTNRzNyp2OnemvNmA?usp=share_link).


## Acknowledgement
We refer to the codes of [ATLOP](https://github.com/wzhouad/ATLOP). Thanks for their contributions.

