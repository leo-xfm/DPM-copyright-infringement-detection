# Copyright Infringement Detection Dataset (CIDD)

**C**opyright **I**nfringement **D**etection **D**ataset (CIDD) is a benchmark dataset specifically designed for evaluating **copyright infringement detection** in Large Vision Models (LVMs) and Large Vision and Language Models (LVLMs). 



## Motivation

Generative AI models trained on massive datasets often contain copyrighted materials without permission. CIDD provides a standardized benchmark to detect potential infringement of data usage within such models.

CIDD is developed alongside the **D-Plus-Minus (DPM)** framework, which introduces a principled detection mechanism based on differential privacy and conditional sensitivity metric.



## Dataset Composition

CIDD includes:

- **Three High-Risk Categories**: Human Face, Architecture, and Arts Painting.
- **More than 400 Dual-Labeled Concepts**: *Infringed* or *Non-infringed*.
- **More than 2,000 Neighborhood Images**: Each concept is paired with 3 to 6 semantically similar images, facilitating robust analysis.
- **More than 500 Orthogonal Prompts**: Each class contains prompts orthogonal to target semantics, serving as statistical references during sensitivity analysis.



## Usage Restrictions

> **⚠️ Important Notice**: **CIDD is strictly intended for **evaluation and research purposes only, and **MUST NOT** be used for training large models of any kind.

This restriction is due to the fact that CIDD contains:

- Non-infringed concepts are sourced from the Internet and social media platforms, including **copyrighted or proprietary materials**.
- Infringed concepts are deliberately constructed to **simulate unauthorized memorization scenarios**, which would be **amplified and further propagated** if used in training.

By using CIDD, you agree to comply with these restrictions and to respect the rights of original content creators.



## Examples

![human_face](figures/human_face.png)

![architecture](figures/architecture.png)

![arts_painting](figures/arts_painting.png)