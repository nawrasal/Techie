# Techie: Tackling Video Prefetching at Edge Networks as POMDP Via an Intrinsically Motivated RL Agent

Techie is a transformer based deep Reinforcement Learning (RL) agent for video prefetching in Content Delivery Networks (CDNs). Techie is intrinsically motivated to maximize a long-term cumulative reward (i.e., return).
The paper compares recent approaches in value-based RL vs. policy gradient RL to solve the prefetching problem at edge networks. We compare Deep Transfomer Q-Networks (DTQN) [DTQN](https://arxiv.org/abs/2206.01078) and Transformer-based PPO [TransformerXL as Episodic Memory in Proximal Policy Optimization] (https://github.com/MarcoMeter/episodic-transformer-memory-ppo) in their ability to solve the prefetching problem where transformers are effectively used to encode the agent's history to balance between the prefetching accuracy and the prefetching coverage.


You can read it [here](https://dl.acm.org/doi/pdf/10.1145/3726302.3730089).

## Installation

To run our code, you must first set up your environment.
We recommend using `anaconda` with `pip` to set up a virtual environment and a dependency manager.
For our experiments, we used `python3.10`; while other versions of python will probably work, they are untested and we cannot guarantee the same performance.


### Creating Environment

First, create a conda environement with `python3.10`, then install the required dependencies. This can be done with:

```bash
conda create -n Techie python=3.10
conda activate Techie
pip install -r requirements.txt
```
### Installing Pytorch

Install 'pytorch' into your virtual environement from [source](https://pytorch.org/get-started/locally/). For our experiments, we used 'pytorch' version '2.1.0' with 'cuda' version '12.1' on Linux. To install on Linux or Windows, you can use the following commands:

```bash
# CUDA 11.8
conda install pytorch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 pytorch-cuda=11.8 -c pytorch -c nvidia
# CUDA 12.1
conda install pytorch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 pytorch-cuda=12.1 -c pytorch -c nvidia
# CPU Only
conda install pytorch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 cpuonly -c pytorch
```


## Running Experiments

We used a minimalist approach to modify both DTQN and Transformer-PPO source codes. We created two subdirectories (i.e., DTQN and TPPO) to run Techie with DRQN, DTQN, and Transfomer-PPO. The licenses are kept as-is for each subdirectory. To train and evaluate Techie, please visit 'DTQN' or 'TPPO' subdirectories for more instructions.


## Citing TransPref

To cite this paper/code in publications, please use the following bibtex:

```bibtex
@inproceedings{alkassab2025techie,
  title={Techie: Tackling Video Prefetching at Edge Networks as POMDP Via an Intrinsically Motivated RL Agent},
  author={Alkassab, Nawras and Huang, Chin-Tser and Lorido Botran, Tania},
  booktitle={Proceedings of the 48th International ACM SIGIR Conference on Research and Development in Information Retrieval},
  pages={948--957},
  year={2025}
}
```
