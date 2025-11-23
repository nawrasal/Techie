### Experiment Arguments
The arguments for each experiment is stored in a configuration file under 'configs/' directory. Please visit 'prefetchenv.yaml' to see a list of hyperparameters that we used to train TransPref with TPPO.

### Training TransPref with TPPO
To train Techie with TPPO, please run:
```shell
python train.py --config configs/prefetchenv.yaml --run-id=Techie_TPPO_GRU_SIN_EC10
```
### Testing TransPref with TPPO
To evalaute a trained model, please run:
```shell
python enjoy.py --model='directory to model'
```
