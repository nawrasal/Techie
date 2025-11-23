### Experiment Arguments
We added one argument 'ec' which represents the edge capacity (i.e., how many items the edge can store). For a full list of arguments, please visit DTQN source code (https://github.com/kevslinger/DTQN/tree/main), for more details.

### Training TransPref with DTQN
To train Techie with DTQN, please run:
```shell
python Techie.py --envs PrefetchEnv-v0  --model DTQN  --ec 10 --obs-embed 16 --history 100 --context 100 --tuf 10000 --gate gru --pos sin --eval-frequency 5000 --eval-episodes 10 --max-episode-steps 1000 --save-policy --seed 1 --num-steps 10000000 --buf-size 2000000 --project-name DTQN_ec10_gru_sin --disable-wandb --verbose
```
### Testing TransPref with DTQN
To evalaute a trained model, please run:
```shell
python Techie.py --envs PrefetchEnv-v0  --model DRQN  --ec 10 --obs-embed 16 --history 100 --context 100 --tuf 10000 --eval-frequency 5000 --eval-episodes 10 --max-episode-steps 1000 --save-policy --seed 1 --num-steps 10000000 --buf-size 2000000 --project-name DRQN_ec10 --disable-wandb --verbose 
```
