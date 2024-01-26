### Experiment Arguments
We added one argument 'ec' which represents the edge capacity (i.e., how many items the edge can store). For a full list of arguments, please visit DTQN source code (https://github.com/kevslinger/DTQN/tree/main), for more details.

### Training TransPref with DTQN
To train TransPref with DTQN, please run:
```shell
python TransPref_DTQN.py --envs PrefetchEnv-v0  --model DTQN  --ec 10 --obs-embed 16 --gate gru --layers 4 --history 100 --context 100 --eval-frequency 1 --eval-episodes 1 --max-episode-steps 100 --save-policy --seed 1 --num-steps 2000000 --buf-size 2000000 --project-name DTQN_ec10
```
### Testing TransPref with DTQN
To evalaute a trained model, please run:
```shell
python TransPref_DTQN.py --envs PrefetchEnv-v0  --model DTQN  --ec 10 --obs-embed 16 --gate gru --layers 4 --history 100 --context 100 --eval-frequency 1 --eval-episodes 1 --max-episode-steps 100 --save-policy --seed 1 --num-steps 2000000 --buf-size 2000000 --project-name DTQN_ec10 --render --eval-episodes 10
```
