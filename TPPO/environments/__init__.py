from gym.envs.registration import register
################
# Prefetching Env #
################

register(
     id="PrefetchEnv-v0",
     entry_point="environments.prefetchenv:PrefetchEnv",
     max_episode_steps=1000,
     kwargs={"ec":10},
)

