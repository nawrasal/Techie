import gym

class PrefetchEnvWrapper():
    def __init__(self, id_or_path:str="PrefetchEnv-v0", max_episode_steps:int=1000, ec:int=10):
        #print("max_episode_steps_wrapper", max_episode_steps)
        self._env = gym.make(id_or_path, max_episode_steps=max_episode_steps, ec=ec)
        self.max_episode_steps = max_episode_steps

    @property
    def observation_space(self):
        return self._env.observation_space
    
    @property
    def action_space(self):
        return self._env.action_space

    def reset(self):
        return self._env.reset()

    def step(self, action):
        return self._env.step(action)

    def render(self):
        self._env.render()

    def close(self):
        self._env.close()