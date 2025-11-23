import random
import gym
from gym import spaces
import pandas as pd
#import cudf
import numpy as np
from lru import LRU
from typing import Optional
from numpy.random import Generator
from collections import namedtuple
#from gym import spaces

total_df=1000

# #####################

def get_dataset():
    np.random.seed(42)
    df = pd.read_csv("datasets/ml-100k/df_k_3.csv")
    #sorting requests chronologically
    df = df.sort_values(by=['timestamp'], ascending=True)
    df = df.reset_index(drop=True)
    df['date_time'] = pd.to_datetime(df['timestamp'], unit='s') #don't normalize (dt.normalize())
    #add size to df
    movies_size = np.random.uniform(low=4, high=10, size=len(df.movie_id.unique()))
    #create a dic
    keys=df.movie_id.unique().tolist()
    size_dict= dict(zip(keys, movies_size))
    df['movie_size'] = df['movie_id'].map(size_dict)
    #add popularity
    df['movie_popularity'] = df.groupby(['movie_id'])['movie_id'].transform('count')
    df = df[df['group'] ==0] #df containing edge#0
    x = df['user_id'].value_counts()[:126].index.tolist()
    df = df[df['user_id'].isin(x)]
    df = df.head(total_df)
    return df

class PrefetchEnv(gym.Env):
    """A Prefetching environment for CDNs (OpenAI gym compatible)"""
    metadata = {'render_modes': ['console']}

    def __init__(self, ec, max_episode_steps, df=get_dataset()):
        super(PrefetchEnv, self).__init__()
        train_df = df.head(total_df)
        movies= train_df.movie_id.unique().tolist()
        self.df = df.head(max_episode_steps)
        #movies= df.movie_id.unique().to_arrow().to_pylist()
        tokens= [i for i in range(0, len(movies))]
        self.movie_2_idx = dict(zip(movies,tokens))
        self.idx_2_movie = dict(zip(tokens,movies))
        self.movies_list = list(self.movie_2_idx.values())
        self.n_actions = len(self.movies_list)
        self.user_history_len = 1
        self.EC = ec
        self._max_episode_steps = max_episode_steps
        x = np.arange(max_episode_steps)
        self.cloud_load = np.round((0.5 * np.sin(x) + 0.5 * np.cos(np.sqrt(3)*x)+1)/2, 2) #[0,1]
        self.action_space = spaces.Discrete(self.n_actions)


        # Observation space
        cloud_load = np.random.randint(1, 100) #[1,100]
        observation_np = np.full([self.user_history_len + self.EC], 1500) #movie_id + edge items
        self.observation_space = spaces.MultiDiscrete(np.append(cloud_load, observation_np)) #max(self.movies_list) -> eleminate the good init state.

        # print("num of obs", self.observation_space.sample().shape[0])
        # print("sample obs", self.observation_space.sample())
        # print("max movie id", max(self.movies_list))

        self.np_random = None

        self.metrics_tuple = namedtuple('episode_metrics', ['reward', 'length', 'accuracy', 'coverage', 'aggr',
                                                             'latency', 'success', 'TimeLimit'])

    def seed(self, seed):
        super().seed(seed)
        if self.np_random is None:
            seed_seq = np.random.SeedSequence(seed)
            self.np_random = Generator(np.random.PCG64(seed_seq))



    def _next_observation(self, user_request_idx):
        cloud_load = self.cloud_load[self.time_step] * 100
        next_obs = np.append(user_request_idx, self.edge_items)
        _next_observation = np.append(cloud_load, next_obs)

        return _next_observation

    def calc_metrics(self, user_request_row, from_edge_flag):
        if from_edge_flag:
            #send item from edge to end user
            RTT = 0.01 #seconds

        else:
            #send item from cloud to end user
            RTT = 0.1

        gig_to_bit = 1e9*8
        window_size = 65536 * 8
        throughput = window_size/RTT
        movie_size = int(user_request_row.movie_size.values)* gig_to_bit

        self.total_requests_size.append(float(user_request_row.movie_size.values[0]))

        item_latency= movie_size/throughput #latency

        min_latency = int(self.df.movie_size.min())*gig_to_bit/throughput
        max_latency = int(self.df.movie_size.max())*gig_to_bit/throughput
        normalized_latency = np.round((item_latency - min_latency)/(max_latency - min_latency), 1) #[0,1]
        #normalized_latency = np.round(1/(1 + math.exp(-normalized_latency)), 1)
        if normalized_latency == 0:
            normalized_latency = 0.1

        return item_latency, normalized_latency


    def _observe_reward(self, action, user_request_idx, user_request_row):
        #Observe reward
        if user_request_idx in self.edge_items: #fetch from edge
            from_edge_flag = True
            self.cache_hits+=1 #increase hits
            try:
                self.prefetches_dict[user_request_idx] += 1
            except KeyError:
                self.prefetches_dict[user_request_idx] = 1
            item_latency, normalized_latency = self.calc_metrics(user_request_row, from_edge_flag) #calc latency

            if self.no_prefetching_flag==True:
                reward= 3.0 #accurate and timely
            else:
                if user_request_idx == action:
                    if self.cloud_load[self.time_step] * 100 >= 70:
                        reward= 3.0 - normalized_latency - 1 # accurate but late and costly
                    else:
                        reward = 3.0 - normalized_latency #accurate but late and cheap
                else:
                    reward = 3.0 #accurate and timely

        else: #fetch from cloud
            from_edge_flag = False
            self.cache_misses+=1 #cache miss
            item_latency, normalized_latency = self.calc_metrics(user_request_row, from_edge_flag)   #calc latency

            if self.cloud_load[self.time_step]* 100 >= 70:
                reward = -3.0 - 1 #inaccurate and costly
            else:
                reward = -3.0 #inaccurate and cheap

        #evict item based on edge storage
        if action in self.edge_items:
            self.no_prefetching_flag= True
            self.no_action_counter += 1

        else:
            #evict
            self.no_prefetching_flag = False
            self.sent_prefetches +=1
            #Evict using LRU
            #send the prefetch action from cloud to edge, and evict an item based on LRU
            evicted_item = self.edge_storage_LRU.peek_last_item()[1]
            #update storage
            del self.edge_storage_LRU[evicted_item]
            #replace evicted item with prefetch_item --> action
            action_ = int(action)
            self.edge_storage_LRU[action_]= action_
            #move to the next state
            evicted_item_index = np.where(self.edge_items==evicted_item)[0]

            self.edge_items[evicted_item_index] = action
            # self.edge_items_indicator_vector[action] = 1
            assert len(self.edge_storage_LRU.keys()) == self.EC, "edge storage mismatch"
            assert set(self.edge_items.tolist()) == set(self.edge_storage_LRU.keys()),"next state should be reflected on LRU"

        #add item latency to metrics
        self.item_latency_list.append(item_latency)

        return reward

    def step(self, action):
        info_ = self.metrics
        user_request_row = self.df[self.time_step:self.time_step+1]
        user_request = int(user_request_row.movie_id.values)
        user_request_idx = self.movie_2_idx[user_request]
        reward = self._observe_reward(action, user_request_idx, user_request_row)
        obs = self._next_observation(user_request_idx)
        self.reward.append(reward)
        if self.time_step == self.df.last_valid_index():
        #if self.time_step == self.df.index[-1]:
            done = True 
        else:
            done = False
        used_prefetches = sum(self.prefetches_dict.values())

        if done:
            try:
                self.accuracy = self.cache_hits/(self.cache_misses+self.cache_hits)
            except ZeroDivisionError:
                self.accuracy = 0.0

            try:
                self.coverage = used_prefetches/self.sent_prefetches
            except ZeroDivisionError:
                self.coverage = 0.0

            try:
                self.aggr= self.sent_prefetches/self.time_step
            except ZeroDivisionError:
                self.aggr = 0.0
            no_pref_action = self.no_action_counter/self.time_step
            update metrics
            self.metrics.reward.append(sum(self.reward))
            self.metrics.length.append(len(self.reward))        
            self.metrics.accuracy.append(self.accuracy)
            self.metrics.coverage.append(self.coverage)
            self.metrics.aggr.append(self.aggr)
            self.metrics.miss_rate.append(self.cache_misse_ratio)
            self.metrics.latency.append(np.mean(self.item_latency_list).item(0))
            self.metrics.success.append(True)
            info["TimeLimit.truncated"] = True
            info_ordered = info_._asdict()
            info = dict(info_ordered)


        else:
            #un-comment when eval
            # try:
            #     self.accuracy = used_prefetches/self.sent_prefetches

            # except ZeroDivisionError:
            #     self.accuracy = 0.0

            # try:
            #     self.coverage = self.cache_hits/(self.cache_misses+self.cache_hits)

            # except ZeroDivisionError:
            #     self.coverage= 0.0

            # try:
            #     self.aggr= self.sent_prefetches/self.time_step
            # except ZeroDivisionError:
            #     self.aggr = 0.0
            # try:
            #     cache_misse_ratio = self.cache_misses/(self.time_step+1)
            # except ZeroDivisionError:
            #     cache_misse_ratio = 0.0

            # #update metrics
            # self.metrics.reward.append(sum(self.reward))
            # self.metrics.length.append(len(self.reward))        
            # self.metrics.accuracy.append(self.accuracy)
            # self.metrics.coverage.append(self.coverage)
            # self.metrics.aggr.append(self.aggr)
            # #self.metrics.miss_rate.append(self.cache_misse_ratio)
            # self.metrics.latency.append(np.mean(self.item_latency_list).item(0))
            # self.metrics.success.append(True)
            ##info = None
            info["TimeLimit.truncated"] = False

            info_ordered = info_._asdict()
            info = dict(info_ordered)

        self.time_step += 1

        return obs, reward, done, info

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        #super().reset()
        np.random.seed(seed) #fix seed (generate same numbers)
        # Reset the state of the environment to an initial state
        self.time_step = 0
        self.no_action_counter = 0

        self.user_history = np.zeros([self.user_history_len*self.n_actions], dtype= np.int8)
        self.init_items_list = [*range(1400,1500, 1)]
        self.edge_items= np.random.choice(self.init_items_list, size= self.EC, replace= False)

        
        #LRU
        self.edge_storage_LRU= LRU(len(self.edge_items))
        for i in range(0, len(self.edge_items)):
            self.edge_storage_LRU[self.edge_items[i]]= self.edge_items[i]
        assert set(self.edge_storage_LRU.values()) == set(self.edge_items.tolist()), "init state and LRU storage mismatch"

        self.sent_prefetches= 0.0 
        self.prefetches_dict = {} #dict(zip(self.prefetches_keys, self.prefetches_values))
        self.cache_hits=0.0
        self.cache_misses=0.0
        self.accuracy = 0.0
        self.coverage= 0.0
        self.aggr= 0.0
        self.no_prefetching_flag= False
        self.metrics = self.metrics_tuple([],[],[],[],[],[],[],[])
        self.item_latency_list = []
        self.reward=[]
        self.length = self._max_episode_steps

        self.video_size = []
        self.total_requests_size = []

        user_request_row = self.df[self.time_step:self.time_step+1]
        user_request = int(user_request_row.movie_id.values)
        user_request_idx = self.movie_2_idx[user_request]

        #eval metrics
        self.accuracy = []
        self.coverage = []
        self.aggr = []
        self.cache_misse_ratio = []

        return self._next_observation(user_request_idx)

    def to_onehot(self, idx):
        one_hot_np = np.zeros(len(self.movies_list))
        one_hot_np[idx] = 1
        return one_hot_np

    def render(self,mode = 'console'):
        pass
        # if mode != 'console':
        #   raise NotImplementedError()

    def close(self):
        pass
