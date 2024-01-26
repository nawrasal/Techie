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

#EC = 10

#####################

def get_dataset(total_df=1000):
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
    #keys=df.movie_id.unique().to_arrow().to_pylist()
    size_dict= dict(zip(keys, movies_size))
    #print(size_dict)
    df['movie_size'] = df['movie_id'].map(size_dict)
    #print(df['movie_id'].value_counts(normalize=False))
    #add popularity
    df['movie_popularity'] = df.groupby(['movie_id'])['movie_id'].transform('count')
    df = df[df['group'] ==0] #df containing edge#0
    #shuffle
    df = df.reindex(np.random.permutation(df.index.to_numpy()))
    df = df.reset_index(drop=True)

    print(df.head(total_df))
    return df.head(total_df)


class PrefetchEnv(gym.Env):
    """A Prefetching environment for CDNs (OpenAI gym compatible)"""
    metadata = {'render_modes': ['console']}

    def __init__(self, ec, df=get_dataset()):
        super(PrefetchEnv, self).__init__()
        self.df = df.head(800)
        #tokenize for both DQN and DRQN
        movies= df.movie_id.unique().tolist()
        users = df.user_id.unique().tolist()
        #movies= df.movie_id.unique().to_arrow().to_pylist()
        tokens= [i for i in range(0, len(movies))]
        user_tokens = [i for i in range(0, len(users))]
        self.movie_2_idx = dict(zip(movies,tokens))
        self.movies_list = list(self.movie_2_idx.values())
        self.user_2_idx = dict(zip(users, user_tokens))
        self.users_list = list(self.user_2_idx.values())

        self.n_actions = len(self.movies_list)
        self.user_history_len = 1
        self.user_id_len = 1
        self.EC = ec
        print("n_actions", self.n_actions)
        # Action space
        self.action_space = spaces.Discrete(self.n_actions)

        #self.edge_items_indicator_vector = np.zeros([self.n_actions], dtype= np.int8)

        # Observation space
        #self.observation_space = spaces.MultiBinary(self.n_actions* self.user_history_len + self.edge_items_indicator_vector.shape[0]) #one-hot encoded space = request_history + edge_items
        self.observation_space = spaces.MultiDiscrete(np.full([self.user_id_len + self.user_history_len + self.EC], 1500)) #max(self.movies_list)

        print("num of obs", self.observation_space.sample().shape[0])
        print("sample obs", self.observation_space.sample())
        print("max movie id", max(self.movies_list))


        #used for reset
        self.info = {'acc': 0, 'coverage': 0, 'no_pref_action': 0}

        self.np_random = None

        self.metrics_tuple = namedtuple('episode_metrics', ['accuracy', 'coverage', 'aggressiveness',
                                                             'latency', 'is_success', 'TimeLimit'])

    def seed(self, seed):
        super().seed(seed)
        if self.np_random is None:
            seed_seq = np.random.SeedSequence(seed)
            self.np_random = Generator(np.random.PCG64(seed_seq))



    def _next_observation(self, user_request_idx, user_id_idx):
        #print(user_request_idx)
        # one_hot_request = self.to_onehot(user_request_idx)
        # self.user_history = np.delete(self.user_history, [i for i in range(self.n_actions)])
        # self.user_history = np.append(self.user_history, one_hot_request)
        # _next_observation = np.append(self.user_history, self.edge_items_indicator_vector)

        #_next_observation = np.array(user_request_idx)
        _next_observation_ = np.append(user_id_idx, user_request_idx)
        _next_observation = np.append(_next_observation_, self.edge_items)

        return _next_observation


    def calc_metrics(self, user_request_row):
        #calcutate latency
        gig_to_bit = 1024*1024*1024*8
        RTT = 0.1 #seconds
        window_size = 65536 * 8
        throughput = window_size/RTT
        movie_size = int(user_request_row.movie_size.values)* gig_to_bit #*1024*1024*1024*8 #GB --> bit
        latency= movie_size/throughput
        #normalize latency
        #latency = 1/(1 + math.exp(-latency))
        min_latency = int(self.df.movie_size.min())*gig_to_bit/throughput
        max_latency = int(self.df.movie_size.max())*gig_to_bit/throughput

        normalized_latency = np.round((latency - min_latency)/(max_latency - min_latency), 1) #[0,1]
        #normalized_latency = np.round(1/(1 + math.exp(-normalized_latency)), 1)
        if normalized_latency == 0:
            normalized_latency = 0.1
        # if normalized_latency == 1:
        #   normalized_latency = 0.9
        return normalized_latency


    def calc_latency(self, user_request_row, from_edge_flag):
        if from_edge_flag:
            #send item from edge to end user
            RTT = 0.01 #seconds

        else:
            #send item from cloud to end user
            RTT = 0.1

        gig_to_bit = 1024*1024*1024*8
        window_size = 65536 * 8
        throughput = window_size/RTT
        movie_size = int(user_request_row.movie_size.values)* gig_to_bit #*1024*1024*1024*8 #GB --> bit
        item_latency= movie_size/throughput

        return item_latency


    def _observe_reward(self, action, user_request_idx, user_request_row):

        #Observe reward
        if user_request_idx in self.edge_items: #if  user_request_idx == action
            #cache hit
            self.cache_hits+=1 #increase hits
            # try:
            #     self.prefetches_dict[user_request_idx] += 1
            # except KeyError:
            #     self.prefetches_dict[user_request_idx] = 1
            self.prefetches_dict[user_request_idx] = 1                
            #calc latency
            from_edge_flag = True
            item_latency = self.calc_latency(user_request_row, from_edge_flag)

            #update used prefetches

            #update timeliness (reset) upon cache hits
            #self.timeliness[user_request_idx] = 0
            #calc reward
            if self.no_prefetching_flag==True:
                reward= 20.0
            else:
                if user_request_idx == action:
                    #add prefetching cost reward = - prefetching cost
                    latency = self.calc_metrics(user_request_row)
                    reward= 20.0 -latency
                    #self.edge_storage_LRU[user_request]   #make that item a MRU (Most Recently Used)
                else: #edge item was already prefetched previously
                    reward = 20.0

        else:
            # print("cache miss")
            # print("action", action)
            # print("user_request", user_request)
            # print("edge_items", self.edge_items)
            self.cache_misses+=1
            #calc latency
            from_edge_flag = False
            item_latency = self.calc_latency(user_request_row, from_edge_flag)
            #update timeliness
            # for i in self.timeliness.keys():
            #     self.timeliness[i]+=1
            #calc reward
            if self.no_prefetching_flag == True:
                #cache miss
                reward= -1.0
            else:
                #add prefetching cost reward = -1 - prefetching cost
                latency= self.calc_metrics(user_request_row)
                reward= -1.0 - latency


        if action in self.edge_items:
            self.no_prefetching_flag= True
            self.no_action_counter += 1
            # print("NO PREFETCHING")
            # print("no_action_counter", self.no_action_counter)

        else:
            #evict
            #print("prefetching action", action)
            self.no_prefetching_flag = False
            self.sent_prefetches +=1
            #self.prefetches_dict[action] = 0 #set to 0

            #Evict using LRU
            #send the prefetch action from cloud to edge, and evict an item based on LRU
            evicted_item = self.edge_storage_LRU.peek_last_item()[1]
            #update storage
            del self.edge_storage_LRU[evicted_item]
            #replace evicted item with prefetch_item --> action
            self.edge_storage_LRU[action]= action
            #move to the next state
            evicted_item_index = np.where(self.edge_items==evicted_item)[0]
            # if self.edge_items[evicted_item_index] < 3000: #ignore init state
            #     self.edge_items_indicator_vector[self.edge_items[evicted_item_index]] = 0
            self.edge_items[evicted_item_index] = action
            # self.edge_items_indicator_vector[action] = 1
            assert len(self.edge_storage_LRU.keys()) == self.EC, "edge storage mismatch"
            assert set(self.edge_items.tolist()) == set(self.edge_storage_LRU.keys()),"next state should be reflected on LRU"
            #update timeliness (reset) upon eviction
            # self.timeliness[action]=0
            # self.timeliness_evicted[evicted_item] = self.timeliness[evicted_item]
            #delete key from self.timeliness
            #del self.timeliness[evicted_item]
            #assert set(self.timeliness.keys()) == set(self.edge_storage_LRU.keys()), "timeliness dict has the same items as LRU dict"

            # elif args.eviction == "FIFO":
            #   edge_items_list = self.edge_items.tolist()
            #   edge_items_list.pop(0)
            #   edge_items_list.append(action)
            #   next_edge_items_list = edge_items_list
            #   next_edge_items = np.array(edge_items_list, dtype=int)


        #print(self.timeliness)

        #add item latency to metrics
        self.item_latency_list.append(item_latency)

        return reward

    def step(self, action):
        info_ = self.metrics
        user_request_row = self.df[self.time_step:self.time_step+1]
        user_request = int(user_request_row.movie_id.values)
        user_request_idx = self.movie_2_idx[user_request]
        user_id = int(user_request_row.user_id.values)
        user_id_idx = self.user_2_idx[user_id]
        reward = self._observe_reward(action, user_request_idx, user_request_row)
        obs = self._next_observation(user_request_idx, user_id_idx)
        if self.time_step == self.df.last_valid_index():
        #if self.time_step == self.df.index[-1]:

            done = True 
        else:
            done = False
        used_prefetches = sum(self.prefetches_dict.values())
        # print('+++++++++++++++++++++')
        # print(self.edge_items)
        # print(action)
        # print("used_prefetches", self.prefetches_dict.values())
        # print("sent_prefetches", self.sent_prefetches)
        # print('+++++++++++++++++++++')
        self.time_step += 1

        if done:
            try:
                accuracy = used_prefetches/self.sent_prefetches
                # print("used_prefetches", used_prefetches)
                # print("sent_prefetches", self.sent_prefetches)
            except ZeroDivisionError:
                accuracy = 0.0
            coverage = self.cache_hits/(self.cache_misses+self.cache_hits)
            aggressiveness = self.sent_prefetches/self.time_step
            no_pref_action = self.no_action_counter/self.time_step
            #update metrics         
            self.metrics.accuracy.append(accuracy)
            self.metrics.coverage.append(coverage)
            self.metrics.aggressiveness.append(aggressiveness)
            self.metrics.latency.append(np.mean(self.item_latency_list).item(0))
            self.metrics.latency.append(np.std(self.item_latency_list).item(0))
            self.metrics.is_success.append(True)

        # try:
        #   info = {'acc':used_prefetches/self.sent_prefetches, 'coverage':self.cache_hits/(self.cache_misses+self.cache_hits), 'no_pref_action': self.no_action_counter/self.time_step, 'aggressiveness': self.aggressiveness}
        # except ZeroDivisionError:
        #   info = {'acc':'NAN', 'coverage':self.cache_hits/(self.cache_misses+self.cache_hits), 'no_pref_action': self.no_action_counter/self.time_step, 'aggressiveness': self.aggressiveness}

        info_ordered = info_._asdict()
        info = dict(info_ordered)
        return obs, reward, done, info

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)

        np.random.seed(seed) #fix seed (generate same numbers)
        # Reset the state of the environment to an initial state
        self.time_step = 0
        self.no_action_counter = 0

        #self.edge_items_indicator_vector = np.zeros([self.n_actions], dtype= np.int8)

        #self.user_history = np.zeros([self.user_history_len*self.n_actions], dtype= np.int8)
        self.init_items_list = [*range(1400,1500, 1)]
        self.edge_items= np.random.choice(self.init_items_list, size= self.EC, replace= False)
        #self.init_items = np.copy(self.edge_items)

        
        #LRU
        self.edge_storage_LRU= LRU(len(self.edge_items))
        for i in range(0, len(self.edge_items)):
            self.edge_storage_LRU[self.edge_items[i]]= self.edge_items[i]
        assert set(self.edge_storage_LRU.values()) == set(self.edge_items.tolist()), "init state and LRU storage mismatch"
        
        # #initialize indicator vector
        # for item in self.edge_items: #any edge would work
        #   self.edge_items_indicator_vector[item] = 1

        self.sent_prefetches= 0.0 #initialize at 1 to counter devision by zero for first iteration in case no prefetching occurred
        #self.used_prefetches = 0.0
        # self.prefetches_keys = self.edge_items.tolist() #movie_id
        # self.prefetches_values = [0 for _ in range(len(self.prefetches_keys))] #binary indicator dictates whether the sent item is used or not
        self.prefetches_dict = {} #dict(zip(self.prefetches_keys, self.prefetches_values))
        #self.timeliness = dict(zip(self.edge_items.tolist(), [0 for _ in range(len(self.edge_items))]))
        #self.timeliness_evicted = {} #dict to keep timeliness of evicted items

        self.cache_hits=0.0
        self.cache_misses=0.0
        self.accuracy = 0.0
        self.coverage= 0.0
        self.aggressiveness = 0.0
        self.no_prefetching_flag= False
        self.metrics = self.metrics_tuple([],[],[],[],[], [])
        self.item_latency_list = []

        user_request_row = self.df[self.time_step:self.time_step+1]
        user_request = int(user_request_row.movie_id.values)
        user_request_idx = self.movie_2_idx[user_request]
        user_id = int(user_request_row.user_id.values)
        user_id_idx = self.user_2_idx[user_id]

        return self._next_observation(user_request_idx, user_id_idx)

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
