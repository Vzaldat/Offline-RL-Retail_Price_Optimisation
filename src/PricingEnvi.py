import pandas as pd
import numpy as np
import math

class PricingEnvironment:
    def __init__(self, data:pd.DataFrame, elasticity = -1.5):
        self.data = data[["enc_prod_id","qty", "month_year", "total_price", "customers", "lag_price", "comp_1", "comp_2", "comp_3", "fp1", "fp2", "fp3", "ps1", "ps2", "ps3"]]

        self.state_dim = len(self.data.columns)
        self.action_dim = 5
        self.action_multipliers = np.array([0.8, 0.9, 1.0, 1.1, 1.2])
        self.iter = 0
        self.next_cat = 0
        self.elasticity = elasticity
        try:
            from gymnasium.spaces import Box, Discrete
        
            self.observation_space = Box(
                low=-np.inf,
                high=np.inf,
                shape=(self.state_dim,),
                dtype=np.float32
            )
        
            self.action_space = Discrete(self.action_dim)
        except ImportError:
        # If gymnasium not installed, try gym
            from gym.spaces import Box, Discrete
        
            self.observation_space = Box(
                low=-np.inf,
                high=np.inf,
                shape=(self.state_dim,),
                dtype=np.float32
            )
        
            self.action_space = Discrete(self.action_dim)



    def reset(self):
        if self.next_cat >= len(self.data):
            self.next_cat = 0
        self.iter = self.next_cat
        state = self._get_state(self.iter) 
        return state
    
    def _get_state(self, idx):
        row = self.data.iloc[idx]
        state = np.array(row.values.flatten(), dtype=np.float32)

        return state

    def step(self, action):

        # We have action from 0 to 4
        # Next state would be next row in the dataframe, if next row is not in the same category then we reset the environment to new iteration
        currRow = self.data.iloc[self.iter]

        base_price = currRow['total_price']
        new_price = base_price * self.action_multipliers[action]

        hisCust = currRow['customers']
        price_ratio = new_price / base_price
        simCust = max(0, hisCust *( price_ratio ** self.elasticity))

        if self.iter + 1 < self.data.shape[0]:    
            if self.data.iloc[self.iter + 1]['enc_prod_id'] == self.data.iloc[self.iter]['enc_prod_id']:
                self.iter += 1
                next_state = self._get_state(self.iter)
                done = False
                reward = self._calc_reward(action)
            else:
                self.next_cat = self.iter + 1
                next_state = self._get_state(self.next_cat)
                done = True
                reward = self._calc_reward(action)

        else:
            next_state = self._get_state(self.iter)
            done = True
            reward = self._calc_reward(action)        
        
        info = {
            'new_price': new_price,
            'simulated_customers':simCust,
            'historical_customers': hisCust,
            'profit' : (new_price - currRow['lag_price']) * simCust
        }
        
        return next_state, reward, done, info
    
    def _calc_reward(self, action):
        
        mean_comp = (self.data.iloc[self.iter]["comp_1"] + self.data.iloc[self.iter]["comp_2"] + self.data.iloc[self.iter]["comp_3"]) / 3
        
        std_dev_comp = np.std([self.data.iloc[self.iter]["comp_1"], self.data.iloc[self.iter]["comp_2"], self.data.iloc[self.iter]["comp_3"]])
        
        reward = (self.data.iloc[self.iter]['total_price'] * self.action_multipliers[action]  - self.data.iloc[self.iter]['lag_price'] ) * (mean_comp)/ ((1 + math.log(self.data.iloc[self.iter]['customers'])) *(1 + std_dev_comp) )
        return reward
    
    def create_offline_dataset(self):
        obs = []
        rewards = []
        actions = []
        next_obs = []
        terminals = []

        state = self.reset()

        for idx in range(len(self.data) - 1):
            current_row = self.data.iloc[idx]
            next_row = self.data.iloc[idx + 1]
            if next_row['enc_prod_id'] == current_row['enc_prod_id']:
                current_state = self._get_state(idx)
                next_state = self._get_state(idx + 1)

                current_price = current_row['total_price']
                next_price = next_row['total_price']

                price_ratio = next_price / current_price

                differences = np.abs(self.action_multipliers - price_ratio)
                action = np.argmin(differences)

                comp_prices = [next_row['comp_1'], next_row['comp_2'], next_row['comp_3']]

                reward = self._calc_reward(action)

                obs.append(current_state)
                actions.append(action)
                rewards.append(reward)
                next_obs.append(next_state)
                terminals.append(False)

            else:
                terminals[-1] = True
        
        return {
            'observations': np.array(obs, dtype=np.float32),
            'actions': np.array(actions, dtype=np.int32),
            'rewards': np.array(rewards, dtype=np.float32),
            'next_observations': np.array(next_obs, dtype=np.float32),
            'terminals':np.array(terminals, dtype=np.bool_)
        }