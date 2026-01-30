from PricingEnvi import PricingEnvironment
import pandas as pd
import numpy as np

df = pd.read_csv('preprocessed_data.csv')

env = PricingEnvironment(df)

class Policy():
    def __init__(self, env):
        self.env = env

class AggressivePolicy(Policy):
    def __init__(self, env):
        super().__init__(env)

    def predict(self, state):
        return 1

class GreedyPolicy(Policy):
    def __init__(self, env):
        super().__init__(env)

    def predict(self, state):
        return 2

class CompetitivePolicy(Policy):
    def __init__(self, env):
        super().__init__(env)

    def predict(self, state):
        our_price = state[3]
        comp_avg = np.min(state[5:8])

        if (our_price < comp_avg * 0.95):
            return 3
        elif (our_price > comp_avg * 1.05):
            return 1
        else:
            return 2

class RandomPolicy(Policy):
    def __init__(self, env):
        super().__init__(env)

    def predict(self, state):
        return np.random.randint(0, 5)