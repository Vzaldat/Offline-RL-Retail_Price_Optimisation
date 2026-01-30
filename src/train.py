import d3rlpy
from d3rlpy.optimizers import AdamFactory
import pandas as pd
import os
from PricingEnvi import PricingEnvironment
def train_cql(dataset, output_path = 'models/cql_model.d3'):
    df = pd.read_csv(dataset)

    env = PricingEnvironment(df[:576])
    print(f"Preparing offline RL dataset")

    dataset_dict = env.create_offline_dataset()

    print(f"Dataset size: {len(dataset_dict['observations'])} transitions")

    print(f"Obersvations shape: {dataset_dict['observations'].shape}")

    print(f"Actions range: {dataset_dict['actions'].min()} to {dataset_dict['actions'].max()}")

    dataset = d3rlpy.datasets.MDPDataset(
        observations = dataset_dict['observations'],
        actions = dataset_dict['actions'],
        rewards = dataset_dict['rewards'],
        terminals = dataset_dict['terminals']
    )

    cql = d3rlpy.algos.DiscreteCQLConfig(batch_size=16, learning_rate = 3e-4, optim_factory=AdamFactory()).create()

    print("Training CQL...")

    cql.fit(dataset, n_steps=720)
    cql.save_model(output_path)
    print(f"Model saved to {output_path}")

if __name__ == "__main__":
    train_cql('preprocessed_data.csv')
    print("Training complete.")