import numpy as np
import d3rlpy
from baselines import GreedyPolicy, AggressivePolicy, RandomPolicy, CompetitivePolicy

def evaluate_policy(env, policy, n_episodes=10, policy_type='baseline'):
    """
    Evaluate a policy on the environment.
    
    Args:
        env: PricingEnvironment
        policy: Policy object (CQL model or baseline)
        n_episodes: Number of episodes to run
        policy_type: 'baseline' or 'cql'
    
    Returns:
        dict: Metrics
    """
    episode_rewards = []
    episode_profits = []
    episode_steps = []
    all_actions = []
    
    for ep in range(n_episodes):
        state = env.reset()
        done = False
        ep_reward = 0
        ep_profit = 0
        steps = 0
        
        while not done:
            # Get action from policy
            if policy_type == 'cql':
                # CQL model - ensure state is correct shape
                action = int(policy.predict(np.array([state]))[0])
            else:
                # Baseline policy
                action = policy.predict(state)
            
            # Take step
            next_state, reward, done, info = env.step(action)
            
            ep_reward += reward
            ep_profit += info.get('profit', 0)  
            steps += 1
            all_actions.append(action)
            
            state = next_state
        
        episode_rewards.append(ep_reward)
        episode_profits.append(ep_profit)
        episode_steps.append(steps)
    
    # Calculate metrics
    metrics = {
        'mean_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'mean_profit': np.mean(episode_profits),
        'std_profit': np.std(episode_profits),
        'mean_steps': np.mean(episode_steps),
        'action_distribution': np.bincount(all_actions, minlength=5) / len(all_actions)
    }
    
    return metrics


def compare_policies(test_env):
    """Compare CQL against baselines."""
    
    # Load trained CQL model
    print("Loading CQL model...")
    try:
        cql = d3rlpy.load_learnable('models\cql_model.d3')
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Trying alternative loading method...")
        cql = d3rlpy.algos.DiscreteCQLConfig(batch_size=16).create()
        cql.build_with_env(test_env)
        cql.load_model('models/cql_model.d3')
    
    # Define baselines
    baselines = {
        'Greedy (No Change)': GreedyPolicy(env=test_env),
        'Aggressive (-5%)': AggressivePolicy(env=test_env),
        'Random': RandomPolicy(env=test_env),
        'Competitive': CompetitivePolicy(env=test_env)
    }
    
    results = {}
    
    # Evaluate CQL
    print("\nEvaluating CQL...")
    results['CQL'] = evaluate_policy(test_env, cql, n_episodes=10, policy_type='cql')
    
    # Evaluate baselines
    for name, policy in baselines.items():
        print(f"Evaluating {name}...")
        results[name] = evaluate_policy(test_env, policy, n_episodes=10, policy_type='baseline')
    
    return results


def print_results(results):
    """Pretty print evaluation results."""
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    
    for policy_name, metrics in results.items():
        print(f"\n{policy_name}:")
        print(f"  Mean Reward: {metrics['mean_reward']:.2f} (+/- {metrics['std_reward']:.2f})")
        print(f"  Mean Profit: {metrics['mean_profit']:.2f} (+/- {metrics['std_profit']:.2f})")
        print(f"  Mean Steps: {metrics['mean_steps']:.1f}")
        print(f"  Action Distribution: {metrics['action_distribution']}")
    
    # Calculate improvement
    cql_reward = results['CQL']['mean_reward']
    best_baseline_name = max(
        [k for k in results.keys() if k != 'CQL'],
        key=lambda k: results[k]['mean_reward']
    )
    best_baseline_reward = results[best_baseline_name]['mean_reward']
    
    improvement = (cql_reward - best_baseline_reward) / best_baseline_reward * 100
    
    print(f"\n" + "="*60)
    print(f"CQL vs Best Baseline ({best_baseline_name}):")
    print(f"  Improvement: {improvement:+.1f}%")
    print("="*60)


if __name__ == "__main__":
    from PricingEnvi import PricingEnvironment
    import pandas as pd
    import json

    # Load test data
    df = pd.read_csv('preprocessed_data.csv')
    test_df = df[576:].reset_index(drop=True)
    test_env = PricingEnvironment(test_df)  # Use last 100 rows for testing

    print(f"Test environment created with {len(df[576:])} rows")

    # Compare policies
    results = compare_policies(test_env)

    # Print results
    print_results(results)

    # Save results
    with open('evaluation_results.json', 'w') as f:
        # Convert numpy to regular python types for JSON
        json_results = {
            k: {
                key: (
                    float(val) if isinstance(val, np.floating) 
                    else val.tolist() if isinstance(val, np.ndarray) 
                    else val
                )
                for key, val in v.items()
            }
            for k, v in results.items()
        }
        json.dump(json_results, f, indent=2)

    print("\nResults saved to evaluation_results.json")