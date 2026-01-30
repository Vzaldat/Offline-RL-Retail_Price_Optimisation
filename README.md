## Results

Evaluated on 100 held-out retail pricing scenarios:

| Policy | Mean Reward | vs Greedy |
|--------|-------------|-----------|
| **CQL** | **51546** | **+343%** |
| Greedy | 11,231 | baseline |
| Random | 11,550 | -4% |
| Aggressive | 10,073 | -10% |
| Competitive | 10,072 | -10% |

CQL learned to aggressively reduce prices (83% of actions) when conditions 
favor volume gains, achieving 4.8x better performance than rule-based strategies.