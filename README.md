# Tennis set scores by recursion and simulation

Player A holds with probability 0.79, player B with 0.64. A serves first. What fraction of sets finish 6–2? [The recursion](src/tennis_sim/set_filter.py) carries the next server through the score grid. [The simulation](src/tennis_sim/simulate.py) independently samples games until a two-game margin or a tiebreak.

```sh
python -m pip install numpy pytest
PYTHONPATH=src python run.py
PYTHONPATH=src python -m pytest tests
```

The example uses 20,000 draws and a fixed seed. The tests compare both starting servers against exact score probabilities. At 6–6 the tiebreak is a single Bernoulli draw with a supplied probability, 0.5 by default. Hold rates are constant within a set. Change the example in [run.py](run.py) to examine different assumptions.

The [game model](src/tennis_sim/markov.py) also converts an independent point probability to a hold probability by conditioning on reaching deuce. The optional inference code in `micro.py` still depends on missing application types. It is outside this scoring example.
