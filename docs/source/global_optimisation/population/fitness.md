(global-optimisation-fitness)=

# fitness

`population.objective` defines the quantity to minimise. `population.fitness`
converts its negative score into **final fitness**, which controls selection
probabilities for GA parents and BH/SA chain starts.

```yaml
population:
  fitness:
    method: tanh+s+p
    steepness: 2.0
    midpoint: 0.5
    similarity_exponent: 0.5
    participation_exponent: 0.5
```

These are the defaults. Omit the section to retain them.

## base fitness

For objective value $O_i$, define the score $q_i=-O_i$ and normalise it over the
current retained population:

$$
x_i = \frac{q_i-\min_j q_j}{\max_j q_j-\min_j q_j}.
$$

The tanh transformation gives the base fitness:

$$
\operatorname{base\_fitness}_i
= \frac{1}{2}\left[1+\tanh\left(k(x_i-m)\right)\right],
$$

where $k$ is `steepness` and $m$ is `midpoint`. Lower objectives receive higher
base fitness. If all scores are equal, every candidate receives base fitness 1.

`steepness` must be finite and positive. Larger values sharpen the transition
around `midpoint`, which must lie in $[0,1]$. The transformation uses relative
scores: the same objective can receive different fitness in a different pool.

## final fitness

Let $n_{s,i}$ count similar historical candidates and $n_{p,i}$ count previous
GA pairing participation. Define the penalty factors

$$
S_i=(1+n_{s,i})^{\alpha}, \qquad P_i=(1+n_{p,i})^{\beta},
$$

where $\alpha$ is `similarity_exponent` and $\beta$ is
`participation_exponent`. Both must be finite and nonnegative; zero disables
the corresponding penalty.

| `method` | Final fitness |
| --- | --- |
| `tanh` | $\operatorname{base\_fitness}_i$ |
| `tanh+s` | $\operatorname{base\_fitness}_i/S_i$ |
| `tanh+p` | $\operatorname{base\_fitness}_i/P_i$ |
| `tanh+s+p` | $\operatorname{base\_fitness}_i/(S_iP_i)$ |

Only terms selected by `method` apply, regardless of the other exponent settings.
BH and SA have no GA participation counts, so $P_i=1$: their `tanh+p` is equivalent
to `tanh`, and their default `tanh+s+p` is equivalent to `tanh+s`. Selection calls
that explicitly bypass history use base fitness alone.

The similarity penalty reduces repeated selection around heavily represented
structures; the participation penalty reduces repeated use of the same GA
parents. Neither changes the objective, retained-population ranking, or strategy
acceptance rules.

## selection probabilities

Within the eligible candidate set $A$, selectors use

$$
p_i = \frac{\operatorname{fitness}_i}
{\sum_{j\in A}\operatorname{fitness}_j}.
$$

GA compatibility filters can restrict $A$, while base fitness is still computed
against the full retained population. Numerical evaluation uses logarithms for
penalties and a small positive floor to keep probabilities defined under extreme
parameter values.
