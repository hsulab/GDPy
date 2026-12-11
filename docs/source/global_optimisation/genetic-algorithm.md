(global-optimisation-ga)=

# genetic algorithm

A genetic algorithm searches for low-energy structures by evolving a population
of candidates. It is useful when the configuration space is too large for
systematic enumeration and structural features from good candidates can be
recombined to discover better ones.

```{toctree}
:maxdepth: 2

operators
```

Find runnable recipes in the central {doc}`examples catalogue <examples/index>`.

See {ref}`exploration-output-layout` for output directories and restart metadata.

GA prints a setup box and a box for each generation, with worker output nested
inside. Each generation ends with its status, committed evaluation and extinction
counts, best eligible objective, and elapsed time for the current invocation.
Resumed generations show the number of evaluations already committed. Routine
diagnostics remain available at DEBUG level, and warnings remain visible.

Two text files retain the candidate details outside the console boxes:

- `tmp_folder/genN/history.log` lists committed reproduction, mutation, and
  random/builder steps, including intermediate mutations, candidate IDs, parents,
  origins, builder names, and operation descriptions. The header includes the
  production stage and reproduction/mutation attempt totals. Individual failed
  attempt diagnostics are not stored in the database and cannot be reconstructed.
- `candidates.log` in the exploration directory collects evaluated candidates
  across all generations, with timestamp, candidate ID, fitness (`raw_score`),
  extinction flag, and species counts. Fitness is maximised; it is distinct from
  the minimised objective shown in the generation box. Searches with
  `system.search_units.kind: molecule` report fragment/species counts; other
  searches report elemental atom counts, regardless of crossover provenance tags.

These files are regenerated from committed database records at generation and
invocation boundaries, including partial results when an invocation fails.
Timestamps come from the original database records. Resuming a search refreshes
the files without duplicating entries and also reconstructs history for older runs.

Completed searches also write a compact 1200 × 600 `results/history/family_tree.png`.
The family tree places candidates in generation rows
and connects parents to offspring. Only candidate IDs, generation numbers, and
the objective color bar are labeled, with the same `coolwarm` palette as BH.
When initialization uses multiple builders, the initial row is grouped and
directly labeled by builder name to compare their energies and descendants.
Candidate IDs are shown
when space permits, including 20 candidates per generation across an initial
population and 10 evolved generations. Larger searches use smaller markers and
omit IDs when necessary. Intermediate mutations retain the original crossover parents
instead of creating self-links. The figure is rebuilt from database history when
reporting a completed search, including after a restart.

## search cycle

A typical GA search repeats the following steps:

1. **Initialise** a diverse population of valid structures.
2. **Evaluate** each candidate by relaxing it and calculating its objective,
   usually energy.
3. **Select** parent structures, favouring strong candidates while retaining
   enough diversity to avoid premature convergence.
4. **Reproduce** candidates with crossover and mutation operators.
5. **Relax** the offspring to nearby local minima.
6. **Update** the population and test the convergence criterion.

```{image} ../../images/ga.png
:align: center
:alt: Genetic algorithm search cycle
:width: 800
```

The shared {ref}`global-optimisation-population` reference defines population
sizes, builders, and comparison for both GA and BH.

## components in gdpx

gdpx separates the search policy from candidate construction and evaluation:

- A builder generates the initial population and any fresh random candidates.
- Crossover combines parts of two parent structures.
- Mutation introduces structural variation into offspring.
- A comparator identifies similar candidates and helps maintain diversity.
- The configured runtime relaxes and scores every candidate.
- A convergence rule determines when the search ends.

The quality of a search depends on balancing exploitation of low-energy
structures with exploration of new regions. An overly similar population can
converge early, while excessive random variation can prevent useful structural
features from being retained.

## running a ga search

The {ref}`genetic-algorithm` guide contains gdpx's YAML configuration reference,
available operators, command-line example, and application links.

## Mutation completion

A generation can fill shortages from failed crossover or mutation attempts by
mutating eligible parents instead of invoking a random structure builder:

```yaml
strategy:
  method: genetic_algorithm
  reproduction:
    size: 12
    maximum_attempts: 12
    mutation_probability: 0.8
  mutation:
    size: 4
  completion:
    method: mutation
    maximum_attempts: 200
```

The generation size still comes from `system.generation.total_size`. Completion
uses the same configured mutation operators and parent selector as ordinary
mutation, filling all remaining slots. Its attempt budget is per generation,
including failed attempts, and defaults to ten times the generation size.
Successful candidates and attempt counts are checkpointed; resuming continues
from those counts without duplicating candidates. Exhaustion raises an error
without falling back to random generation. Completion offspring are recorded as
mutations with their parent IDs and `CompletionMutation` origin.

The default completion method is `builder`. With one population builder, omit
`completion` to use it for all remaining offspring. This includes the implicit
`random` builder when `population.builders` is omitted. Multiple builders require
`completion.builders`, a list of `{name: random, proportion: 1.0}` entries.
Proportions default to 1.0 and are normalized. Do not combine builders with
`method: mutation`. The legacy `builder_proportions` spelling remains supported.
Changing an already-started builder completion into mutation completion requires
a fresh search directory.
