# runtime dispatch

The optional `dispatch` section controls how structures are assigned to
workers and batches. It is independent of the {doc}`scheduler <schedulers>`, which controls
where those workers run.

Defaults are `worker: batch`, `batch_size: 1`, `share_workdir: false`, and
`retain_info: false`. A simulation is one runtime applied to one input
structure. Compatible batch runtimes share a worker automatically, so
`batch_size` counts simulations across both structures and runtime variants.
This example groups up to 16 simulations in each batch and
preserves input metadata on collected structures:

```yaml
potential:
  provider: emt
executor:
  provider: ase
  method: min
  parameters:
    stop:
      fmax: 0.05
      steps: 300
dispatch:
  worker: batch
  batch_size: 16
  retain_info: true
```

Set `share_workdir: true` when every task should run in one shared batch and
write to the shared result catalog. In this mode, the number of tasks overrides
`batch_size`:

```yaml
dispatch:
  worker: batch
  share_workdir: true
```

Use `worker: single` when every structure needs an independent local worker,
as in Monte Carlo exploration:

```yaml
dispatch:
  worker: single
```

`single` is supported only by driver runtimes. Reactor runtimes require
`worker: batch` and do not support `share_workdir` or `retain_info`.

The scheduler's `concurrent_tasks` controls how many simulations in a batch
run simultaneously; it does not change which simulations belong to the batch.
See {doc}`runtime-broadcast` for compatibility rules and a four-simulation,
four-GPU Slurm example. There is no separate variant-grouping option.

## pair runtimes with structures

Set `dispatch.pairing: zip` to pair expanded runtime 0 with input structure
0, runtime 1 with structure 1, and so on. This applies after executor broadcasts
or explicit runtime lists are expanded. The numbers must match exactly; there
is no implicit singleton broadcast in this mode. The default `product`
continues to apply every runtime to every structure.

```yaml
dispatch:
  worker: batch
  pairing: zip
  batch_size: 4
scheduler:
  provider: slurm
  parameters:
    concurrent_tasks: 1
```

For 23 umbrella bias variants and 23 ordered starting structures this creates
23 simulations in six jobs (4+4+4+4+4+3), running serially within each job.
Use one broadcast path whose values are complete PLUMED input lists to keep
related bias parameters together, rather than broadcasting multiple independent
paths and creating a product of centers.

Zip mapping currently requires compatible driver runtimes that fit in one
batch worker, with `share_workdir: false`. Mixed pairing modes and incompatible
runtime groups are rejected rather than pairing against the wrong structure.
The mapping and mode are stored in the prepared plan and survive job restarts.
Use a new plan directory when changing mapping mode.

Mapping names are consistently `zip` and `product`: `broadcast.mode` combines
parameter lists, while `dispatch.pairing` combines expanded runtimes with input
structures. Historical `pairwise` and `cartesian` dispatch values are accepted
as aliases for saved-plan compatibility. Their original serialized spelling is
preserved when reading old plans so existing job fingerprints remain valid.
Use `zip` and `product` in new configurations.
