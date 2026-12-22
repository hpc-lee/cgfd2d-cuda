# cgfd2d-cuda Example

`example/elastic_iso_cfspml_code_analytic/` is a complete runnable example
showing the primary usage of `cgfd2d-cuda`: JSON configuration plus the
command-line entry point. It includes:

- `config.json`: a 61x41 Cartesian-grid elastic isotropic case with CFSPML
  absorbing boundaries, a free top surface, a code-generated medium, and an
  analytic moment source.
- `inputs/source.json` and `inputs/station.json`: manually maintained input
  files.
- `plot.py`: reads the solver output and writes `figure.png` (final Vx
  snapshot).
- `figure.png`: the output figure for this example.
- `output/`: solver output directory created when the example is run.

## Run the example

From the repository root:

```bash
python3 -m cgfd2d example/elastic_iso_cfspml_code_analytic/config.json
python3 example/elastic_iso_cfspml_code_analytic/plot.py
```

The plot script writes `example/elastic_iso_cfspml_code_analytic/figure.png`.
See `example/elastic_iso_cfspml_code_analytic/README.md` for the coverage and
files, and [`../docs/configuration.md`](../docs/configuration.md) for all
configuration options, including other media, boundaries, sources, media
input ways, and equivalent-medium methods.

## Create your own model

1. Copy the example directory:

   ```bash
   cp -r example/elastic_iso_cfspml_code_analytic example/my_model
   ```

2. Edit `example/my_model/config.json` using the parameter reference in
   [`../docs/configuration.md`](../docs/configuration.md). You can change the
   grid, time step, boundaries (`cfspml`/`ablexp`/`free`), medium type/input
   method, source, station file, receiver lines, snapshots, and output
   directory.
3. Edit `inputs/source.json`, `inputs/station.json`, and any media files
   referenced by the configuration by hand for your model.
4. Run `python3 -m cgfd2d example/my_model/config.json` and inspect the
   `output/` directory (or adapt `plot.py` to plot another variable/frame).
