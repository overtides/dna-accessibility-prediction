# Docker

Docker provides a consistent environment for running the project and its system dependencies.

Run the following commands from the repository root unless otherwise specified.

## Build the Docker Image

Build the project image:

```bash
docker build -t dna-accessibility .
```

## Run Standard Training

Using the project configuration:

```bash
docker run --rm -it \
  -v "$PWD:/app" \
  dna-accessibility \
  python main.py --config config.json
```

Using the default configuration:

```bash
docker run --rm -it \
  -v "$PWD:/app" \
  dna-accessibility \
  python main.py
```

## Run Other Workflows

Frozen-backbone training:

```bash
docker run --rm -it \
  -v "$PWD:/app" \
  dna-accessibility \
  python frozen_backbone.py
```

Frozen-backbone training with configuration:

```bash
docker run --rm -it \
  -v "$PWD:/app" \
  dna-accessibility \
  python frozen_backbone.py --config config.json
```

Grid search:

```bash
docker run --rm -it \
  -v "$PWD:/app" \
  dna-accessibility \
  python grid_search.py
```

## TensorBoard

Start TensorBoard in a separate terminal:

```bash
docker run --rm -it \
  -v "$PWD:/app" \
  -w /app \
  -p 6007:6006 \
  dna-accessibility \
  tensorboard --logdir=/app/runs --host=0.0.0.0 --port=6006
```

Open TensorBoard in your browser:

[http://localhost:6007](http://localhost:6007)

TensorBoard reads existing event files, so training does not need to be repeated if the logs already exist.

A message such as `TensorFlow installation not found - running with reduced feature set` is informational. TensorBoard can still run without TensorFlow.

To locate event files on the host:

```bash
find runs -name "events.out.tfevents*"
```

TensorBoard smoothing only changes how curves are displayed. It does not modify the underlying training results.

## Independent Checkpoint Evaluation

Saved checkpoints can be evaluated independently from the project working directory inside the container:

```bash
docker run --rm -it \
  -v "$PWD:/app" \
  -w /app \
  dna-accessibility \
  python -m modeling.evaluate Experiment_1
```

Evaluate the last checkpoint:

```bash
docker run --rm -it \
  -v "$PWD:/app" \
  -w /app \
  dna-accessibility \
  python -m modeling.evaluate Experiment_1 --which last
```

Evaluate the validation split:

```bash
docker run --rm -it \
  -v "$PWD:/app" \
  -w /app \
  dna-accessibility \
  python -m modeling.evaluate Experiment_1 --split val
```

Additional supported splits include `train`, `test`, and `all`, depending on the evaluator configuration.

## Cleanup

Cleanup commands are run on the host from the repository root, not inside the container.

The project provides Makefile cleanup targets:

```bash
make clean
make clean-all
```

Check the Makefile before running cleanup commands to understand which files each target removes. Back up any generated results you want to retain before running cleanup.