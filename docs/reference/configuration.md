# simsentry.yaml

`simsentry.yaml` is the project's configuration file. It sets the robot under
test, the navigation files, the site policy and the run's defaults. A CLI
option wins over the file, which wins over the built-in default. A command
stops on a key it does not know, so a typo is never ignored. A relative path
in the file is read from the directory the file is in.

## Where a command finds it

A command reads the first file it finds in this order, and looks in no other
directory:

| Order | Where | When it is missing |
|---|---|---|
| 1 | the file `--config <file>` points to | the command stops: `Config file not found` |
| 2 | the file the `SIMSENTRY_CONFIG` environment variable points to | the command stops: `SIMSENTRY_CONFIG points to a missing file` |
| 3 | `simsentry.yaml` in the directory the command runs in | the next row |
| 4 | `simsentry.yml` in the same directory | the next row |
| 5 | none: the built-in defaults, which run the [reference robot](../robot.md#the-reference-robot) | |

## Every key

The example below is the reference. It is
[`simsentry.example.yaml`](https://github.com/simsentry/simsentry/blob/main/src/simsentry.example.yaml)
from the repository, shown whole. Copy it to your project root as
`simsentry.yaml` and edit it.

```yaml
--8<-- "src/simsentry.example.yaml"
```
