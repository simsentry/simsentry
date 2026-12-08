# CI

SimSentry runs as a job in your CI and gates the merge on your scenarios'
verdicts ([The six gates](README.md#the-six-gates)). The GitHub template runs
on each pull request into `main`. The GitLab template runs on each merge
request and on each push to the default branch. A scenario that fails a
gate, times out or ends in an error fails the job
([Exit codes](results.md#exit-codes)). A failed job blocks the merge when the
repository requires the check to pass. The gate works with the free starter
pack, and [Pro in CI](#pro-in-ci) adds the Pro suite.

| CI | What you copy |
|---|---|
| GitHub Actions | `ci/github-action-template.yml` |
| GitLab CI | `ci/gitlab-ci-template.yml` and `ci/run-ci.sh` |
| Jenkins | the pipeline on this page and `ci/run-ci.sh` |
| any other CI that can run Docker | `ci/run-ci.sh` |

The files are in the `ci/` directory of the
[SimSentry repository](https://github.com/simsentry/simsentry). Take them
from the tag of the release you install, at
`https://github.com/simsentry/simsentry/tree/v<version>/ci`, such as
`v0.1.0` for 0.1.0 ([Versions and upgrades](versions.md)).

The templates run Gazebo, which needs no GPU. SimSentry has no CI template
for Isaac Sim, which runs by hand on a GPU host
([Isaac Sim host](isaac-host.md)).
[Runner size](requirements.md#runner-size) gives the CPUs and the run times
measured for a suite.

## GitHub Actions

1. Copy `ci/github-action-template.yml` into your project at
   `.github/workflows/simsentry.yml`. It is the only file the pipeline needs.
   It validates the seeds, runs them headless on Gazebo, and publishes the
   JUnit report and the replay bundles.
2. Check the `env:` block near the top of the file. A repository with no
   seed files of its own sets `SCENARIO_PATH: starter`.

    ```yaml
    env:
      SIMSENTRY_VERSION: "0.1.0"
      SIMSENTRY_IMAGE:   ghcr.io/simsentry/simsentry@sha256:bfcb4bab32439bde5ed837c9e8faa9977c8655abd6dd344dd72d44cad0aa8acd
      SCENARIO_PATH:     ./scenarios/seeds
      REPORT_DIR:        ./simsentry-output
      TAGS:              ""
      SIMSENTRY_CONFIG:  ""
    ```

3. Commit the file, push a branch and open a pull request into `main`.
4. In the branch protection rule for `main`, make the job's check,
   `SimSentry Gate`, a required status check. A merge then waits for it.

| Value | What it sets |
|---|---|
| `SIMSENTRY_VERSION` and `SIMSENTRY_IMAGE` | the release every job installs. Leave them as shipped until you [move to a new release](versions.md#move-to-a-new-release). |
| `SCENARIO_PATH` | your seed directory, or a suite such as `starter` |
| `REPORT_DIR` | where the reports and the replay bundles go |
| `TAGS` | a tag filter, empty for every seed ([Run a subset by tag](#run-a-subset-by-tag)) |
| `SIMSENTRY_CONFIG` | the path to your `simsentry.yaml`, empty to find it or run on the defaults |

### What the pull request shows

- **One run summary comment**, updated on each run. It contains the headline,
  such as `SimSentry: 17 of 18 scenarios passed (1 failed)`, and a
  table of the failed scenarios with each measured value against its gate's
  limit. It also contains a replay command for each failure, and the passed
  scenarios collapsed below. The run's **Summary** page shows the same.
- **The check `SimSentry Scenario Results`** in the **Checks** tab. Each
  scenario is one test case, with its verdict and its duration. A failed one
  reports the gate that tripped, such as
  `collisions: FAIL: 3 collisions (max allowed: 0) [contact]`.
- **The artifacts:**

| Artifact | Uploaded | Kept |
|---|---|---|
| `simsentry-junit-xml` | on every run that writes the JUnit report | 30 days |
| `replay-bundles` | when the job fails | 14 days |

[Reading a result](results.md) explains the report, the summary and a
bundle. [Replay a failure](results.md#from-a-github-run) starts from the
`replay-bundles` artifact.

### Exit codes

The job ends with `simsentry run`'s code
([Exit codes](results.md#exit-codes)), or with the code of `pip` or the
step's shell when one of them stops the job first. A `pip install` that
finds no such release ends with 1. Every exit but 0 fails the job, and so
fails the `SimSentry Gate` check. Exit 1 is a verdict only when the run
wrote this run's `simsentry_results.xml`. With no report, no scenario has a
verdict and no run summary comment is posted.

## GitLab CI

1. Copy `ci/gitlab-ci-template.yml` into your repo as your `.gitlab-ci.yml`:

    ```bash
    cp ci/gitlab-ci-template.yml .gitlab-ci.yml
    ```

2. Copy `ci/run-ci.sh` into your repo at the same path. The
   `simulate-scenarios` job calls it.
3. Check the `variables:` block:

    ```yaml
    variables:
      SIMSENTRY_VERSION: "0.1.0"
      SIMSENTRY_IMAGE:   "ghcr.io/simsentry/simsentry@sha256:bfcb4bab32439bde5ed837c9e8faa9977c8655abd6dd344dd72d44cad0aa8acd"
      SCENARIO_PATH:     "./scenarios/seeds"
      REPORT_DIR:        "./simsentry-output"
      TAGS:              ""
      TIMEOUT_S:         ""
      STRICT_VALIDATE:   "true"
      VERBOSE:           "1"
      ROS_DOMAIN_ID:     "42"
      SIMSENTRY_CONFIG:  ""
    ```

4. Commit, push and open a merge request. GitLab runs two stages:
   `validate`, the seed check, then `simulate`, the Gazebo and Nav2 run.

5. In the project's merge request settings, turn on
   **Pipelines must succeed**. A failed pipeline then blocks the merge.

On GitLab.com's Free tier with GitLab's hosted runners, a new account's
first pipeline fails before any job until the account is verified. The
pipeline shows `Identity verification is required in order to run CI jobs`
([GitLab's page on the error](https://docs.gitlab.com/ci/debugging/#error-identity-verification-is-required-in-order-to-run-ci-jobs)).

The values are those of the GitHub template, and
[Any other CI](#any-other-ci) lists the ones `ci/run-ci.sh` reads.
`ROS_DOMAIN_ID` is the run's ROS domain
([Several jobs on one machine](requirements.md#several-jobs-on-one-machine)).

### What the merge request shows

- **The test summary.** GitLab reads the JUnit report, with one row per
  scenario. The merge request shows the test count and links to the full
  report. On its Reports tab, **View details** on a failed scenario shows
  the failed gates with their numbers, the replay command and the passed
  gates.
- **The job's artifacts**, kept 7 days: the replay bundles and `summary.md`,
  the run summary. The template's comments at its end show how to post
  `summary.md` as a merge request note with a token.

## Jenkins

Copy `ci/run-ci.sh` into your repo. Then use this pipeline as the job's
script, or copy its stage into your own pipeline:

```groovy
pipeline {
    agent any
    stages {
        stage('SimSentry Gate') {
            steps {
                sh '''
                    docker run --rm \
                      --shm-size=512m \
                      -v "$WORKSPACE":/workspace \
                      -e SCENARIO_PATH=/workspace/scenarios/seeds \
                      -e REPORT_DIR=/workspace/simsentry-output \
                      -e SIMSENTRY_VERSION=0.1.0 \
                      ghcr.io/simsentry/simsentry@sha256:bfcb4bab32439bde5ed837c9e8faa9977c8655abd6dd344dd72d44cad0aa8acd \
                      bash /workspace/ci/run-ci.sh
                '''
            }
            post {
                always {
                    archiveArtifacts artifacts: 'simsentry-output/replays/**, simsentry-output/summary.md', allowEmptyArchive: true
                    junit 'simsentry-output/simsentry_results.xml'
                }
            }
        }
    }
}
```

The stage works only when the job's workspace exists at the same path on
the Docker host. The Docker host, not the Jenkins container, resolves the
directory that `-v "$WORKSPACE":/workspace` mounts. With Jenkins' home in its
default named volume, Docker mounts an empty directory, and the job ends with
`bash: /workspace/ci/run-ci.sh: No such file or directory`. Mount Jenkins'
home at the same path on the host.

On every build, passed or failed, `archiveArtifacts` keeps the replay
bundles and `summary.md` that the build wrote. The `junit` step then
publishes the report. A scenario that does not pass fails the build.
SimSentry has not tested a merge check on Jenkins.

## Any other CI

Any CI that can run Docker uses `ci/run-ci.sh`, the script the GitLab
template calls. It starts Xvfb, installs SimSentry, validates the seeds,
runs them and cleans up. It runs inside the SimSentry CI image, which contains
ROS 2, Gazebo, Nav2 and the TurtleBot3. Your job does three things:

1. Check out your repo, with `ci/run-ci.sh` in it.
2. Pull the CI image the templates reference.
3. Run the script inside the image, with your repo mounted at `/workspace`:

```bash
docker run --rm --shm-size=512m \
  -v "$PWD":/workspace \
  -e SCENARIO_PATH=starter \
  ghcr.io/simsentry/simsentry@sha256:bfcb4bab32439bde5ed837c9e8faa9977c8655abd6dd344dd72d44cad0aa8acd \
  bash /workspace/ci/run-ci.sh
```

| Variable | Default | What it sets |
|---|---|---|
| `SCENARIO_PATH` | `/workspace/scenarios/seeds` | your seed directory, or a suite: `starter`, `limits`, `pro` or `pro-limits` |
| `REPORT_DIR` | `/workspace/output` | where the reports and the replay bundles go |
| `REPORT_FORMAT` | `junit` | `simsentry run --format`: `junit`, `json` or `all` |
| `TAGS` | empty, every seed | a tag filter, a comma-separated list |
| `TIMEOUT_S` | each seed's own | every seed's time budget, in seconds |
| `STRICT_VALIDATE` | `true` | `simsentry validate --strict`, which also tries to build each seed's world and map |
| `VERBOSE` | `1` | 0 quiet, 1 normal, 2 debug |
| `SIMSENTRY_CONFIG` | empty | the path to your `simsentry.yaml` |
| `SIMSENTRY_VERSION` | the script's own release | the `simsentry` release to install |

### Exit codes of `ci/run-ci.sh`

| Exit | When |
|---|---|
| 0 | every scenario passed |
| 1 | this run's report lists a scenario that did not pass. Its JUnit `type` names the cause, so an error with no robot verdict also ends with 1. |
| 2 | no verdict. A check before the run, a command of the script, `simsentry validate` or `simsentry run` stopped the job, or the run left no report that lists a scenario that did not pass. |
| 3 | SimSentry did not install, so no scenario ran |
| 130 | the run was interrupted ([When a job is canceled](#when-a-job-is-canceled)) |
| any other | a signal killed the job or a command in it, or `simsentry run` could not start |

Exit 2 and 3 are never a pass. A pipeline rule that allows either code lets
through a job that checked nothing. The GitHub template's
[exit codes](#exit-codes) differ: a `TAGS` value that matches no seed ends
with 1 there and with 2 here.

Before the run, the script removes the reports and the `replays/` directory an
earlier job left in `REPORT_DIR`. On exit 1 or 130, it prints how many scenarios failed a gate,
ended because the run refused the robot or found it too wide for the seed, timed out, or ended
in an error with no robot verdict.

### When a job is canceled

A canceled or timed-out job sends the run SIGTERM. `docker stop` does, and
GitHub Actions does 7.5 s after it sends SIGINT to the step's shell.
`simsentry run` handles both signals like a Ctrl-C, and exits 130
([Exit codes](results.md#exit-codes)). GitHub Actions kills the step's
processes 10 s after its SIGINT, and `docker stop` kills the container 10 s
after its SIGTERM. In SimSentry's measured cancellations on both engines, at
`--parallel 1` and 4, every run exited within 3.1 s of the signal.

The run writes both reports each time a scenario finishes. So a job killed
before the run's teardown ends keeps the reports of the scenarios that
finished, and nothing in them says that the run stopped.

The run does not handle a signal that arrives in about its first second.
Python is still starting and loading SimSentry then, and the run has not
installed its signal handlers yet. No scenario has started that early, so a
run that the signal ends writes no report. What the signal does depends on how
the run was started:

| How `simsentry run` was started | SIGTERM before the handlers | SIGINT before the handlers |
|---|---|---|
| as the container's first process, as in the GitHub template | ignored, and the run goes on | ends the run with exit 130 or 1, or is lost and the run goes on |
| in the background by a script, as `ci/run-ci.sh` does | ends the run with exit 143 | ignored, and the run goes on |

On the one host where SimSentry measured this, a signal sent 0.92 s after
`simsentry run` started arrived before the run had installed its handlers. The
run handled every signal sent 1.25 s or later.

A suite on a CPU-starved host retries some scenarios, and can reach the
job's time limit that way
([A CPU-starved host](requirements.md#a-cpu-starved-host)). A scenario
still waiting for its retry is in both reports as its `host_cpu_short`
error.

The signal has to reach `simsentry run`, and a shell does not pass a signal
on to a command it waits for. So the GitHub template runs `docker run` and
`simsentry run` with `exec`, and `ci/run-ci.sh` sends the signal on to its
`simsentry run`. If your pipeline calls `simsentry run` from a script of its
own, make it the script's last command with `exec`, or send the signal on
the same way.

## Pro in CI

Pro is the Python package `simsentry-pro`, installed on the same CI image
from SimSentry's private index. The license key from your purchase email is
the index token:

```bash
simsentry-install --upgrade --extra-index-url "https://__token__:${SIMSENTRY_LICENSE}@<index-host>/simple/" "simsentry-pro==${SIMSENTRY_VERSION}"
```

`<index-host>` is in the purchase email. Store the key as a masked CI
secret, never in a file in the repository, and give it to the job as
`SIMSENTRY_LICENSE`. The license check at run time reads the same variable.
Add the line wherever the pipeline installs `simsentry`:

| Pipeline | Where |
|---|---|
| the GitHub template | both `bash -c` blocks, in the validate step and the run step, with the version written as `${{ env.SIMSENTRY_VERSION }}` |
| the GitHub template's key | `SIMSENTRY_LICENSE: ${{ secrets.SIMSENTRY_LICENSE }}` in the `env:` of both steps, and `-e SIMSENTRY_LICENSE` in the `docker run` of both steps |
| the GitLab template | the `validate-seeds` script, and the `simulate-scenarios` script before the `ci/run-ci.sh` call |
| a pipeline of your own | every install, with `SIMSENTRY_VERSION` set to the release of the image you run |

Each template's comments at its end show the lines in place. Then select
the Pro suite, `--suite pro`, or `SCENARIO_PATH: "pro"` in the templates
([The suites](seeds-and-gates.md#the-suites)). One `SIMSENTRY_VERSION` pins
both packages
([Both packages at one version](versions.md#both-packages-at-one-version)).

## Workers

`--parallel N` runs N scenarios at once on Gazebo. Plan for two CPUs per
worker ([Runner size](requirements.md#runner-size)). With fewer CPUs, the
run starts fewer workers and the suite takes longer
([What each Gazebo worker needs](requirements.md#what-each-gazebo-worker-needs)).

On GitHub's standard hosted runner for public repositories (4 vCPUs),
SimSentry has not measured how many workers the run starts at
`--parallel 2` or how long the suite takes. The run sets its worker count
from the CPU time it receives in a 2 s measurement
([What each Gazebo worker needs](requirements.md#what-each-gazebo-worker-needs)).
SimSentry measured the 4-core rows of
[Runner size](requirements.md#runner-size) on 4 CPUs of rented machines with
Xeon E5-2630 v4, Core i7-10870H and Ryzen 7 2700X processors.

| CI | Where to set it |
|---|---|
| GitHub Actions | add `--parallel N` to the run step's `simsentry run`, or set `parallel:` in `simsentry.yaml` |
| GitLab CI and any other CI | `parallel:` in `simsentry.yaml`. `ci/run-ci.sh` takes no `--parallel`. It reads the file `SIMSENTRY_CONFIG` points to, or else finds `simsentry.yaml` at the repository root by itself. |

## Run a subset by tag

Every seed has a `tags` list, such as `["basic", "narrow"]`. Set `TAGS` to
a comma-separated list to run only the seeds whose `tags` list contains at least
one of them. Leave it empty to run every seed.

| CI | Where to set it |
|---|---|
| GitHub Actions | the `env:` block, as `TAGS: "narrow,zone_compliance"` |
| GitLab CI | the `variables:` block |
| any other CI | `-e TAGS=narrow` in the `docker run` |

## Time budgets

Each seed sets its own time budget, and a slow runner does not shorten the
robot's drive ([Time budgets](run-options.md#time-budgets)).

| CI | Every seed's budget | The job's own limit |
|---|---|---|
| GitHub Actions | add `--timeout S` to the run step's `simsentry run` | `timeout-minutes:` on the `simsentry-gate` job, 90 as shipped |
| GitLab CI | `TIMEOUT_S` | `timeout:` on the job, 90 minutes on `simulate-scenarios` as shipped |
| any other CI | `TIMEOUT_S` | your CI's own job limit |

A suite on a CPU-starved host retries some scenarios and takes longer.
Set the job's own limit for that time
([A CPU-starved host](requirements.md#a-cpu-starved-host)).
