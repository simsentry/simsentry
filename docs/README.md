# SimSentry documentation

SimSentry is a verification pack for ROS 2 Nav2 robots. It drives your robot
through simulated warehouse scenarios, and each scenario judges the run with
the gates it sets.
Each scenario's verdict goes into a JUnit report that your CI reads. A failed
scenario fails the CI job. Every scenario also saves a replay bundle, so you
can run a failed scenario again locally.

## The six gates

| Gate | Fails when the robot |
|---|---|
| `collisions` | touches anything other than the floor |
| `min_clearance_m` | comes closer to an obstacle than the clearance floor |
| `max_speed_mps` | drives faster than the speed ceiling |
| `speed_zone_violation` | drives faster than a speed zone's limit inside that zone |
| `forbidden_zone_entry` | enters a forbidden zone |
| `goal_reached` | does not reach its goal |

The speed ceiling, the zone limits and the clearance floor come from the
scenario. The site settings in `simsentry.yaml` (`site.speed_limit_mps`,
`site.speed_zone_limits_mps` and `site.min_clearance_m`) replace them for a
whole run. [Seeds and gates](seeds-and-gates.md) says how each gate measures.

## Free and Pro

| Feature | Free | Pro |
|---|:-:|:-:|
| `starter` suite (18 seeds) and `limits` suite (1 seed) | <span class="ss-yes" role="img" aria-label="Yes">✓</span> | <span class="ss-yes" role="img" aria-label="Yes">✓</span> |
| `pro` suite (32 seeds) and `pro-limits` suite (1 seed) | <span class="ss-no" role="img" aria-label="No">✗</span> | <span class="ss-yes" role="img" aria-label="Yes">✓</span> |
| Six gates, the JUnit report and the run summary | <span class="ss-yes" role="img" aria-label="Yes">✓</span> | <span class="ss-yes" role="img" aria-label="Yes">✓</span> |
| Replay bundles | <span class="ss-yes" role="img" aria-label="Yes">✓</span> | <span class="ss-yes" role="img" aria-label="Yes">✓</span> |
| CI templates | <span class="ss-yes" role="img" aria-label="Yes">✓</span> | <span class="ss-yes" role="img" aria-label="Yes">✓</span> |
| Gazebo Classic, with your own robot | <span class="ss-yes" role="img" aria-label="Yes">✓</span> | <span class="ss-yes" role="img" aria-label="Yes">✓</span> |
| Isaac Sim, with your own robot | <span class="ss-no" role="img" aria-label="No">✗</span> | <span class="ss-yes" role="img" aria-label="Yes">✓</span> |
| Moving people and vehicles | <span class="ss-no" role="img" aria-label="No">✗</span> | <span class="ss-yes" role="img" aria-label="Yes">✓</span> |
| Scenario generator | <span class="ss-no" role="img" aria-label="No">✗</span> | <span class="ss-yes" role="img" aria-label="Yes">✓</span> |
| HTML and JSON evidence reports | <span class="ss-no" role="img" aria-label="No">✗</span> | <span class="ss-yes" role="img" aria-label="Yes">✓</span> |
| Rosbag metrics | <span class="ss-no" role="img" aria-label="No">✗</span> | <span class="ss-yes" role="img" aria-label="Yes">✓</span> |
| Email support | <span class="ss-no" role="img" aria-label="No">✗</span> | <span class="ss-yes" role="img" aria-label="Yes">✓</span> |

The free package is MIT licensed.

## Quick start

After you [install](install.md) SimSentry, check the starter suite, run it,
then watch a gate fail and replay that scenario:

```bash
simsentry validate --suite starter --strict
simsentry run --suite starter
simsentry run --suite limits
simsentry replay --bundle ./output/replays/wh_nav_bas_017
```

The `limits` scenario sets a 0.18 m/s speed ceiling that the reference
TurtleBot3 exceeds, so its `max_speed_mps` gate fails.
[First run](first-run.md) explains each step and its output.

## Where to start

| To | Read |
|---|---|
| Install SimSentry and add Pro | [Install](install.md) |
| Run your first scenarios | [First run](first-run.md) |
| Gate pull requests in CI | [CI](ci.md) |
| Read a report and replay a failure | [Reading a result](results.md) |
| Learn the scenarios and the gates | [Seeds and gates](seeds-and-gates.md) |
| Test your own robot | [Your own robot](robot.md) |
| Check hosts, GPU and run sizes | [Requirements](requirements.md) |
| See what SimSentry installs, writes and reaches on the network | [Host and network](host-and-network.md) |
| Move to a new release | [Versions and upgrades](versions.md) |
| Know what a verdict can and cannot show | [What a verdict shows](verdict-scope.md) |
| Find a message and its fix | [Troubleshooting](troubleshooting.md) |
| Look up an option | [Command line](reference/cli.md) and [`simsentry.yaml`](reference/configuration.md) |

## Project links

- [Repository](https://github.com/simsentry/simsentry) and
  [issue tracker](https://github.com/simsentry/simsentry/issues)
- [Changelog](https://github.com/simsentry/simsentry/blob/main/CHANGELOG.md)
- [Pricing and trials](https://simsentry.io/#pricing)

To cite SimSentry, use [`CITATION.cff`](https://github.com/simsentry/simsentry/blob/main/CITATION.cff). The [repository page](https://github.com/simsentry/simsentry#citing-simsentry) gives it as BibTeX.
