# Rosbag metrics (Pro)

With Pro installed and licensed, a run records a rosbag of the drive and
reads speed and the world-frame track back from it. The free package measures
both from the `/odom` stream it records itself, which carries the same
messages. The bag adds a stored copy of those messages that `ros2 bag` can
replay and analyze again, so a verdict can be checked later against the
messages themselves. There is nothing to configure. Without a valid license,
a run records no bag, logs why, and its gates read the streams, as on the
free package.

## Which runs record a bag

| Run | Bag |
|---|---|
| Gazebo, sequential or with `--parallel` | yes, one per scenario |
| Isaac Sim at `--parallel 1` | yes |
| Isaac Sim with `--parallel` above 1 | no. Its speed gate reads the stream, and its zone and clearance gates the ground-truth track. |
| A replay | a new bag, in the replay's own bundle. A replay never reads the recorded bag. |

## What the bag holds

The recorder runs from just before the goal is sent until the drive ends,
and records six topics: `/odom`, `/scan`, `/tf`, `/tf_static`, `/clock` and
`/cmd_vel`. On the reference Carter it also records the low scan,
`/scan_low`. It asks for `/tf` and `/cmd_vel` with keep-all history, reliable
delivery and volatile durability, and for the other topics with rosbag2's
default request. A publisher of `/tf` or `/cmd_vel` that offers only
best-effort delivery is not recorded. The recorder uses the ROS
distribution's default storage, sqlite3 on Humble and mcap on Jazzy (Isaac
Sim). The bundle keeps the bag uncompressed
in `rosbag/`, as `metadata.yaml` and `rosbag_0.db3` or `rosbag_0.mcap`.

A recorder that fails to start is logged, and the run goes on without it. Its
gates then read the streams.

## What is measured

The run reads `/odom` and `/scan` from the bag. The other topics are kept
for replay and debugging. The result is the `rosbag_metrics` record in the
scenario's metrics, in `result.json` and the JSON report:

| Field | What it contains |
|---|---|
| `max_speed_mps` | the peak planar speed from the `/odom` twist, over every message |
| `min_lidar_range_m` | the smallest valid `/scan` range as the lidar reported it, or `null` when the bag has no valid scan. No gate reads it. |
| `speed_samples` | `(t, speed)` per `/odom` message |
| `speed_track` | `(t, x, y, yaw, speed)` per `/odom` message, in the world frame |
| `message_counts` | the messages per recorded topic |
| `bag_duration_s` | the time between the first and the last message stamp |
| `first_stamp_s` | the first message's stamp on the simulator clock, which every `t` counts from |
| `stream_heads` | when the bag's `/odom` series began after the goal, the stamp of the bag's first `/odom` message |

Sample times come from the messages' header stamps, so they are simulation
time, and a slow host does not stretch them. The bag has no collision field.
`collisions` reads the contact stream on every tier.

## What changes in the verdicts

`max_speed_mps` reads the bag when the bag has a speed value, and the
`/odom` stream otherwise. The zone gates and `min_clearance_m` read the
world-frame track: ground truth first, then the bag, then the stream. So on
Isaac Sim they read the chassis track, and they fall back to the bag only
when the run recorded no ground truth. `goal_reached` checks Nav2's result
against the same track. `collisions` never reads the bag. Each verdict
carries its source's tag:

```text
max_speed_mps: FAIL: over the 0.30 m/s limit (+0.02 m/s tolerance) for 1.40 s from t=48.2 s, peak 0.312 m/s [rosbag]
```

Before it sends the goal, the run waits up to 20 s for the recorder to
subscribe to `/odom`. When the bag's `/odom` series still starts after the
goal, the stream's samples from before it are put ahead of it. The gate then judges the whole drive,
and the tag says where the bag starts:

```text
max_speed_mps: PASS: max speed 0.262 m/s, within the 1.20 m/s limit (+0.02 m/s tolerance) [rosbag from t=41.2 s, stream before]
```

A bag that is missing, unreadable or has no valid sample is not used. The
run logs that, and the gates read the streams. A bag that stopped part way
is used, and it is judged on its own coverage, so it can leave its gate
inconclusive ([Reading a result](results.md#skipped-and-inconclusive-gates)).

The bag and the `/odom` stream carry the same messages, and the run reduces
them the same way. So a seed's speed limit and clearance floor mean the same
on both tiers, and a free number compares with a Pro one. In 1,970 runs of the
reference TurtleBot3s on Gazebo, the stream's raw lidar minimum equaled the
bag's in every run. On Isaac Sim, 1 of 3,001 runs lost 50 scans, all in one
1.7 s gap on a host whose load average was above its CPU count. A `/scan`
stream that did not record every scan counts the missing ones as
`scan_coverage.lost_messages` in `result.json`. The bag's scans get no such
count.

On Gazebo the streams' subscribers run at a lower priority than the
simulator, so on a CPU-starved host they can miss a message the bag keeps.
Measured against the bag, per batch of 52 runs at two CPUs a worker, the
streams missed at most 0.04 % of `/scan` messages with one to eight workers. No gap between two scans was longer than the reference lidar's
0.2 s period. They missed up to 0.65 % of `/odom` messages.

## In the reports

The [JSON report](evidence-reports.md#the-json-report) contains the whole
`rosbag_metrics` record, samples included. The
[HTML report](evidence-reports.md#the-html-report) draws two charts per
scenario, each with the limit as a dashed line. The speed chart comes from the
source `max_speed_mps` was judged on, and the clearance chart from the
world-frame track. Each chart keeps 120 points, with each bucket's highest and
lowest value, so a spike stays visible.
