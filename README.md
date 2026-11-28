# Anomaly detection on ESA spacecraft telemetry

I wanted to answer a simple question: if you want a satellite to spot its own anomalies, do you actually need machine learning, or is a good old limit check enough?

To find out, I used 14 years of real telemetry from an ESA mission (the [ESA-ADB](https://github.com/kplabs-pl/ESA-ADB) benchmark, Mission1) and compared classical monitoring against a small neural network.

Short answer for these channels: the limit check won. On data the models had never seen (2011–2013), a per-channel limit check caught 10 of 13 anomalies with no false alarms in three years. The autoencoder didn't catch anything extra, and it got noticeably worse as the spacecraft aged.

## The data

I worked with channels 41–46 of Mission1, the small subset ESA-ADB recommends to start with. The data is anonymised, so I don't know what these sensors measure. The values are already scaled to [0, 1] and there's a sample roughly every 30 seconds, from 2000 to 2013.

ESA's operations engineers labelled 118 events on these channels: 51 anomalies, 63 rare (but normal) events and 4 communication gaps. Anomalies cover less than 1% of the time, so accuracy is useless here. A detector that always says "normal" would score 99%.

When I plotted the signals, all six channels oscillate with a period of about 95–100 minutes. That's almost certainly the orbit, and it ended up being the key to the whole project.

## How I set it up

**Pre-processing** (`prepare.py`). I aligned everything on a fixed 30 s grid, because about 5% of the samples arrived in between the regular ones. I left the data gaps as gaps instead of filling them, and only used windows with no gap inside. A window is 192 samples, about 96 minutes, so roughly one orbit.

**Split.** I split by time: train on 2000–2008, choose thresholds on 2009–2010, test on 2011–2013. The training data only contains windows that don't touch any labelled event, so the models only ever see normal behaviour. Alarms are always placed at the *end* of a window, so nothing uses data from the future.

**Evaluation** (`evaluate.py`). I count things the way an operator would experience them. An anomaly counts as detected if at least one alarm falls inside it. Consecutive alarms are one alarm episode, and an episode is a false alarm only if it doesn't touch any labelled event. Rare events and communication gaps are ignored. My main metric is F0.5, which weights precision more than recall because false alarms are expensive, but I always report the raw counts too.

I picked every threshold on validation and ran the test set only once, at the very end (`test_final.py`).

## What I compared

- **Limit check** (`baseline.py`): z-score per channel, using statistics from the normal training data. The score is the worst channel.
- **Persistence, N-of-M** (`monitors.py`): only alarm if the threshold was exceeded in at least N of the last M samples. European spacecraft already do something similar on board: PUS Service 12 monitoring only reports an out-of-limit after a set number of consecutive samples. N-of-M is a slightly more tolerant version, because one sample dipping back under the threshold doesn't reset the count.
- **Two-tier monitor** (`monitors.py`): a high threshold that fires immediately, OR a low threshold that has to persist.
- **Level-change monitor** (`monitors.py`): compares the average level of the current orbit with the previous one.
- **Autoencoder** (`autoencoder.py`, `ae_score.py`): a small MLP (1152 → 64 → 16 → 64 → 1152, about 150k parameters, PyTorch) trained to rebuild normal orbits. The score is how badly it rebuilds a window.

## What happened

### On validation (2009–2010)

| Detector | Threshold | Detected | False alarms (2 years) | F0.5 |
|---|---|---|---|---|
| Limit check | 8 | 6/9 | 0 | 0.91 |
| Limit check | 3 | 9/9 | 17,845 | 0.00 |
| Persistence alone | 3, 10-of-12 | 3/9 | 0 | 0.71 |
| Autoencoder | 3 | 6/9 | 0 | 0.91 |
| Autoencoder | 0.5 | 9/9 | 13 | 0.46 |
| Two-tier monitor | 8 instant + 3 persistent (10-of-12) | 8/9 (all 8 anomalies) | 0 | 0.98 |

The limit check caught every big spike instantly but missed two anomalies. When I plotted one of them (`id_138`), I could see why: all six channels drop by about half a standard deviation for 15 hours, but the orbital oscillation is about twice that, so no single sample looks wrong.

![id_138](results/figures/id_138.png)

The autoencoder caught all of them, which looked like a win for ML at first. But when I compared rankings, it didn't actually find those anomalies more "unusual" than the limit check did. Its advantage came from smoothing: neighbouring windows share 191 of their 192 samples, so its score changes slowly and behaves like a built-in persistence filter.

So I tried persistence on the limit check directly. On its own, it made things worse: most anomalies here are single-sample spikes, and a spike can never be persistent. What worked was splitting the job in two: a high threshold that fires immediately, for spikes, plus a low threshold with N-of-M persistence, for slow shifts. That two-tier monitor caught all 8 anomalies with zero false alarms.

### On the test set (2011–2013, run once)

| Detector | Detected | False alarms (3 years) | F0.5 |
|---|---|---|---|
| Limit check (thr 8) | 10/13 | 0 | 0.94 |
| Two-tier monitor | 10/13 | 0 | 0.94 |
| Autoencoder (thr 3) | 8/13 | 0 | 0.89 |
| Autoencoder (thr 0.5) | 10/13 | 129 | 0.09 |

On the test set, the plain limit check was already as good as anything else. The second tier didn't add detections (there were no subtle level shifts this time), but it didn't add any false alarms either.

The autoencoder was the surprise. With the threshold I had chosen on 2009–2010, it produced about 6.6 times more false alarms per day on 2011–2013. My guess is that the spacecraft's "normal" drifts as it ages, and the reconstruction error is much more sensitive to that drift than a simple limit check. For something that has to run on board for years without being re-tuned, that's a real problem.

Three test anomalies were missed by everything, including the only "local" anomaly in the test period, which is the kind an autoencoder is supposed to be good at.

## What I take from it

For these channels, a well-tuned classical monitor is the better choice for on-board use. It's simpler, easier to verify and it stayed stable over the years. ML would need to justify its memory, compute and re-calibration cost, and here it didn't.

That said, this is six channels from one subsystem, with only 9 anomalies in validation and 13 in test. One anomaly more or less changes recall by 8–11%, so I'd treat these numbers as an indication, not a verdict.

## Things I'd like to try next

- Quantise the autoencoder to int8 and run it on an ESP32 under Zephyr RTOS, to measure what on-board ML really costs in latency and memory. (The persistence filter is easy on a microcontroller: a sliding counter over a circular buffer.)
- A trend monitor that compares each orbit against a slowly updated baseline, to cope with ageing.
- Compare N-of-M with the strictly consecutive persistence used in PUS Service 12.
- Evaluate per anomaly ID instead of per contiguous labelled block. A data gap split `id_134` into two pieces on validation.
- More channels and subsystems, and telecommands as extra context.

## Running it

```bash
pip install -r requirements.txt
# download ESA-Mission1 from Zenodo and put it next to this repo (../ESA-Mission1)
python explore_phase1.py --data ../ESA-Mission1   # exploration + per-channel cache
python prepare.py                                 # grid, segments, event masks, split
python baseline.py                                # limit check on validation
python autoencoder.py                             # train the autoencoder
python ae_score.py                                # autoencoder on validation
python monitors.py                                # persistence, level-change, two-tier
python test_final.py                              # final test evaluation (run once)
```

Seeds are fixed, so training should give the same numbers on CPU.

## Files

```
explore_phase1.py   exploration, statistics, overview plots
events_per_year.py  anomalies per year (used to pick the split)
prepare.py          pre-processing and time-based split
evaluate.py         event-wise evaluation
baseline.py         per-channel limit check
autoencoder.py      autoencoder model and training
ae_score.py         autoencoder scores on validation
monitors.py         persistence, level-change and two-tier monitors
test_final.py       final evaluation on the test period
plot_event.py       z-score plot around a labelled event
```

## Credits

Data and benchmark: K. Kotowski et al., *European Space Agency Dataset and Benchmark for Real-World Anomaly Detection in Spacecraft Time Series*, DMLR, 2026. Dataset: https://doi.org/10.5281/zenodo.12528696

I used an AI assistant (Claude) along the way for explanations, code review and parts of the code.